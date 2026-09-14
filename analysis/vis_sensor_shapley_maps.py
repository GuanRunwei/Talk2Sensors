#!/usr/bin/env python3
"""逐 query 的传感器贡献 Shapley 归因 → BEV 空间 map。

对"每个 query 的检测置信度"(NMS 前、最大类分数 sigmoid)做 3 传感器 {lidar, img, radar}
的精确 Shapley 归因(2^3 = 8 个子集),得到每个 query 上各传感器的边际贡献 φ_m[q],
再按参考点散点到 BEV,画出逐位置的传感器贡献图。

φ 满足可加性: φ_lidar[q] + φ_img[q] + φ_radar[q] = v(全) - v(空)。
φ_m[q] > 0 表示传感器 m 在该位置对"检测到物体"的置信度有正贡献,< 0 为负贡献。

实现要点(避免重复跑 backbone):
  1. 全量前向只跑 1 次(backbone+head),用 head 的 forward pre-hook 缓存三路特征;
  2. 其余 7 个子集直接调 pts_bbox_head(置零对应传感器特征),只跑 decoder,极省。

用法:
    python vis_sensor_shapley_maps.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam_fixed/epoch_10.pth \
        --out-dir work_dirs/sensor_shapley_maps --num-samples 50
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import copy
import os
from itertools import combinations

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmdet3d.apis import init_model
from mmdet3d.datasets import build_dataset
from torch.utils.data import DataLoader

import plugin.futr3d  # noqa: F401

from vis_text_scale_maps import (
    fix_text_dirs, find_attention_modules, reset_capture, collect_capture,
    scatter_to_bev, DEFAULT_CLIP_DIR, DEFAULT_ALBERT_DIR, DEFAULT_PC_RANGE)

# 三传感器子集：元素为 'l'(lidar) / 'i'(img) / 'r'(radar)
SENSORS = [('l',), ('i',), ('r',)]
SENSOR_ORDER = ['l', 'i', 'r']
ALL_SUBSETS = [()] + list(combinations(SENSOR_ORDER, 1)) \
              + list(combinations(SENSOR_ORDER, 2)) \
              + [('l', 'i', 'r')]


def union_subset(S, m):
    """按固定顺序 'l','i','r' 生成 S∪{m}，保证与 ALL_SUBSETS 的 key 一致。"""
    return tuple(s for s in SENSOR_ORDER if s in S or s == m)


def shapley_weights(n):
    """返回 |S|=k 时每个子集的 Shapley 系数 (k! (n-k-1)! / n!)。"""
    import math
    w = {}
    for k in range(n):
        w[k] = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
    return w


def plot_shapley_maps(maps, extent, sample_idx, out_dir):
    """maps: {'lidar': 2D array, 'img': ..., 'radar': ...}。signed 值用 diverging cmap。"""
    xmin, xmax, ymin, ymax = extent
    keys = ['lidar', 'img', 'radar']
    vmax = max(np.abs(maps[k]).max() for k in keys if np.isfinite(maps[k]).any())
    vmax = vmax if vmax > 0 else 1.0
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=110)
    for ax, key in zip(axes, keys):
        m = maps[key]
        im = ax.imshow(m, origin='lower', cmap='coolwarm', vmin=-vmax, vmax=vmax,
                       extent=[xmin, xmax, ymin, ymax], aspect='auto')
        ax.set_title(f'{key} Shapley contribution')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f'sensor Shapley contribution to detection confidence  sample {sample_idx}')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(out_dir, exist_ok=True)
    tag = sample_idx if isinstance(sample_idx, str) else f'{sample_idx:06d}'
    path = os.path.join(out_dir, f'sample_{tag}.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', default='work_dirs/sensor_shapley_maps')
    parser.add_argument('--num-samples', type=int, default=50)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--train', action='store_true',
                        help='用训练集（仅含 prompt 的样本）而非测试集')
    parser.add_argument('--grid', type=int, default=512)
    parser.add_argument('--clip-dir', type=str, default=None)
    parser.add_argument('--albert-dir', type=str, default=None)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    fix_text_dirs(cfg, args.clip_dir or DEFAULT_CLIP_DIR, args.albert_dir or DEFAULT_ALBERT_DIR)
    pc_range = list(cfg.model.pts_bbox_head.get('pc_range', DEFAULT_PC_RANGE))

    model = init_model(cfg, args.checkpoint, device='cuda:0')
    model.eval()
    wrapped = MMDataParallel(model, device_ids=[0])
    attn_modules = find_attention_modules(model)
    assert attn_modules, '未找到 FUTR3DAttention 模块'

    if args.train:
        # 训练集：用 test 的确定性 pipeline（无翻转/增强），但 ann_file 换成 train pkl，
        # 只保留有 prompt 的样本（与 vis_text_scale_train.py 一致）。
        data_cfg = copy.deepcopy(dict(cfg.data.test))
        data_cfg['ann_file'] = cfg.data.train.dataset.ann_file
        dataset = build_dataset(data_cfg)
        n_total = len(dataset.data_infos)
        dataset.data_infos = [info for info in dataset.data_infos
                              if info.get('prompt') and info['prompt'].get('text_prompt', '').strip()]
        print(f'train 全量 {n_total}，过滤后有 prompt 的 {len(dataset.data_infos)} 条')
    else:
        dataset = build_dataset(cfg.data.test)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)
    print(f'数据集样本数: {len(dataset)}')

    # ---- 缓存三路特征 + img_metas + text ----
    # 用 monkeypatch 包一层 extract_feat：全量前向时它会返回
    # (img_feats, pts_feats, radar_feats, text_feats)，text 是 dict，
    # 比 forward_pre_hook 更可靠（后者在 torch1.10 拿不到 keyword 参数）。
    feat_capture = {}

    orig_extract_feat = model.extract_feat

    def wrapped_extract_feat(*args, **kwargs):
        out = orig_extract_feat(*args, **kwargs)
        img_feats, pts_feats, radar_feats, text_feats = out
        feat_capture['img'] = [f.detach().clone() for f in img_feats]
        feat_capture['pts'] = [f.detach().clone() for f in pts_feats]
        feat_capture['radar'] = [f.detach().clone() for f in radar_feats]
        feat_capture['text'] = text_feats
        feat_capture['img_metas'] = kwargs.get('img_metas', args[3] if len(args) > 3 else None)
        return out

    model.extract_feat = wrapped_extract_feat

    # ---- Shapley 系数 ----
    sw = shapley_weights(len(SENSORS))

    keys = ['lidar', 'img', 'radar']
    summary_rows = []
    sum_map = {s: None for s in keys}  # 跨样本累加逐位置 φ（BEV map）
    done = 0

    for sample_idx, data in enumerate(loader):
        if not args.all and done >= args.num_samples:
            break

        # 1) 全量前向一次：跑 backbone+head，缓存特征 + 参考点
        reset_capture(attn_modules)
        feat_capture.clear()
        with torch.no_grad():
            wrapped(return_loss=False, rescale=True, **data)
        ref_pts, _ = collect_capture(attn_modules)
        for m in attn_modules:  # 关闭捕获，避免后续 head-only 前向继续往 cache 塞数据
            m._capture_fusion_weights = False
        if not ref_pts:
            print(f'[warn] sample {sample_idx}: 未捕获到 ref_pts，跳过')
            break
        r = ref_pts[0].squeeze(0).numpy()  # [NQ, 3] 归一化参考点
        nq = r.shape[0]

        # 2) 对 8 个子集跑 head-only 前向，取逐 query 最大类置信度
        v = {}  # subset -> [NQ]
        for S in ALL_SUBSETS:
            pts = [f if 'l' in S else torch.zeros_like(f) for f in feat_capture['pts']]
            img = [f if 'i' in S else torch.zeros_like(f) for f in feat_capture['img']]
            rad = [f if 'r' in S else torch.zeros_like(f) for f in feat_capture['radar']]
            with torch.no_grad():
                out = model.pts_bbox_head(pts, img, rad, feat_capture['img_metas'],
                                          text_feats=feat_capture['text'])
            cls = out[0][-1]  # [bs, num_query, cls_out]
            v[S] = cls.sigmoid().max(dim=-1).values.squeeze(0).cpu().numpy()  # [NQ]

        # 3) 逐 query Shapley
        phi = {s: np.zeros(nq, dtype=np.float64) for s in keys}
        for m, name in zip(('l', 'i', 'r'), keys):
            for S in ALL_SUBSETS:
                if m in S:
                    continue
                k = len(S)
                S_union = union_subset(S, m)
                phi[name] += sw[k] * (v[S_union] - v[S])

        # 4) 散点到 BEV + 统计
        mean_maps = {}
        row = [sample_idx]
        for name in keys:
            mean_maps[name] = scatter_to_bev(r, phi[name], pc_range, args.grid)[0]
            sum_map[name] = (mean_maps[name] if sum_map[name] is None
                             else sum_map[name] + mean_maps[name])
            row += [float(phi[name].mean()), float(np.abs(phi[name]).mean()),
                    float((phi[name] > 0).mean()), float(phi[name].sum())]
        summary_rows.append(row)

        # 小样本检查时才逐样本出图；--all 只出聚合图，避免数千张 PNG
        if not args.all:
            extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, args.grid)[1]
            plot_shapley_maps(mean_maps, extent, sample_idx, args.out_dir)

        done += 1
        if done % 10 == 0:
            print(f'  已处理 {done} 个样本')

    model.extract_feat = orig_extract_feat

    # ---- 汇总 CSV ----
    header = ['sample_idx']
    for name in keys:
        header += [f'{name}_phi_mean', f'{name}_phi_absmean', f'{name}_phi_posfrac', f'{name}_phi_sum']
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, '_summary.csv')
    with open(csv_path, 'w') as f:
        f.write(','.join(header) + '\n')
        for row in summary_rows:
            f.write(','.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in row) + '\n')

    arr = np.array(summary_rows, dtype=float)  # [N, 1 + 3*4]
    print(f'\n=== 逐 query Shapley 贡献汇总（{len(summary_rows)} 个样本）===')
    for j, name in enumerate(keys):
        col = 1 + j * 4
        mean_phi = arr[:, col].mean()
        abs_phi = arr[:, col + 1].mean()
        posfrac = arr[:, col + 2].mean()
        print(f'  {name:6s}: mean φ={mean_phi:+.4f}  mean|φ|={abs_phi:.4f}'
              f'  正贡献占比={posfrac:.3f}')

    print(f'\n逐样本统计 CSV: {csv_path}')
    print(f'图片目录: {args.out_dir}/')

    # ---- 聚合 map：所有样本逐位置平均 φ ----
    if done > 0:
        extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, args.grid)[1]
        agg = {name: sum_map[name] / done for name in keys}
        plot_shapley_maps(agg, extent, 'aggregate', args.out_dir)
        print(f'聚合逐位置贡献图（{done} 个样本平均）: {args.out_dir}/sample_aggregate.png')


if __name__ == '__main__':
    main()
