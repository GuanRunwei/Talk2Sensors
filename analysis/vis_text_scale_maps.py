#!/usr/bin/env python3
"""可视化 two_phase_text_guided（SPMA）phase-1 的逐 query 文本调制因子 map。

论文里 LRPS 的 "query-level text modulation factor" `G_m` 在代码里是每个传感器
采样分支里的 `*_text_scale`（sigmoid，[B, num_query]，逐 query、值域 [0,1]）。
这是 two_phase 门里唯一带空间纹理（理论上）的文本调制量。

用法：
    # 少量样本
    python vis_text_scale_maps.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam_fixed/epoch_80.pth \
        --out-dir work_dirs/text_scale_maps --num-samples 3

    # 全量 test 集（约 1296 样本），每样本存一张图 + 每样本统计 CSV
    python vis_text_scale_maps.py \
        --config ... --checkpoint ... --out-dir work_dirs/text_scale_maps --all
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import os

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmdet3d.apis import init_model
from mmdet3d.datasets import build_dataset
from torch.utils.data import DataLoader

import plugin.futr3d  # noqa: F401

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLIP_DIR = os.path.join(REPO_ROOT, 'clip-vit-base-patch32')
DEFAULT_ALBERT_DIR = os.path.join(REPO_ROOT, 'albert-base-v2')
DEFAULT_PC_RANGE = [0, -25.6, -3, 51.2, 25.6, 2]


def fix_text_dirs(cfg, clip_dir, albert_dir):
    root = getattr(cfg, '_cfg_dict', cfg)
    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str):
                    if 'clip-vit-base-patch32' in v:
                        obj[k] = clip_dir
                    elif 'albert-base-v2' in v:
                        obj[k] = albert_dir
                else:
                    _walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)
    _walk(root)


def find_attention_modules(model):
    modules = []
    root = getattr(model, 'module', model)
    for m in root.modules():
        if m.__class__.__name__ == 'FUTR3DAttention':
            modules.append(m)
    return modules


def reset_capture(modules):
    for m in modules:
        m._capture_fusion_weights = True
        m._fusion_weight_cache = {
            'gates': [], 'global_gates': [], 'ref_pts': [], 'order': None,
            'global_logits': [], 'spatial_scores': [],
            'modality_gates': [], 'gate_logits': [],
            'text_scale_lidar': [], 'text_scale_img': [], 'text_scale_radar': [],
        }


def collect_capture(modules):
    ref_pts = []
    scales = {'lidar': [], 'img': [], 'radar': []}
    for m in modules:
        c = m._fusion_weight_cache
        ref_pts.extend(c['ref_pts'])
        scales['lidar'].extend(c['text_scale_lidar'])
        scales['img'].extend(c['text_scale_img'])
        scales['radar'].extend(c['text_scale_radar'])
    return ref_pts, scales


def scatter_to_bev(ref_pts, weights, pc_range, grid=512):
    xmin, ymin = pc_range[0], pc_range[1]
    xmax, ymax = pc_range[3], pc_range[4]
    x = ref_pts[:, 0] * (xmax - xmin) + xmin
    y = ref_pts[:, 1] * (ymax - ymin) + ymin
    H = W = grid
    gx = np.clip(((x - xmin) / (xmax - xmin) * (W - 1)).round().astype(np.int64), 0, W - 1)
    gy = np.clip(((y - ymin) / (ymax - ymin) * (H - 1)).round().astype(np.int64), 0, H - 1)
    acc = np.zeros((H, W), dtype=np.float64)
    cnt = np.zeros((H, W), dtype=np.float64)
    np.add.at(acc, (gy, gx), weights)
    np.add.at(cnt, (gy, gx), 1.0)
    map2d = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
    return map2d, (xmin, xmax, ymin, ymax)


def plot_maps(mean_maps, extent, sample_idx, out_dir):
    xmin, xmax, ymin, ymax = extent
    keys = ['lidar', 'img', 'radar']
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=110)
    for ax, key in zip(axes, keys):
        m = mean_maps[key]
        im = ax.imshow(m, origin='lower', cmap='magma', vmin=0, vmax=1,
                       extent=[xmin, xmax, ymin, ymax], aspect='auto')
        ax.set_title(f"{key} text_scale")
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='text modulation')
    fig.suptitle(f'two_phase (SPMA) phase-1 query-level text scale  sample {sample_idx}')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'sample_{sample_idx:06d}.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', default='work_dirs/text_scale_maps')
    parser.add_argument('--num-samples', type=int, default=3, help='未指定 --all 时处理的样本数')
    parser.add_argument('--all', action='store_true', help='遍历整个 test 集')
    parser.add_argument('--grid', type=int, default=512)
    parser.add_argument('--clip-dir', type=str, default=None)
    parser.add_argument('--albert-dir', type=str, default=None)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    fix_text_dirs(cfg, args.clip_dir or DEFAULT_CLIP_DIR, args.albert_dir or DEFAULT_ALBERT_DIR)
    pc_range = list(cfg.model.pts_bbox_head.get('pc_range', DEFAULT_PC_RANGE))

    model = init_model(cfg, args.checkpoint, device='cuda:0')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    attn_modules = find_attention_modules(model)
    assert attn_modules, '未找到 FUTR3DAttention 模块'
    print(f'找到 {len(attn_modules)} 个 FUTR3DAttention 模块（decoder 层数）')

    dataset = build_dataset(cfg.data.test)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)
    print(f'数据集样本数: {len(dataset)}')

    keys = ['lidar', 'img', 'radar']
    summary_rows = []
    done = 0
    for i, data in enumerate(loader):
        if not args.all and done >= args.num_samples:
            break
        reset_capture(attn_modules)
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        ref_pts, scales = collect_capture(attn_modules)

        if not ref_pts:
            print(f'[warn] sample {i}: 未捕获到 ref_pts，跳过')
            break
        if not scales['lidar'] and not scales['img'] and not scales['radar']:
            print(f'[warn] sample {i}: 未捕获到 text_scale，退出')
            break

        r = ref_pts[0].squeeze(0).numpy()  # [NQ, 3]
        mean_maps = {}
        w_by_key = {}
        for key in keys:
            if scales[key]:
                arr = np.stack([s.squeeze(0).numpy() for s in scales[key]], axis=0)  # [L, NQ]
                w = arr.mean(axis=0)  # [NQ] 6 层平均
                mean_maps[key] = scatter_to_bev(r, w, pc_range, args.grid)[0]
                w_by_key[key] = w
            else:
                mean_maps[key] = np.zeros((args.grid, args.grid))

        extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, args.grid)[1]
        plot_maps(mean_maps, extent, i, args.out_dir)

        row = [i]
        for key in keys:
            if key in w_by_key:
                w = w_by_key[key]
                row += [float(w.mean()), float(w.std()), float(w.min()), float(w.max())]
            else:
                row += [np.nan, np.nan, np.nan, np.nan]
        summary_rows.append(row)

        done += 1
        if done % 100 == 0:
            print(f'  已处理 {done} 个样本')

    # ---- 每样本统计 CSV ----
    header = ['sample_idx']
    for key in keys:
        header += [f'{key}_mean', f'{key}_std', f'{key}_min', f'{key}_max']
    csv_path = os.path.join(args.out_dir, '_summary.csv')
    os.makedirs(args.out_dir, exist_ok=True)
    with open(csv_path, 'w') as f:
        f.write(','.join(header) + '\n')
        for row in summary_rows:
            f.write(','.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in row) + '\n')
    print(f'\n每样本统计 CSV: {csv_path} ({len(summary_rows)} 行)')

    # ---- 汇总：多少样本是平的（std < 1e-4）----
    arr = np.array(summary_rows, dtype=float)  # [N, 1 + 3*4]
    print(f'\n=== 全量判定：每个模态的 text_scale 是否随 query 变化（std 阈值 1e-4）===')
    for j, key in enumerate(keys):
        std_col = 1 + j * 4 + 1
        mean_col = 1 + j * 4 + 0
        stds = arr[:, std_col]
        means = arr[:, mean_col]
        n_flat = int((stds < 1e-4).sum())
        print(f'  {key:6s}: {n_flat}/{len(summary_rows)} 个样本 std<1e-4（平铺）'
              f'  | 全体 mean 值域 [{means.min():.4f}, {means.max():.4f}]'
              f'  | 全体 std 值域 [{stds.min():.6f}, {stds.max():.6f}]')


if __name__ == '__main__':
    main()
