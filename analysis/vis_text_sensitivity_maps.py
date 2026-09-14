#!/usr/bin/env python3
"""第三处文本引导(p2_final_cross_attn)的逐点敏感度图(BEV + img 双视角)。

对每个样本、每个 decoder 层的 p2_final_cross_attn(融合特征↔文本最终交叉注意力),
把**每个传感器的采样特征 O_m(feats_map[m])单独**作为 query 与文本 tokens 做注意力,
得到两个逐 query 量(跨 6 层平均):

  A. 文本注意力强度 attn: attn_weights.max(-1)  —— 该位置该传感器对某个文本词的绑定强度
  B. 文本改写量 delta:    |F_c − O_m|_2          —— 文本注意力把该传感器特征改写了多少

依赖 futr3d_attention.py 新增的捕获:feats_map / text_kv(_fusion_weight_cache)。

输出(样本号与 epoch_5_bev 一致:val idx 0,50,...,1250):
  {out}/attn/bev/{frame}_{sensor}.png    {out}/attn/img/{frame}_{sensor}.png
  {out}/delta/bev/{frame}_{sensor}.png   {out}/delta/img/{frame}_{sensor}.png
Viridis,统一 vmax(样本内跨传感器)。

用法:
    python vis_text_sensitivity_maps.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam_fixed/epoch_10.pth \
        --out-dir work_dirs/text_sensitivity_maps --device cuda:0 --idx-list "0,50"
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
from scipy.ndimage import gaussian_filter

from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmdet3d.apis import init_model
from mmdet3d.datasets import build_dataset
from torch.utils.data import DataLoader

import plugin.futr3d  # noqa: F401

from vis_text_scale_maps import (
    fix_text_dirs, find_attention_modules, scatter_to_bev,
    DEFAULT_CLIP_DIR, DEFAULT_ALBERT_DIR, DEFAULT_PC_RANGE)
from vis_shapley_pointwise_maps import (
    plot_bev, plot_img, project_to_img, unnormalize_pts,
    KEYS, DEFAULT_IDXS)

# 传感器名 -> feats_map key
SENSOR_MAP = [('lidar', 'lidar'), ('img', 'cam'), ('radar', 'radar')]


def plot_bev_scatter(x, y, vals, vmax, title, path, pc_range):
    """BEV 用散点(每 query 一个圆点),避免 512² 网格下热点过稀、背景全紫。"""
    xmin, ymin = pc_range[0], pc_range[1]
    xmax, ymax = pc_range[3], pc_range[4]
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 6.2), dpi=110)
    ax.set_facecolor('#1a1a1a')
    sel = vals > 0
    sc = ax.scatter(x[sel], y[sel], c=vals[sel], cmap='viridis',
                    s=24, vmin=0, vmax=max(vmax, 1e-6), alpha=0.9, linewidths=0)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def scatter_px_to_grid(px, vals, sel, W, H, grid_w, grid_h):
    """把投影到像素坐标 [Nq,2] 的 query 按值散到 [grid_h, grid_w] 网格(每格平均)。"""
    gx = np.clip((px[sel, 0] / W * (grid_w - 1)).round().astype(np.int64), 0, grid_w - 1)
    gy = np.clip((px[sel, 1] / H * (grid_h - 1)).round().astype(np.int64), 0, grid_h - 1)
    acc = np.zeros((grid_h, grid_w), dtype=np.float64)
    cnt = np.zeros((grid_h, grid_w), dtype=np.float64)
    np.add.at(acc, (gy, gx), vals[sel])
    np.add.at(cnt, (gy, gx), 1.0)
    return np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)


def plot_img_heatmap(map2d, vmax, title, path):
    """img 视角热力图(无原图),与 BEV 一致:viridis,vmin=0,vmax=该图 98 分位。"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6.4), dpi=110)
    im = ax.imshow(map2d, cmap='viridis', vmin=0, vmax=max(vmax, 1e-6), origin='upper', aspect='auto')
    ax.set_title(title)
    ax.set_xlabel('x (px)')
    ax.set_ylabel('y (px)')
    # cax 与 axes 同高;固定英寸宽度与 pad 和 BEV 视角完全一致,保证 colorbar 粗细与间距统一
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size=0.20, pad=0.10)
    fig.colorbar(im, cax=cax)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def reset_capture(modules):
    for m in modules:
        m._capture_fusion_weights = True
        m._fusion_weight_cache = {'gates': [], 'global_gates': [], 'ref_pts': [], 'order': None,
                                  'global_logits': [], 'spatial_scores': [],
                                  'modality_gates': [], 'gate_logits': [],
                                  'text_scale_lidar': [], 'text_scale_img': [], 'text_scale_radar': [],
                                  'feats_map': [], 'text_kv': []}


def collect(modules):
    feats_map, text_kv, ref_pts = [], [], []
    for m in modules:
        c = m._fusion_weight_cache
        feats_map.extend(c['feats_map'])
        text_kv.extend(c['text_kv'])
        ref_pts.extend(c['ref_pts'])
    return feats_map, text_kv, ref_pts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', default='work_dirs/text_sensitivity_maps')
    parser.add_argument('--idx-list', default=None)
    parser.add_argument('--grid', type=int, default=512)
    parser.add_argument('--sigma', type=float, default=3.0, help='BEV 高斯平滑核(格),产生连续热力图')
    parser.add_argument('--img-top-pct', type=float, default=0.10,
                        help='img 视角只画 A/B 值最高的前 top_pct 比例的 query(过滤低值,聚焦真实目标)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--clip-dir', type=str, default=None)
    parser.add_argument('--albert-dir', type=str, default=None)
    args = parser.parse_args()

    idx_list = [int(x) for x in args.idx_list.split(',')] if args.idx_list else DEFAULT_IDXS

    cfg = Config.fromfile(args.config)
    fix_text_dirs(cfg, args.clip_dir or DEFAULT_CLIP_DIR, args.albert_dir or DEFAULT_ALBERT_DIR)
    pc_range = list(cfg.model.pts_bbox_head.get('pc_range', DEFAULT_PC_RANGE))

    device = args.device
    model = init_model(cfg, args.checkpoint, device=device)
    model.eval()
    wrapped = MMDataParallel(model, device_ids=[int(device.split(':')[-1])])
    attn_modules = find_attention_modules(model)
    assert attn_modules, '未找到 FUTR3DAttention 模块'
    assert all(hasattr(m, 'p2_final_cross_attn') and m.p2_final_cross_attn is not None
               for m in attn_modules), '缺少 p2_final_cross_attn(需 two_phase_text_guided)'

    dataset = build_dataset(cfg.data.test)
    dataset.data_infos = [dataset.data_infos[i] for i in idx_list]
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)
    print(f'目标样本: {len(dataset)}')

    feat_capture = {}
    orig_extract_feat = model.extract_feat

    def wrapped_extract_feat(*args, **kwargs):
        out = orig_extract_feat(*args, **kwargs)
        feat_capture['img_metas'] = kwargs.get('img_metas', args[3] if len(args) > 3 else None)
        return out

    model.extract_feat = wrapped_extract_feat

    # 输出目录
    dirs = {}
    for qty in ['attn', 'delta']:
        for view in ['bev', 'img']:
            dirs[(qty, view)] = os.path.join(args.out_dir, qty, view)
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    done = 0
    for pos, data in enumerate(loader):
        target_idx = idx_list[pos]
        vel_path = dataset.data_infos[pos]['lidar_point_cloud']['velodyne_path']
        frame = os.path.basename(vel_path).replace('.bin', '').zfill(6)

        reset_capture(attn_modules)
        feat_capture.clear()
        with torch.no_grad():
            wrapped(return_loss=False, rescale=True, **data)
        for m in attn_modules:
            m._capture_fusion_weights = False

        feats_map, text_kv, ref_pts = collect(attn_modules)
        n_layer = len(feats_map)
        if n_layer == 0 or not ref_pts:
            print(f'[warn] frame {frame}: 无捕获,跳过')
            continue
        r = ref_pts[0].squeeze(0).numpy()  # [NQ,3]

        # 逐传感器、逐层累积 A / B
        A = {s: np.zeros(r.shape[0], dtype=np.float64) for s, _ in SENSOR_MAP}
        B = {s: np.zeros(r.shape[0], dtype=np.float64) for s, _ in SENSOR_MAP}
        for l in range(n_layer):
            tkv = text_kv[l]
            fm = feats_map[l]
            if tkv is None or not fm:
                continue
            tkv_g = tkv.cuda()
            for sname, fkey in SENSOR_MAP:
                O = fm.get(fkey)
                if O is None:
                    continue
                O_g = O.cuda()
                with torch.no_grad():
                    F_c, attn_w = attn_modules[l].p2_final_cross_attn(O_g, tkv_g, tkv_g)
                A[sname] += attn_w[0].max(dim=-1).values.cpu().numpy()  # [NQ]
                # B: 相对改写量 |ΔF|/|O_m|(避免 cam 特征尺度大 100-300 倍淹没 lidar/radar)
                o_norm = O_g[0].norm(dim=-1) + 1e-6
                B[sname] += ((F_c[0] - O_g[0]).norm(dim=-1) / o_norm).cpu().numpy()  # [NQ]
        n_used = n_layer  # 每层都贡献
        for s, _ in SENSOR_MAP:
            A[s] /= n_used
            B[s] /= n_used

        # ---- 每传感器独立 vmax = 该传感器自身 98 分位(显示各自空间结构;跨传感器数值不可直接比较)----
        # BEV 用高斯平滑热力图:每 query 扩散成连续光斑(避免稀疏网格全紫、也避免大散点)
        maps_a = {s: gaussian_filter(scatter_to_bev(r, A[s], pc_range, args.grid)[0], sigma=args.sigma)
                  for s, _ in SENSOR_MAP}
        maps_b = {s: gaussian_filter(scatter_to_bev(r, B[s], pc_range, args.grid)[0], sigma=args.sigma)
                  for s, _ in SENSOR_MAP}
        extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, args.grid)[1]
        for sname, _ in SENSOR_MAP:
            va = np.percentile(maps_a[sname][maps_a[sname] > 0], 98) \
                if (maps_a[sname] > 0).any() else 1e-6
            vb = np.percentile(maps_b[sname][maps_b[sname] > 0], 98) \
                if (maps_b[sname] > 0).any() else 1e-6
            plot_bev(maps_a[sname], extent, f'{sname} text-attn strength (frame {frame})',
                     os.path.join(dirs[('attn', 'bev')], f'{frame}_{sname}.png'), vmax=max(va, 1e-6), label='')
            plot_bev(maps_b[sname], extent, f'{sname} text rewrite |ΔF| (frame {frame})',
                     os.path.join(dirs[('delta', 'bev')], f'{frame}_{sname}.png'), vmax=max(vb, 1e-6), label='')

        # ---- img 视角:无原图,高斯平滑热力图(与 BEV 一致)----
        img_t = data['img'][0].data[0][0].permute(1, 2, 0).cpu().numpy()
        H, W = img_t.shape[0], img_t.shape[1]
        lidar2img = np.asarray(feat_capture['img_metas'][0]['lidar2img'], dtype=np.float64)
        if lidar2img.ndim == 3:
            lidar2img = lidar2img[0]
        px, valid = project_to_img(unnormalize_pts(r, pc_range), lidar2img)
        valid &= (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        grid_w = args.grid
        grid_h = max(1, int(round(args.grid * H / W)))
        for sname, _ in SENSOR_MAP:
            for qty, vals in (('attn', A), ('delta', B)):
                sel = valid & (vals[sname] > 0)
                if args.img_top_pct < 1.0 and (valid & (vals[sname] > 0)).any():
                    thr = np.percentile(vals[sname][valid & (vals[sname] > 0)], 100 * (1 - args.img_top_pct))
                    sel = valid & (vals[sname] >= thr)
                m = scatter_px_to_grid(px, vals[sname], sel, W, H, grid_w, grid_h)
                m = gaussian_filter(m, sigma=args.sigma)
                vq = np.percentile(m[m > 0], 98) if (m > 0).any() else 1e-6
                title = f'{sname} text-attn strength (frame {frame})' if qty == 'attn' \
                    else f'{sname} text rewrite |ΔF| (frame {frame})'
                plot_img_heatmap(m, vq, title, os.path.join(dirs[(qty, 'img')], f'{frame}_{sname}.png'))

        done += 1
        print(f'[{done}/{len(idx_list)}] frame {frame}: '
              f'attn lidar={A["lidar"].mean():.4f} img={A["img"].mean():.4f} radar={A["radar"].mean():.4f} | '
              f'delta lidar={B["lidar"].mean():.4f} img={B["img"].mean():.4f} radar={B["radar"].mean():.4f}')

    model.extract_feat = orig_extract_feat
    print(f'\n完成 {done} 个样本 → {args.out_dir}/{{attn,delta}}/{{bev,img}}/')


if __name__ == '__main__':
    main()
