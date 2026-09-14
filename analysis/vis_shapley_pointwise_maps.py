#!/usr/bin/env python3
"""方案B:逐 query Shapley φ 的三传感器逐点贡献图(BEV + img 双视角,Viridis)。

在 two_phase 模型上,对指定样本(默认与
vis_all_model/albert-gate2-dynamic_prompt_lidar_radar_cam/epoch_5_bev 一致:
val idx 0,50,...,1250 = VOD 帧 000000,000050,...,008435)做逐 query 三传感器
Shapley 归因(对检测置信度),每个样本输出 3 传感器 × 2 视角 = 6 张图:

  BEV 视角:  {out}/bev/{帧号6位}_{sensor}.png
             scatter_to_bev 把 φ 散到 512x512 网格,viridis(深紫→绿→黄)
  img 视角:  {out}/img/{帧号6位}_{sensor}.png
             把每个 query 参考点经 lidar2img 投影到相机 image_2 原图,
             在原图上按 φ 着色(viridis,半透明)

配色统一 Viridis:深紫=贡献/密度低,黄=贡献/密度高。φ 默认取正值 max(φ,0)。

用法:
    python vis_shapley_pointwise_maps.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam_fixed/epoch_10.pth \
        --out-dir work_dirs/shapley_map_paperstyle
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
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

SENSOR_ORDER = ['l', 'i', 'r']
ALL_SUBSETS = [()] + list(combinations(SENSOR_ORDER, 1)) \
              + list(combinations(SENSOR_ORDER, 2)) + [('l', 'i', 'r')]
KEYS = ['lidar', 'img', 'radar']
# 与 epoch_5_bev 一致的 val idx:0,50,...,1250
DEFAULT_IDXS = list(range(0, 1251, 50))


def union_subset(S, m):
    return tuple(s for s in SENSOR_ORDER if s in S or s == m)


def shapley_weights(n):
    import math
    w = {}
    for k in range(n):
        w[k] = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
    return w


def unnormalize_pts(ref_pts_norm, pc_range):
    """归一化 ref_pts [Nq,3] → 真实 BEV 坐标 [Nq,3]。"""
    pts = ref_pts_norm.copy()
    pts[:, 0] = pts[:, 0] * (pc_range[3] - pc_range[0]) + pc_range[0]
    pts[:, 1] = pts[:, 1] * (pc_range[4] - pc_range[1]) + pc_range[1]
    pts[:, 2] = pts[:, 2] * (pc_range[5] - pc_range[2]) + pc_range[2]
    return pts


def project_to_img(pts3d, lidar2img):
    """把 [Nq,3] 真实坐标经 lidar2img [4,4] 投到相机平面,返回像素 [Nq,2] 和有效掩码。"""
    N = pts3d.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    pts = np.concatenate([pts3d, ones], axis=-1)          # [Nq,4]
    proj = pts @ lidar2img.T                               # [Nq,4]
    z = proj[:, 2] + 1e-6                                  # (N,),避免 (N,1) 广播成 (N,N)
    x = proj[:, 0] / z
    y = proj[:, 1] / z
    valid = (proj[:, 2] > 0) & np.isfinite(x) & np.isfinite(y)
    return np.stack([x, y], axis=-1), valid


def plot_bev(map2d, extent, title, path, vmax=None, label='|Shapley φ|'):
    xmin, xmax, ymin, ymax = extent
    if vmax is None:
        vmax = float(np.percentile(map2d[map2d > 0], 98)) if (map2d > 0).any() else 1.0
    vmax = max(vmax, 1e-6)
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 6.2), dpi=110)
    im = ax.imshow(map2d, origin='lower', cmap='viridis', vmin=0, vmax=vmax,
                   extent=[xmin, xmax, ymin, ymax], aspect='equal')
    ax.set_title(title)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    # cax 与 axes 同高;固定英寸宽度(0.30)使 colorbar 粗细与 img 视角一致;pad 加大拉开间距
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size=0.20, pad=0.10)
    fig.colorbar(im, cax=cax, label=(label if label else None))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def plot_img(img_hwc, px, phi_signed, valid, title, path, vmax=None, sel=None):
    """img_hwc: [H,W,3] uint8。px: [Nq,2] 像素。phi_signed: [Nq] signed φ。sel: 可选布尔 mask(只画高值 query)。"""
    if vmax is None:
        vmax = float(np.percentile(phi_signed[valid][phi_signed[valid] > 0], 98)) \
            if (valid & (phi_signed > 0)).any() else 1e-6
    vmax = max(vmax, 1e-6)
    fig, ax = plt.subplots(1, 1, figsize=(11, 6.8), dpi=110)
    ax.imshow(img_hwc)
    if sel is None:
        sel = valid  # 默认画所有有效点:负值落 viridis 深紫端,正值落黄端
    sc = ax.scatter(px[sel, 0], px[sel, 1], c=phi_signed[sel], cmap='viridis',
                    vmin=0, vmax=vmax, s=14, alpha=0.75, linewidths=0)
    ax.set_title(title)
    ax.axis('off')
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label='|Shapley φ|')
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', default='work_dirs/shapley_map_paperstyle')
    parser.add_argument('--idx-list', default=None,
                        help='逗号分隔的 val idx(默认 0,50,...,1250,与 epoch_5_bev 一致)')
    parser.add_argument('--grid', type=int, default=512)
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

    dataset = build_dataset(cfg.data.test)
    # 只保留目标样本,避免 26 次全遍历
    dataset.data_infos = [dataset.data_infos[i] for i in idx_list]
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)
    print(f'测试集样本数(全): 1296, 目标样本数: {len(dataset)}')

    # ---- 特征捕获 monkeypatch ----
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
    sw = shapley_weights(3)

    bev_dir = os.path.join(args.out_dir, 'bev')
    img_dir = os.path.join(args.out_dir, 'img')
    os.makedirs(bev_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    summary = []
    done = 0
    for pos, (target_data) in enumerate(loader):
        target_idx = idx_list[pos]  # 原始 val idx
        # 帧号(6 位零填充,与 epoch_5_bev 的 bev_000000 编号一致)
        vel_path = dataset.data_infos[pos]['lidar_point_cloud']['velodyne_path']
        frame = os.path.basename(vel_path).replace('.bin', '').zfill(6)

        reset_capture(attn_modules)
        feat_capture.clear()
        with torch.no_grad():
            wrapped(return_loss=False, rescale=True, **target_data)
        for m in attn_modules:
            m._capture_fusion_weights = False

        ref_pts, _ = collect_capture(attn_modules)
        if not ref_pts:
            print(f'[warn] frame {frame}: 未捕获 ref_pts,跳过')
            continue
        r = ref_pts[0].squeeze(0).numpy()  # [NQ,3] 归一化
        nq = r.shape[0]

        # 8 子集 head-only
        v = {}
        for S in ALL_SUBSETS:
            pts = [f if 'l' in S else torch.zeros_like(f) for f in feat_capture['pts']]
            img = [f if 'i' in S else torch.zeros_like(f) for f in feat_capture['img']]
            rad = [f if 'r' in S else torch.zeros_like(f) for f in feat_capture['radar']]
            with torch.no_grad():
                out = model.pts_bbox_head(pts, img, rad, feat_capture['img_metas'],
                                          text_feats=feat_capture['text'])
            cls = out[0][-1].sigmoid().max(dim=-1).values.squeeze(0).cpu().numpy()
            v[S] = cls

        # Shapley(保留 signed φ,直接用原始值可视化:vmin=0,负值落深紫端、正值落黄端)
        phi = {s: np.zeros(nq, dtype=np.float64) for s in KEYS}
        for m, name in zip(('l', 'i', 'r'), KEYS):
            for S in ALL_SUBSETS:
                if m in S:
                    continue
                k = len(S)
                phi[name] += sw[k] * (v[union_subset(S, m)] - v[S])

        # ---- BEV 视角(统一 vmax,保证跨传感器可比) ----
        extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, args.grid)[1]
        maps2d = {name: scatter_to_bev(r, phi[name], pc_range, args.grid)[0] for name in KEYS}
        pcts = [np.percentile(m[m > 0], 98) for m in maps2d.values() if (m > 0).any()]
        vmax_bev = float(max(pcts)) if pcts else 1e-6
        for name in KEYS:
            plot_bev(maps2d[name], extent, f'{name} Shapley (frame {frame})',
                     os.path.join(bev_dir, f'{frame}_{name}.png'), vmax=vmax_bev)

        # ---- img 视角 ----
        # 取图像(单相机 image_2;若多相机取第一张)。img 是 [DataContainer],.data 是 [B,C,N,H,W]。
        img_t = target_data['img'][0].data[0][0].permute(1, 2, 0).cpu().numpy()  # [H,W,3]
        if img_t.dtype == np.uint8:
            img_hwc = img_t
        elif img_t.max() <= 1.0:
            img_hwc = np.clip(img_t * 255, 0, 255).astype(np.uint8)
        else:
            img_hwc = np.clip(img_t, 0, 255).astype(np.uint8)
        # lidar2img
        lidar2img = np.asarray(feat_capture['img_metas'][0]['lidar2img'], dtype=np.float64)
        if lidar2img.ndim == 3:
            lidar2img = lidar2img[0]
        r3d = unnormalize_pts(r, pc_range)
        px, valid = project_to_img(r3d, lidar2img)
        H, W = img_hwc.shape[:2]
        valid &= (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)

        # img 视角(同样统一 vmax 跨传感器可比)
        pcts_i = [np.percentile(phi[n][valid & (phi[n] > 0)], 98) for n in KEYS
                  if (valid & (phi[n] > 0)).any()]
        vmax_img = float(max(pcts_i)) if pcts_i else 1e-6
        for name in KEYS:
            plot_img(img_hwc, px, phi[name], valid, f'{name} Shapley (frame {frame})',
                     os.path.join(img_dir, f'{frame}_{name}.png'), vmax=vmax_img)

        # 汇总
        row = [frame] + [float(phi[s].mean()) for s in KEYS]
        summary.append(row)
        done += 1
        print(f'[{done}/{len(idx_list)}] frame {frame} (val idx {target_idx}): '
              f'lidar φmean={phi["lidar"].mean():+.5f} img={phi["img"].mean():+.5f} '
              f'radar={phi["radar"].mean():+.5f}')

    model.extract_feat = orig_extract_feat

    with open(os.path.join(args.out_dir, '_summary.csv'), 'w') as f:
        f.write('frame,lidar_phi_mean,img_phi_mean,radar_phi_mean\n')
        for row in summary:
            f.write(','.join(str(x) for x in row) + '\n')
    print(f'\n完成 {done} 个样本')
    print(f'BEV: {bev_dir}/')
    print(f'img: {img_dir}/')


if __name__ == '__main__':
    main()
