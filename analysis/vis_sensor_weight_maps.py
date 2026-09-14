#!/usr/bin/env python3
"""可视化 FUTR3D 多传感器融合的 gate 权重 map（camera / lidar / radar）。

原理
----
`clip-gate1-*` 系列配置使用 `fusion_mechanism='adaptive'`（内部复用 `dynamic_gated`
的门控逻辑）。在 `plugin/futr3d/models/utils/futr3d_attention.py` 中，每个 decoder
layer 会为每个 query（num_query=900，对应 BEV 上的一个 3D 参考点）算出一组传感器
门控权重 `gates`，形状 `[B, NQ, M]`，M 为该配置启用的传感器个数：

    gates[q, m] = 第 q 个 query 分配给第 m 个传感器的融合权重（各传感器求和=1）

本脚本把这些 per-query 权重按 query 的 3D 参考点（x/y）散点聚合到 BEV 网格上，得到
每个传感器的一张权重 map；并对 6 个 decoder layer 求平均（对应文件名中的 `_mean`）。

用法
----
单配置：
    python vis_sensor_weight_maps.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/clip-gate1-prompt_lidar_cam.py \
        --checkpoint work_dirs/clip-gate1-prompt_lidar_cam/epoch_15.pth \
        --out-dir work_dirs/feature_heatmaps_debug \
        --num-samples 3

遍历所有组合：
    python vis_sensor_weight_maps.py --all --num-samples 3

依赖：futr3d conda 环境（torch 1.10 / mmcv 1.7 / mmdet3d 1.0.0rc6）。
"""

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

# 注册本项目自定义模块：FUTR3D 检测器、FUTR3DAttention 门控、
# RadarFeatureNet、RadarPoints 等（对应 plugin/futr3d/__init__.py 的导入链）
import plugin.futr3d  # noqa: F401

# ---- 各传感器组合对应的配置与 checkpoint 目录（与 work_dirs 命名一致）----
# 说明：三模态（lidar+camera+radar）当前配置是 sparse_cross（无 per-query gate），
#       这里保留占位，运行时若无 gate 会给出提示（见 main 中的处理）。
COMBOS = {
    'camera': 'clip-gate1-prompt_cam.py',
    'lidar': 'clip-gate1-prompt_lidar.py',
    'radar': 'clip-gate1-prompt_radar.py',
    'camera+radar': 'clip-gate1-prompt_radar_cam.py',
    'lidar+camera': 'clip-gate1-prompt_lidar_cam.py',
    'lidar+radar': 'clip-gate1-prompt_lidar_radar.py',
    'lidar+camera+radar': 'clip_lidar_radar_0075v_900q_cam-modified-for-vod.py',
}
CONFIG_DIR = 'plugin/futr3d/configs/prompt_cam_lidar_radar'
WORK_DIR = 'work_dirs'

# 与 config 中 point_cloud_range 一致（被参考点归一化坐标反算回米制所用）
DEFAULT_PC_RANGE = [0, -25.6, -3, 51.2, 25.6, 2]

# 文本编码器本地权重目录（config 里曾硬编码为解压前的失效路径，这里在运行时覆盖）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLIP_DIR = os.path.join(REPO_ROOT, 'clip-vit-base-patch32')
DEFAULT_ALBERT_DIR = os.path.join(REPO_ROOT, 'albert-base-v2')

MODALITY_LABELS = {'cam': 'camera', 'lidar': 'lidar', 'radar': 'radar'}


def fix_text_dirs(cfg, clip_dir, albert_dir):
    """递归修复 config 中失效的 CLIP/ALBERT 本地路径（训练时硬编码为 unzip 前路径）。"""
    # mmcv.Config 不是 dict 子类，需先解包其底层 _cfg_dict（嵌套值是 ConfigDict，属 dict 子类）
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
    """返回模型内所有 FUTR3DAttention 模块（带 MMDataParallel 包装时用 model.module）。"""
    modules = []
    root = getattr(model, 'module', model)
    for m in root.modules():
        if m.__class__.__name__ == 'FUTR3DAttention':
            modules.append(m)
    return modules


def reset_capture(modules):
    for m in modules:
        m._capture_fusion_weights = True
        m._fusion_weight_cache = {'gates': [], 'global_gates': [], 'ref_pts': [], 'order': None,
                                  'global_logits': [], 'spatial_scores': []}


def collect_capture(modules):
    """合并所有 decoder 层的 FUTR3DAttention 缓存（每层一个模块、各捕获 1 条 gates/ref_pts）。"""
    gates, global_gates, ref_pts, order = [], [], [], None
    for m in modules:
        c = m._fusion_weight_cache
        gates.extend(c['gates'])
        global_gates.extend(c['global_gates'])
        ref_pts.extend(c['ref_pts'])
        if c['order'] is not None:
            order = c['order']
    return {'gates': gates, 'global_gates': global_gates, 'ref_pts': ref_pts, 'order': order}


def scatter_to_bev(ref_pts, weights, pc_range, grid=512):
    """把 NQ 个 query 的标量权重按 (x, y) 参考点散点聚合到 BEV 网格（同格求均值）。

    ref_pts: [NQ, 3] 归一化 xyz（0~1）
    weights: [NQ] 每个 query 的权重
    returns: (map2d[H, W], extent=(xmin, xmax, ymin, ymax))
    """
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


def extract_weight_maps(cache, pc_range, grid=512):
    """从缓存中读取各 decoder layer 的 gates/ref_pts，输出 (mean_maps[M,H,W], order, global_gates[M])。"""
    if not cache['gates']:
        return None, cache['order'], None
    order = cache['order']
    M = len(order)
    layer_maps = []
    for gates_l, ref_l in zip(cache['gates'], cache['ref_pts']):
        g = gates_l.squeeze(0).numpy()  # [NQ, M]
        r = ref_l.squeeze(0).numpy()    # [NQ, 3]
        maps = [scatter_to_bev(r, g[:, s], pc_range, grid)[0] for s in range(M)]
        layer_maps.append(np.stack(maps, axis=0))  # [M, H, W]
    mean_maps = np.mean(np.stack(layer_maps, axis=0), axis=0)  # [M, H, W]
    global_gates = np.mean(
        np.stack([gg.squeeze(0).numpy() for gg in cache['global_gates']], axis=0),
        axis=0)  # [M]
    return mean_maps, order, global_gates


def plot_maps(mean_maps, order, global_gates, extent, sample_idx, combo, out_dir):
    H, W = mean_maps.shape[1], mean_maps.shape[2]
    xmin, xmax, ymin, ymax = extent
    M = len(order)
    fig, axes = plt.subplots(1, M, figsize=(4.2 * M + 1.5, 4.0), dpi=150)
    if M == 1:
        axes = [axes]
    for s, ax in enumerate(axes):
        im = ax.imshow(mean_maps[s], origin='lower', cmap='magma', vmin=0, vmax=1,
                       extent=[xmin, xmax, ymin, ymax], aspect='auto')
        ax.set_title(f"{MODALITY_LABELS.get(order[s], order[s])}  "
                     f"global={global_gates[s]:.3f}")
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='gate weight')
    fig.suptitle(f'{combo}  sample {sample_idx}')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(out_dir, exist_ok=True)
    suffix = '_mean' if M > 1 else ''
    path = os.path.join(out_dir, f'{sample_idx}{suffix}.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {path}')


def run_one(config_path, checkpoint, out_dir, num_samples, grid=512, clip_dir=None, albert_dir=None):
    print(f'\n=== {os.path.basename(config_path)}  <=  {checkpoint} ===')
    cfg = Config.fromfile(config_path)
    fix_text_dirs(cfg, clip_dir or DEFAULT_CLIP_DIR, albert_dir or DEFAULT_ALBERT_DIR)
    pc_range = list(cfg.model.pts_bbox_head.get('pc_range', DEFAULT_PC_RANGE))

    model = init_model(cfg, checkpoint, device='cuda:0')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    attn_modules = find_attention_modules(model)
    if not attn_modules:
        raise RuntimeError('未找到 FUTR3DAttention 模块，无法捕获 gate 权重')

    dataset = build_dataset(cfg.data.val)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False,
                             num_workers=0, collate_fn=collate, pin_memory=False)

    combo = os.path.splitext(os.path.basename(config_path))[0].replace('clip-gate1-prompt_', '').replace('clip-gate1-prompt-', '')
    done = 0
    for i, data in enumerate(data_loader):
        if done >= num_samples:
            break
        reset_capture(attn_modules)
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)

        # 合并所有 decoder 层（6 个 attention 模块）的缓存
        cache = collect_capture(attn_modules)
        mean_maps, order, global_gates = extract_weight_maps(cache, pc_range, grid)
        if mean_maps is None:
            print(f'  [warn] sample {i}: 该配置 ({os.path.basename(config_path)}) 无 per-query gate '
                  f'(fusion_mechanism 可能不是 adaptive/dynamic_gated)，跳过')
            break
        extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, grid)[1]
        sample_idx = f'sample_{i:06d}'
        plot_maps(mean_maps, order, global_gates, extent, sample_idx, combo, out_dir)
        done += 1


def main():
    parser = argparse.ArgumentParser(description='可视化多传感器 gate 权重 map')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--epoch', type=int, default=15, help='组合模式下使用的 epoch')
    parser.add_argument('--out-dir', type=str, default='work_dirs/feature_heatmaps_debug')
    parser.add_argument('--num-samples', type=int, default=3)
    parser.add_argument('--grid', type=int, default=512, help='BEV 网格分辨率（grid x grid）')
    parser.add_argument('--clip-dir', type=str, default=None, help='CLIP 本地权重目录（默认仓库根目录下 clip-vit-base-patch32）')
    parser.add_argument('--albert-dir', type=str, default=None, help='ALBERT 本地权重目录（默认仓库根目录下 albert-base-v2）')
    parser.add_argument('--all', action='store_true', help='遍历 COMBOS 中所有组合')
    args = parser.parse_args()

    if args.all:
        for combo, cfg_name in COMBOS.items():
            config_path = os.path.join(CONFIG_DIR, cfg_name)
            work_dir = os.path.join(WORK_DIR, cfg_name.replace('.py', ''))
            ckpt = os.path.join(work_dir, f'epoch_{args.epoch}.pth')
            if not os.path.exists(ckpt):
                print(f'[skip] 缺少 checkpoint: {ckpt}')
                continue
            out = os.path.join(args.out_dir, cfg_name.replace('.py', ''))
            run_one(config_path, ckpt, out, args.num_samples, args.grid,
                    args.clip_dir, args.albert_dir)
    else:
        if not args.config or not args.checkpoint:
            parser.error('请提供 --config 与 --checkpoint，或使用 --all')
        run_one(args.config, args.checkpoint, args.out_dir, args.num_samples, args.grid,
                args.clip_dir, args.albert_dir)


if __name__ == '__main__':
    main()
