#!/usr/bin/env python3
"""对训练集（仅含 prompt 的样本）提取 two_phase phase-1 文本调制因子统计。

与 vis_text_scale_maps.py 的区别：
  - 数据源换成 train pkl（kitti-prompt_infos_train.pkl，共 5139 条，其中 1651 条
    text_prompt 为空），只保留 3488 条有 prompt 的；
  - 仍使用 test 的确定性 pipeline（无翻转/无增强），test_mode=True；
  - 每样本存统计 + prompt 文本到 CSV，仅对"非平铺"样本保存图片（否则 3488 张太重）。

用法：
    python vis_text_scale_train.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam_fixed/epoch_80.pth \
        --out-dir work_dirs/text_scale_maps_train
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import copy
import os

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmdet3d.apis import init_model
from mmdet3d.datasets import build_dataset
from torch.utils.data import DataLoader

import plugin.futr3d  # noqa: F401

from vis_text_scale_maps import (
    fix_text_dirs, find_attention_modules, reset_capture, collect_capture,
    scatter_to_bev, plot_maps, DEFAULT_CLIP_DIR, DEFAULT_ALBERT_DIR, DEFAULT_PC_RANGE)

STD_THRESH = 1e-4  # 判定"平铺"的 std 阈值（与 test 分析一致）


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', default='work_dirs/text_scale_maps_train')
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

    # 用 test 的确定性 pipeline，但 ann_file 换成 train pkl
    data_cfg = copy.deepcopy(dict(cfg.data.test))
    data_cfg['ann_file'] = cfg.data.train.dataset.ann_file
    dataset = build_dataset(data_cfg)
    n_total = len(dataset.data_infos)
    dataset.data_infos = [info for info in dataset.data_infos
                          if info.get('prompt') and info['prompt'].get('text_prompt', '').strip()]
    n_keep = len(dataset.data_infos)
    print(f'train 全量 {n_total}，过滤后有 prompt 的 {n_keep} 条')

    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)

    keys = ['lidar', 'img', 'radar']
    header = ['train_idx', 'prompt']
    for key in keys:
        header += [f'{key}_mean', f'{key}_std', f'{key}_min', f'{key}_max']

    summary_rows = []
    nonflat_dir = os.path.join(args.out_dir, 'nonflat')
    n_nonflat = 0
    for i, data in enumerate(loader):
        reset_capture(attn_modules)
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        ref_pts, scales = collect_capture(attn_modules)

        if not ref_pts or (not scales['lidar'] and not scales['img'] and not scales['radar']):
            print(f'[warn] sample {i}: 未捕获到数据，跳过')
            break

        r = ref_pts[0].squeeze(0).numpy()  # [NQ, 3]
        prompt = dataset.data_infos[i]['prompt']['text_prompt'].strip()

        row = [i, prompt]
        w_by_key = {}
        mean_maps = {}
        is_nonflat = False
        for key in keys:
            if scales[key]:
                arr = np.stack([s.squeeze(0).numpy() for s in scales[key]], axis=0)  # [L, NQ]
                w = arr.mean(axis=0)  # [NQ]
                w_by_key[key] = w
                mean_maps[key] = scatter_to_bev(r, w, pc_range, args.grid)[0]
                if w.std() > STD_THRESH:
                    is_nonflat = True
            else:
                mean_maps[key] = np.zeros((args.grid, args.grid))

        for key in keys:
            if key in w_by_key:
                w = w_by_key[key]
                row += [float(w.mean()), float(w.std()), float(w.min()), float(w.max())]
            else:
                row += [np.nan, np.nan, np.nan, np.nan]
        summary_rows.append(row)

        if is_nonflat:
            n_nonflat += 1
            extent = scatter_to_bev(np.zeros((1, 3)), np.zeros(1), pc_range, args.grid)[1]
            plot_maps(mean_maps, extent, i, nonflat_dir)

        if (i + 1) % 200 == 0:
            print(f'  已处理 {i + 1}/{n_keep} 个样本（非平铺累计 {n_nonflat}）')

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, '_summary.csv')
    with open(csv_path, 'w') as f:
        f.write(','.join(header) + '\n')
        for row in summary_rows:
            f.write(','.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in row) + '\n')
    print(f'\n每样本统计 CSV: {csv_path} ({len(summary_rows)} 行)')

    arr = np.array([r[2:] for r in summary_rows], dtype=float)  # [N, 3*4]
    print(f'\n=== 训练集（仅 prompt）text_scale 是否随 query 变化（std 阈值 {STD_THRESH}）===')
    for j, key in enumerate(keys):
        std_col = j * 4 + 1
        mean_col = j * 4 + 0
        stds = arr[:, std_col]
        means = arr[:, mean_col]
        n_flat = int((stds < STD_THRESH).sum())
        print(f'  {key:6s}: {n_flat}/{len(summary_rows)} 个样本平铺'
              f'  | 非平铺 {len(summary_rows) - n_flat} 个'
              f'  | mean 值域 [{means.min():.4f}, {means.max():.4f}]'
              f'  | std 值域 [{stds.min():.6f}, {stds.max():.6f}]')
    print(f'\n任一模态非平铺的样本总数: {n_nonflat}，图片存于 {nonflat_dir}/')


if __name__ == '__main__':
    main()
