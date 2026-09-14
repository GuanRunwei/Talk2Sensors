#!/usr/bin/env python3
"""提取 two_phase_text_guided（SPMA）的样本级模态门控权重。

two_phase 的门控 `p2_modality_gates` 输出是**样本级**的 [B, M]（对 900 个 query 取平均后
再出 [cam,lidar,radar] 三个权重），不是逐 query 的 [B,NQ,M]。本脚本遍历全部样本，把
每个 decoder layer 的 modality_gates（softmax 权重）与 gate_logits（原始 logits）写入 CSV，
用于判断门控是否退化（饱和成 one-hot / 固定比值），与 gate1(adaptive) 的 1:2 结果对比。

用法：
    python extract_two_phase_gate_weights.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam/epoch_80.pth \
        --out-prefix work_dirs/two_phase_gate_weights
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLIP_DIR = os.path.join(REPO_ROOT, 'clip-vit-base-patch32')
DEFAULT_ALBERT_DIR = os.path.join(REPO_ROOT, 'albert-base-v2')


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
        m._fusion_weight_cache = {'gates': [], 'global_gates': [], 'ref_pts': [], 'order': None,
                                  'global_logits': [], 'spatial_scores': [],
                                  'modality_gates': [], 'gate_logits': [],
                                  'text_scale_lidar': [], 'text_scale_img': [],
                                  'text_scale_radar': []}


def collect_capture(modules):
    modality_gates, gate_logits, order = [], [], None
    for m in modules:
        c = m._fusion_weight_cache
        modality_gates.extend(c['modality_gates'])
        gate_logits.extend(c['gate_logits'])
        if c['order'] is not None:
            order = c['order']
    return modality_gates, gate_logits, order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-prefix', default='work_dirs/two_phase_gate_weights')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    fix_text_dirs(cfg, DEFAULT_CLIP_DIR, DEFAULT_ALBERT_DIR)

    model = init_model(cfg, args.checkpoint, device=args.device)
    model = MMDataParallel(model, device_ids=[int(args.device.split(':')[-1])])
    model.eval()

    attn_modules = find_attention_modules(model)
    assert attn_modules, '未找到 FUTR3DAttention 模块'
    print(f'找到 {len(attn_modules)} 个 FUTR3DAttention 模块（应为 decoder 层数）')

    if args.split == 'train':
        # 与 vis_text_scale_train.py 一致：用 test 的确定性 pipeline（无增强），
        # ann_file 换成 train pkl，只保留有 prompt 的样本（无 prompt 的 text 门控无意义）。
        data_cfg = copy.deepcopy(dict(cfg.data.test))
        data_cfg['ann_file'] = cfg.data.train.dataset.ann_file
        dataset = build_dataset(data_cfg)
        n_total = len(dataset.data_infos)
        dataset.data_infos = [info for info in dataset.data_infos
                              if info.get('prompt') and info['prompt'].get('text_prompt', '').strip()]
        print(f'train 全量 {n_total}，过滤后有 prompt 的 {len(dataset.data_infos)} 条')
    else:
        dataset = build_dataset(cfg.data[args.split])
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)
    print(f'数据集样本数: {len(dataset)}')

    per_layer_path = args.out_prefix + '_per_layer.csv'
    mean_path = args.out_prefix + '_mean.csv'
    rows = []
    mean_rows = []

    for i, data in enumerate(loader):
        reset_capture(attn_modules)
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        modality_gates, gate_logits, order = collect_capture(attn_modules)

        if not modality_gates:
            print(f'[warn] sample {i}: 未捕获到 modality_gates（fusion_mechanism 可能不是 two_phase_text_guided）')
            break

        # 每个 modality_gates/gate_logits 形状 [1, M]
        per_layer = []
        for layer, (mg, gl) in enumerate(zip(modality_gates, gate_logits)):
            mg = mg.squeeze(0).cpu().numpy()  # [M]
            gl = gl.squeeze(0).cpu().numpy()  # [M]
            per_layer.append((mg, gl))
            rows.append([i, layer] + mg.tolist() + gl.tolist())

        # 6 层平均
        mean_w = np.mean([p[0] for p in per_layer], axis=0)
        mean_rows.append([i] + mean_w.tolist())

        if (i + 1) % 100 == 0:
            print(f'  已处理 {i + 1} 个样本')

    order_str = ','.join(order) if order else 'cam,lidar,radar'
    header = ['sample_idx', 'layer'] + [f'{s}' for s in order] + [f'{s}_logit' for s in order]
    with open(per_layer_path, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in rows:
            f.write(','.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in r) + '\n')

    with open(mean_path, 'w') as f:
        f.write('sample_idx,' + ','.join(order) + '\n')
        for r in mean_rows:
            f.write(','.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in r) + '\n')

    print(f'\n=== 结果 ===')
    print(f'per-layer CSV: {per_layer_path} ({len(rows)} 行 = {len(mean_rows)} 样本 × {len(attn_modules)} 层)')
    print(f'mean CSV:      {mean_path} ({len(mean_rows)} 行)')

    # ---- 汇总统计（直接回答是否退化）----
    M = len(order)
    wmat_mean = np.array([r[1:] for r in mean_rows])        # [N, M]  6层平均权重
    wmat_all = np.array([r[2:2+M] for r in rows])           # [N*L, M] 所有层权重
    logit_all = np.array([r[2+M:] for r in rows])           # [N*L, M] 所有层 logits

    print(f'\n门控权重 (softmax, 6层平均) 统计：')
    for j, s in enumerate(order):
        print(f'  {s:6s}: min={wmat_mean[:, j].min():.4f}  max={wmat_mean[:, j].max():.4f}  '
              f'mean={wmat_mean[:, j].mean():.4f}  std={wmat_mean[:, j].std():.4f}')

    print(f'\n门控 logits (所有层) 量级：')
    for j, s in enumerate(order):
        print(f'  {s:6s} logit: min={logit_all[:, j].min():.3f}  max={logit_all[:, j].max():.3f}  '
              f'|mean|={np.abs(logit_all[:, j]).mean():.3f}')

    # 唯一组合计数（判断是否固定比值，像 gate1 那样）
    rounded = np.round(wmat_all, 4)
    combos = {}
    for row in rounded:
        key = tuple(row.tolist())
        combos[key] = combos.get(key, 0) + 1
    print(f'\n唯一 [{" ".join(order)}] 组合数（4位小数）: {len(combos)}')
    for combo, cnt in sorted(combos.items(), key=lambda kv: -kv[1])[:10]:
        print(f'  {cnt:6d}  {combo}')

    # 是否有 one-hot（任一模态权重 > 0.95）
    n_onehot = int((wmat_all > 0.95).any(axis=1).sum())
    print(f'\n出现 one-hot（某模态权重>0.95）的(样本,层)数: {n_onehot} / {len(wmat_all)}')


if __name__ == '__main__':
    main()
