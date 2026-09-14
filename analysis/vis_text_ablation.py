#!/usr/bin/env python3
"""文本引导点消融:量化每一处文本引导对检测结果的影响。

two_phase_text_guided 里文本引导共有 4 处(详见 SENSOR_ATTRIBUTION_ARCHIVE.md §8):
  1. Phase-1 text_scale ×3: sigmoid(query·text_proj × temp) 调制各传感器采样注意力 —— 活
  2. Phase-2 modality_gates: softmax(gate) 调制融合权重 —— 已崩塌(one-hot lidar)
  3. Phase-2 p2_final_cross_attn: 融合特征↔文本的最终交叉注意力 —— 未量化
  4. query↔text cross-attn: 生成 text_output_temp(1/2/3 的输入,本身不进 query)

本脚本对 4 个配置跑 head-only 前向,统计逐 query 置信度 / bbox 变化:
  A baseline         : 真实文本全开
  B P1_off           : p1_temp_*=0 → text_scale 恒为 sigmoid(0)=0.5(平铺) → P1 调制失效
  C P2_textattn_off  : p2_final_cross_attn.forward 替换为恒等 → 跳过融合特征↔文本交叉注意力
  D all_text_off     : text_tokens 置零 → 文本语义全部消失(保留 pad_mask 防 softmax NaN)

用法:
    python vis_text_ablation.py \
        --config plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py \
        --checkpoint work_dirs/two_phase_clip_lidar_radar_cam_fixed/epoch_10.pth \
        --out-dir work_dirs/text_ablation --num-samples 40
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
    DEFAULT_CLIP_DIR, DEFAULT_ALBERT_DIR, DEFAULT_PC_RANGE)


def _identity_mha(q, k, v):
    """替换 p2_final_cross_attn.forward:直接返回 query,跳过文本交叉注意力。"""
    return q, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', default='work_dirs/text_ablation')
    parser.add_argument('--num-samples', type=int, default=40)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--clip-dir', type=str, default=None)
    parser.add_argument('--albert-dir', type=str, default=None)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    fix_text_dirs(cfg, args.clip_dir or DEFAULT_CLIP_DIR, args.albert_dir or DEFAULT_ALBERT_DIR)

    device = args.device
    model = init_model(cfg, args.checkpoint, device=device)
    model.eval()
    wrapped = MMDataParallel(model, device_ids=[int(device.split(':')[-1])])
    attn_modules = find_attention_modules(model)
    assert attn_modules, '未找到 FUTR3DAttention 模块'

    # 保存原始 p2_final_cross_attn.forward 供恢复
    for m in attn_modules:
        if hasattr(m, 'p2_final_cross_attn') and m.p2_final_cross_attn is not None:
            m._orig_p2_cross_fwd = m.p2_final_cross_attn.forward

    dataset = build_dataset(cfg.data.test)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=False)
    print(f'测试集样本数: {len(dataset)}')

    # ---- monkeypatch extract_feat 捕获特征 + text ----
    feat_capture = {}
    orig_extract_feat = model.extract_feat

    def wrapped_extract_feat(*args, **kwargs):
        out = orig_extract_feat(*args, **kwargs)
        img_feats, pts_feats, radar_feats, text_feats = out
        feat_capture['img'] = [f.detach().clone() for f in img_feats]
        feat_capture['pts'] = [f.detach().clone() for f in pts_feats]
        feat_capture['radar'] = [f.detach().clone() for f in radar_feats]
        feat_capture['text'] = copy.deepcopy(text_feats)
        feat_capture['img_metas'] = kwargs.get('img_metas', args[3] if len(args) > 3 else None)
        return out

    model.extract_feat = wrapped_extract_feat

    MODES = ['A_baseline', 'B_p1_off', 'C_p2textattn_off', 'D_alltext_off']
    summary_rows = []

    for sample_idx, data in enumerate(loader):
        if sample_idx >= args.num_samples:
            break

        reset_capture(attn_modules)
        feat_capture.clear()
        with torch.no_grad():
            wrapped(return_loss=False, rescale=True, **data)
        for m in attn_modules:
            m._capture_fusion_weights = False

        # 准备 D 的置零文本
        text_zero = copy.deepcopy(feat_capture['text'])
        if isinstance(text_zero, dict) and text_zero.get('token') is not None:
            text_zero['token'] = torch.zeros_like(text_zero['token'])
        else:
            text_zero = None  # 没有文本就退化为 A

        stats = {'sample': sample_idx}
        base_cls = base_bbox = None
        for mode in MODES:
            # ---- 施加配置 ----
            for m in attn_modules:
                if mode == 'A_baseline':
                    if m.p1_temp_lidar is not None:
                        m.p1_temp_lidar.data.fill_(1.0)
                    if m.p1_temp_img is not None:
                        m.p1_temp_img.data.fill_(1.0)
                    if m.p1_temp_radar is not None:
                        m.p1_temp_radar.data.fill_(1.0)
                    if hasattr(m, 'p2_final_cross_attn') and m.p2_final_cross_attn is not None:
                        m.p2_final_cross_attn.forward = m._orig_p2_cross_fwd
                elif mode == 'B_p1_off':
                    if m.p1_temp_lidar is not None:
                        m.p1_temp_lidar.data.fill_(0.0)
                    if m.p1_temp_img is not None:
                        m.p1_temp_img.data.fill_(0.0)
                    if m.p1_temp_radar is not None:
                        m.p1_temp_radar.data.fill_(0.0)
                    if hasattr(m, 'p2_final_cross_attn') and m.p2_final_cross_attn is not None:
                        m.p2_final_cross_attn.forward = m._orig_p2_cross_fwd
                elif mode == 'C_p2textattn_off':
                    if hasattr(m, 'p2_final_cross_attn') and m.p2_final_cross_attn is not None:
                        m.p2_final_cross_attn.forward = _identity_mha

            text_feats = feat_capture['text']
            if mode == 'D_alltext_off':
                text_feats = text_zero

            with torch.no_grad():
                out = model.pts_bbox_head(
                    feat_capture['pts'], feat_capture['img'], feat_capture['radar'],
                    feat_capture['img_metas'], text_feats=text_feats)
            cls = out[0][-1].sigmoid().max(dim=-1).values.squeeze(0).cpu().numpy()  # [NQ]
            bbox = out[1][-1].squeeze(0).cpu().numpy()  # [NQ, dim]

            if mode == 'A_baseline':
                base_cls, base_bbox = cls, bbox

            # 统计相对 A 的差异
            stats[f'{mode}_mean_conf'] = float(cls.mean())
            stats[f'{mode}_n_det'] = int((cls > 0.3).sum())
            if base_cls is not None and mode != 'A_baseline':
                stats[f'{mode}_delta_cls_absmean'] = float(np.abs(cls - base_cls).mean())
                stats[f'{mode}_delta_cls_mean'] = float((cls - base_cls).mean())
                stats[f'{mode}_n_changed'] = int((np.abs(cls - base_cls) > 1e-3).sum())
                if base_bbox.shape == bbox.shape:
                    stats[f'{mode}_delta_bbox_l1'] = float(np.abs(bbox - base_bbox).mean())

        summary_rows.append(stats)
        if (sample_idx + 1) % 10 == 0:
            print(f'  已处理 {sample_idx + 1} 个样本')

    model.extract_feat = orig_extract_feat
    # 恢复
    for m in attn_modules:
        if hasattr(m, 'p2_final_cross_attn') and m.p2_final_cross_attn is not None:
            m.p2_final_cross_attn.forward = m._orig_p2_cross_fwd

    # ---- 汇总 ----
    os.makedirs(args.out_dir, exist_ok=True)
    keys = summary_rows[0].keys()
    csv_path = os.path.join(args.out_dir, '_summary.csv')
    with open(csv_path, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in summary_rows:
            f.write(','.join(str(r[k]) for k in keys) + '\n')

    n = len(summary_rows)
    print(f'\n=== 文本引导消融({n} 样本, epoch_10) ===')
    print(f'{"配置":<22}{"mean_conf":>10}{"n_det>0.3":>12}{"|Δcls| 相对A":>14}{"Δbbox L1 相对A":>16}')
    for mode in MODES:
        mc = np.mean([r[f'{mode}_mean_conf'] for r in summary_rows])
        nd = int(np.mean([r[f'{mode}_n_det'] for r in summary_rows]))
        row = f'{mode:<22}{mc:>10.4f}{nd:>12}'
        if mode != 'A_baseline':
            dc = np.mean([r[f'{mode}_delta_cls_absmean'] for r in summary_rows])
            dl = np.mean([r[f'{mode}_delta_bbox_l1'] for r in summary_rows])
            row += f'{dc:>14.4f}{dl:>16.4f}'
        print(row)
    print(f'\n逐样本统计 CSV: {csv_path}')


if __name__ == '__main__':
    main()
