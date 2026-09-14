#!/usr/bin/env python3
"""Fuse LiDAR/CAM/Radar checkpoints and expand fusion for Text.

Two-in-one utility:
1) Fuse weights from three checkpoints (camera as base, then overlay LiDAR and Radar
   modules by prefix) into a single FUTR3D-style state_dict.
2) Expand each decoder cross-attn `modality_fusion_layer.0.weight` to add columns
   for the Text modality, copying old columns and initializing the new text columns
   to zeros (so initial behavior matches 3-modality).

Usage examples:

  # A) Fuse three checkpoints then expand for text
  python tools/fuse_all_model_with_prompt.py \
      --cam work_dirs/detr3d_cam/detr3d_resnet101.pth \
      --lidar work_dirs/lidar_0075v_900q-modified-for-vod/latest.pth \
      --radar work_dirs/radar_0075v_900q-modified-for-vod/latest.pth \
      --out work_dirs/fused_checkpoints/fused_prompt_lidar_radar_cam.pth \
      --expand-for-text

  # B) Only expand an existing fused checkpoint for text
  python tools/fuseALL_model_with_prompt.py \
      --in-ckpt checkpoints/fused_lidar_cam_radar.pth \
      --out checkpoints/fused_lidar_cam_radar_text_ready.pth \
      --expand-for-text

Notes:
- The script is robust to checkpoints that store weights under different root keys
  ('state_dict', 'model', or raw state_dict).
- Prefixes used to pull LiDAR/Radar modules follow tools/fuseAll_model.py.
"""

import argparse
import os
import sys
from typing import Dict, Tuple

import torch


# Default prefixes that uniquely identify LiDAR / radar modules in FUTR3D.
LIDAR_PREFIXES = ('pts_',)
RADAR_PREFIXES = ('radar_',)


def _matches_prefix(key: str, prefixes) -> bool:
    for prefix in prefixes:
        if key.startswith(prefix) or key.startswith(f'module.{prefix}'):
            return True
    return False


def _filter_state_dict(state_dict: Dict[str, torch.Tensor], prefixes) -> Dict[str, torch.Tensor]:
    if not prefixes:
        return {}
    return {k: v for k, v in state_dict.items() if _matches_prefix(k, prefixes)}


def _load_state_dict(path: str) -> Tuple[Dict, Dict[str, torch.Tensor]]:
    obj = torch.load(path, map_location='cpu')
    if isinstance(obj, dict):
        if 'state_dict' in obj and isinstance(obj['state_dict'], dict):
            return obj, obj['state_dict']
        if 'model' in obj and isinstance(obj['model'], dict):
            return obj, obj['model']
        # raw state_dict?
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            return {'state_dict': obj}, obj
    raise RuntimeError(f'Unrecognized checkpoint structure: {path!r}')


def _save_state_dict(container: Dict, state_dict: Dict[str, torch.Tensor], out_path: str):
    if 'state_dict' in container and isinstance(container['state_dict'], dict):
        container['state_dict'] = state_dict
    elif 'model' in container and isinstance(container['model'], dict):
        container['model'] = state_dict
    else:
        container = {'state_dict': state_dict}
    meta = container.get('meta', {}) if isinstance(container, dict) else {}
    if isinstance(meta, dict):
        container['meta'] = meta
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save(container, out_path)


def fuse_three_ckpts(cam_path: str, lidar_path: str, radar_path: str) -> Dict[str, torch.Tensor]:
    base_obj, cam_sd = _load_state_dict(cam_path)
    _, lidar_sd = _load_state_dict(lidar_path)
    _, radar_sd = _load_state_dict(radar_path)
    fused = cam_sd.copy()
    fused.update(_filter_state_dict(lidar_sd, LIDAR_PREFIXES))
    fused.update(_filter_state_dict(radar_sd, RADAR_PREFIXES))
    print('[fuse] camera base + lidar prefixes + radar prefixes -> fused state_dict')
    return fused


def _is_already_text_expanded(w: torch.Tensor) -> bool:
    # Heuristic: input width >= 3 * output width
    out_dim, in_dim = w.shape
    return in_dim >= 3 * out_dim


def expand_fusion_for_text(state_dict: Dict[str, torch.Tensor], dry_run: bool = False) -> int:
    """Add Text columns to each fusion Linear, zeros init new columns.

    Returns number of modified tensors.
    """
    modified = 0
    for k, v in list(state_dict.items()):
        if not k.endswith('modality_fusion_layer.0.weight'):
            continue
        W = v
        if not isinstance(W, torch.Tensor) or W.ndim != 2:
            continue
        out_dim, in_dim = W.shape
        if _is_already_text_expanded(W):
            print(f'[skip] already expanded: {k} ({out_dim} x {in_dim})')
            continue
        new_in = in_dim + out_dim  # add one embed_dims block for Text
        print(f'[expand] {k}: ({out_dim} x {in_dim}) -> ({out_dim} x {new_in})')
        if dry_run:
            modified += 1
            continue
        W_new = W.new_zeros((out_dim, new_in))
        W_new[:, :in_dim] = W
        state_dict[k] = W_new
        # bias unchanged
        b_key = k[:-6] + 'bias'
        if b_key in state_dict:
            b = state_dict[b_key]
            if isinstance(b, torch.Tensor) and b.ndim == 1 and b.shape[0] == out_dim:
                pass
        modified += 1
    return modified


def main():
    parser = argparse.ArgumentParser(description='Fuse three modality ckpts and expand fusion for prompt text.')
    group = parser.add_argument_group('Inputs (choose A or B)')
    group.add_argument('--cam', type=str, help='Camera checkpoint path (A)')
    group.add_argument('--lidar', type=str, help='LiDAR checkpoint path (A)')
    group.add_argument('--radar', type=str, help='Radar checkpoint path (A)')
    group.add_argument('--in-ckpt', type=str, help='Existing fused checkpoint path (B)')
    parser.add_argument('--out', required=True, type=str, help='Output checkpoint path')
    parser.add_argument('--expand-for-text', action='store_true', help='Expand fusion layer to add text columns (zeros init).')
    parser.add_argument('--dry-run', action='store_true', help='Report modifications without writing output')
    args = parser.parse_args()

    # Validate inputs
    do_fuse = all([args.cam, args.lidar, args.radar])
    use_in = args.in_ckpt is not None
    if not do_fuse and not use_in:
        print('Error: specify either --cam/--lidar/--radar for fusion, or --in-ckpt for expansion-only.', file=sys.stderr)
        sys.exit(1)
    if do_fuse and use_in:
        print('Error: choose either fusion or expansion-only mode, not both.', file=sys.stderr)
        sys.exit(1)

    if do_fuse:
        state_dict = fuse_three_ckpts(args.cam, args.lidar, args.radar)
        container = {'state_dict': state_dict, 'meta': {'fused_from': {'cam': args.cam, 'lidar': args.lidar, 'radar': args.radar}}}
    else:
        container, state_dict = _load_state_dict(args.in_ckpt)
        print(f'[load] existing checkpoint: {args.in_ckpt}')

    if args.expand_for_text:
        n = expand_fusion_for_text(state_dict, dry_run=args.dry_run)
        print(f'[expand] fusion layers modified: {n}')

    if args.dry_run:
        print('[dry-run] not writing output')
        return

    _save_state_dict(container, state_dict, args.out)
    tag = 'fused+expanded' if (do_fuse and args.expand_for_text) else (
        'fused' if do_fuse else 'expanded')
    print(f'[done] wrote {tag} checkpoint -> {args.out}')


if __name__ == '__main__':
    main()

