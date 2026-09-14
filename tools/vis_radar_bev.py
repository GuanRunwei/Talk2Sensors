#!/usr/bin/env python3
"""
Visualize radar points (converted to LiDAR frame) and 3D boxes in BEV.

It reuses the exact conversion used in mmdet3d/datasets/pipelines/loading.py:
    T_rad_to_lidar = inv(lidar2img_P0) @ radar2img_P0

Features:
- Load dataset from a given config (resolves plugins automatically)
- Optionally override test dataset roots/ann_file/split from CLI
- Draw radar points (XY in LiDAR frame) and GT boxes in BEV
- Optionally overlay predicted boxes from a MMDet3D results pkl (--pred-pkl)

Usage examples:

  # Visualize a few training samples with GT boxes
  python tools/vis_radar_bev.py \
      plugin/futr3d/configs/radar_only/radar_0075v_900q-modified-for-vod.py \
      --indices 0 10 20 \
      --split training \
      --ann-file data/TJ4D/lidar/kitti-TJ4D_infos_train.pkl \
      --data-root data/TJ4D/lidar \
      --data-root-radar data/TJ4D/radar \
      --out-dir work_dirs/debug_vis

  # Overlay predictions produced by tools/test.py --out results.pkl
  python tools/vis_radar_bev.py \
      plugin/futr3d/configs/radar_only/radar_0075v_900q-modified-for-vod.py \
      --indices 0 10 20 \
      --split training \
      --ann-file data/TJ4D/lidar/kitti-TJ4D_infos_train.pkl \
      --data-root data/TJ4D/lidar \
      --data-root-radar data/TJ4D/radar \
      --pred-pkl path/to/results.pkl \
      --out-dir work_dirs/debug_vis
"""

import argparse
import os
import os.path as osp
from typing import Dict, Any, List

import numpy as np
import mmcv
from mmcv import Config
import matplotlib.pyplot as plt

from mmdet3d.datasets import build_dataset
from mmdet3d.core.bbox import box_np_ops


def _import_plugins_from_cfg(cfg: Config, cfg_path: str) -> None:
    """Match plugin import logic from tools/test.py."""
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir') and cfg.plugin_dir:
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            importlib.import_module(_module_path)
        else:
            _module_dir = os.path.dirname(cfg_path)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            importlib.import_module(_module_path)


def _build_test_dataset(cfg: Config, overrides: Dict[str, Any]):
    test_cfg = cfg.data.test
    for k, v in overrides.items():
        # nested keys like data.test.ann_file not used; we pass direct overrides
        setattr(test_cfg, k, v)
    return build_dataset(test_cfg)


def _load_radar_points(bin_path: str, load_dim: int = 7, use_dim: List[int] = None) -> np.ndarray:
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, load_dim)
    if use_dim is None:
        use_dim = list(range(load_dim))
    pts = pts[:, use_dim]
    return pts


def _radar_to_lidar_points(radar_pts_xyz: np.ndarray, lidar2img_P0: np.ndarray, radar2img_P0: np.ndarray) -> np.ndarray:
    """Apply T_rad->lidar = inv(lidar2img_P0) @ radar2img_P0 on XYZ (homogeneous)."""
    assert radar_pts_xyz.shape[1] >= 3
    ones = np.ones((radar_pts_xyz.shape[0], 1), dtype=radar_pts_xyz.dtype)
    pts4 = np.concatenate([radar_pts_xyz[:, :3], ones], axis=1)  # [N,4]
    T = np.linalg.inv(lidar2img_P0) @ radar2img_P0
    pts_l4 = (T @ pts4.T).T
    return pts_l4[:, :3]


def _bev_plot(points_xy: np.ndarray, gt_boxes_lidar: np.ndarray = None, pred_boxes_lidar: np.ndarray = None,
              pc_range: List[float] = None, title: str = None, out_path: str = None, show: bool = False):
    plt.figure(figsize=(8, 8))
    ax = plt.gca()

    if pc_range is not None:
        x_min, y_min, _, x_max, y_max, _ = pc_range
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.3)

    # Radar points in blue
    if points_xy.size > 0:
        ax.scatter(points_xy[:, 0], points_xy[:, 1], s=1, c='tab:blue', alpha=0.6, label='radar pts (in LiDAR)')

    def draw_boxes(boxes: np.ndarray, color: str, label: str):
        if boxes is None or len(boxes) == 0:
            return
        # boxes: [N, 7] (x, y, z, w, l, h, yaw_lidar)
        for b in boxes:
            x, y, _, w, l, _, yaw = b
            # rectangle corners in BEV (around center)
            cosa, sina = np.cos(yaw), np.sin(yaw)
            dx = np.array([ l/2,  l/2, -l/2, -l/2])
            dy = np.array([ w/2, -w/2, -w/2,  w/2])
            # rotate and translate
            xs = x + dx * cosa - dy * sina
            ys = y + dx * sina + dy * cosa
            ax.plot(np.r_[xs, xs[0]], np.r_[ys, ys[0]], color=color, linewidth=1.5)
        ax.plot([], [], color=color, label=label)  # legend handle

    draw_boxes(gt_boxes_lidar, 'tab:green', 'GT boxes (LiDAR)')
    draw_boxes(pred_boxes_lidar, 'tab:red', 'Pred boxes (LiDAR)')

    if title:
        ax.set_title(title)
    ax.legend(loc='upper right')

    if out_path:
        mmcv.mkdir_or_exist(osp.dirname(out_path) or '.')
        plt.savefig(out_path, dpi=150)
        print(f'[save] {out_path}')
    if show:
        plt.show()
    plt.close()


def _pred_boxes_for_idx_from_pkl(det_annos: List[Dict[str, Any]], idx: int, info: Dict[str, Any]) -> np.ndarray:
    """Extract prediction boxes for a sample_idx from results.pkl and convert to LiDAR frame using calib in info.

    det_annos uses KITTI cam-format fields: location (in camera), dimensions (l,h,w), rotation_y. We convert via
    box_np_ops.box_camera_to_lidar(rect @ Trv2c inverse path in the util.
    """
    recs = [a for a in det_annos if int(a.get('sample_idx', -1)) == int(idx)]
    if not recs:
        # Some result dumps may lack sample_idx; fallback to position in list
        # Not reliable, but try: dataset ordering assumed contiguous
        return np.zeros((0, 7), dtype=np.float32)

    rect = info['calib']['R0_rect'].astype(np.float32)
    Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
    out_list = []
    for a in recs:
        if len(a.get('location', [])) == 0:
            continue
        loc = np.asarray(a['location'], dtype=np.float32)
        dims = np.asarray(a['dimensions'], dtype=np.float32)  # l,h,w in KITTI cam coords
        rots = np.asarray(a['rotation_y'], dtype=np.float32)
        if loc.ndim == 1:
            loc = loc[None, :]
            dims = dims[None, :]
            rots = rots[None]
        boxes_cam = np.concatenate([loc, dims, rots[:, None]], axis=1)  # [N, 7]
        boxes_lidar = box_np_ops.box_camera_to_lidar(boxes_cam, rect, Trv2c)
        out_list.append(boxes_lidar)
    if not out_list:
        return np.zeros((0, 7), dtype=np.float32)
    return np.concatenate(out_list, axis=0)


def main():
    ap = argparse.ArgumentParser(description='Visualize radar points and 3D boxes (BEV) using repo transforms')
    ap.add_argument('config', type=str, help='Path to config (uses data.test)')
    ap.add_argument('--indices', type=int, nargs='+', default=[0], help='Sample indices to visualize')
    ap.add_argument('--split', type=str, default=None, help="Override data.test.split (e.g., 'training')")
    ap.add_argument('--ann-file', type=str, default=None, help='Override data.test.ann_file')
    ap.add_argument('--data-root', type=str, default=None, help='Override data.test.data_root')
    ap.add_argument('--data-root-radar', type=str, default=None, help='Override data.test.data_root_radar')
    ap.add_argument('--out-dir', type=str, default=None, help='Where to save images')
    ap.add_argument('--show', action='store_true', help='Show interactive windows')
    ap.add_argument('--pred-pkl', type=str, default=None, help='Optional results.pkl from tools/test.py to overlay predictions')
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    _import_plugins_from_cfg(cfg, args.config)

    overrides = {}
    if args.split is not None:
        overrides['split'] = args.split
    if args.ann_file is not None:
        overrides['ann_file'] = args.ann_file
    if args.data_root is not None:
        overrides['data_root'] = args.data_root
    if args.data_root_radar is not None:
        overrides['data_root_radar'] = args.data_root_radar

    dataset = _build_test_dataset(cfg, overrides)

    pc_range = None
    try:
        pc_range = cfg.model.get('test_cfg', {}).get('pts', {}).get('post_center_range', None)
        # some configs use point_cloud_range instead
        if pc_range is None:
            pc_range = cfg.get('point_cloud_range', None)
    except Exception:
        pc_range = None

    det_annos = None
    if args.pred_pkl is not None:
        det_annos = mmcv.load(args.pred_pkl)
        if not isinstance(det_annos, list):
            print(f"[warn] Unexpected pred pkl format: {type(det_annos)}; overlay will be skipped.")
            det_annos = None

    for local_i, idx in enumerate(args.indices):
        if idx < 0 or idx >= len(dataset.data_infos):
            print(f'[skip] index out of range: {idx}')
            continue
        info = dataset.data_infos[idx]
        sample_idx = info['image']['image_idx']

        # Paths for radar and lidar pointclouds
        # Use dataset helpers to respect split roots
        lidar_bin = dataset._get_pts_filename(sample_idx)
        radar_bin = dataset._get_pts_filename_radar(sample_idx) if hasattr(dataset, '_get_pts_filename_radar') else None
        if radar_bin is None:
            print('[error] Dataset does not have radar root configured (use_radar=False?).')
            return 2

        # Load radar (XYZ use first 3 dims of 7)
        radar_pts = _load_radar_points(radar_bin, load_dim=7, use_dim=[0, 1, 2, 3, 4, 5, 6])
        radar_xyz = radar_pts[:, :3]

        # Build lidar2img_P0 and radar2img_P0 like in KittiDataset.get_data_info
        rect = info['calib']['R0_rect'].astype(np.float32)
        Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
        P0 = info['calib']['P0'].astype(np.float32)
        # When using Talk2SensorDataset, Tr_radar_to_cam exists; for plain KittiDataset+radar we also expect it
        if 'Tr_radar_to_cam' not in info['calib']:
            print('[warn] Missing Tr_radar_to_cam in calib; cannot convert radar to LiDAR correctly.')
            return 3
        Trr2c = info['calib']['Tr_radar_to_cam'].astype(np.float32)

        lidar2img_P0 = P0 @ rect @ Trv2c
        radar2img_P0 = P0 @ rect @ Trr2c

        radar_in_lidar = _radar_to_lidar_points(radar_xyz, lidar2img_P0, radar2img_P0)

        # Get GT boxes already converted to LiDAR by dataset
        ann = dataset.get_ann_info(idx)
        gt_boxes_lidar = ann['gt_bboxes_3d'].tensor.numpy() if ann is not None and len(ann['gt_bboxes_3d']) > 0 else np.zeros((0, 7), dtype=np.float32)

        # Optional predicted boxes (convert from camera to LiDAR using calib)
        pred_boxes_lidar = None
        if det_annos is not None:
            pred_boxes_lidar = _pred_boxes_for_idx_from_pkl(det_annos, sample_idx, info)

        title = f'idx={sample_idx} | radar pts: {radar_in_lidar.shape[0]} | GT: {len(gt_boxes_lidar)}'
        out_path = None
        if args.out_dir is not None:
            out_path = osp.join(args.out_dir, f'bev_{sample_idx:06d}.png')
        _bev_plot(radar_in_lidar[:, :2], gt_boxes_lidar, pred_boxes_lidar, pc_range, title, out_path, show=args.show)


if __name__ == '__main__':
    main()

