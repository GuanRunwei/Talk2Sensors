#!/usr/bin/env python3
"""
Export BEV visualization with lidar + radar points and predicted 3D boxes.

Uses Open3D (mmdet3d's official 3D visualizer) and captures a top-down BEV
screenshot.  LiDAR and radar points are drawn only when present in the data
pipeline (data-driven).

For each selected frame:
  - Runs model inference
  - Renders BEV via Open3D with:
      * lidar points (blue)
      * radar points in LiDAR frame (orange) — only if radar in data
      * predicted 3D boxes as red wireframes
  - Captures top-down screenshot

Usage:
  python tools/A_export_bev.py \\
      --config plugin/futr3d/configs/prompt_cam_lidar_radar/clip-gate1-prompt_lidar.py \\
      --checkpoint work_dirs/clip-gate1-prompt_lidar/epoch_30.pth \\
      --out-dir vis_all_model/clip-gate1-prompt_lidar/epoch_30_bev \\
      --indices 0 50 100 150 200
"""

import argparse
import copy
import os
import os.path as osp
import warnings
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import mmcv
from mmcv import Config
from mmcv.parallel import scatter, DataContainer as DC

from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model
from mmdet3d.core import Box3DMode
from mmdet3d.core.bbox import LiDARInstance3DBoxes

try:
    import open3d as o3d
    from open3d import geometry
    _HAS_OPEN3D = True
except ImportError:
    _HAS_OPEN3D = False


# ---------------------------------------------------------------------------
#  Helper: 3D box edges (12 edge pairs connecting the 8 corners)
# ---------------------------------------------------------------------------
# 3D box edges for LiDARInstance3DBoxes corner layout:
# bottom=[0,2,6,4], top=[1,3,7,5]
# Each pair: (bottom, top), i.e. (0,1), (2,3), (6,7), (4,5)
_BOX_EDGES_BOTTOM = np.array([[0,2],[2,6],[6,4],[4,0]], dtype=np.int32)
_BOX_EDGES_TOP    = np.array([[1,3],[3,7],[7,5],[5,1]], dtype=np.int32)
_BOX_EDGES_VERT   = np.array([[0,1],[2,3],[6,7],[4,5]], dtype=np.int32)


# ---------------------------------------------------------------------------
#  Model / data helpers
# ---------------------------------------------------------------------------
def _import_plugins_from_cfg(cfg: Config, cfg_path: str) -> None:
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
            plugin_module = cfg.plugin.replace('/', '.')
            importlib.import_module(plugin_module)


def _load_model(cfg_path: str, ckpt_path: str, device: str = 'cuda:0'):
    cfg = Config.fromfile(cfg_path)
    _import_plugins_from_cfg(cfg, cfg_path)
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    map_loc = device if device.startswith('cuda') else 'cpu'
    mmcv.runner.load_checkpoint(model, ckpt_path, map_location=map_loc, strict=False)
    model.cfg = cfg
    model.to(device)
    model.eval()
    return cfg, model


def _build_loader(cfg: Config, distributed: bool = False):
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset, samples_per_gpu=1,
        workers_per_gpu=cfg.data.get('workers_per_gpu', 2),
        dist=distributed, shuffle=False)
    return dataset, loader


def _extract_pred_boxes(result):
    sample = result[0]
    if 'pts_bbox' in sample:
        pred = sample['pts_bbox']
    elif 'img_bbox' in sample:
        pred = sample['img_bbox']
    else:
        pred = sample
    boxes = pred['boxes_3d'].tensor.detach().cpu().numpy()
    scores = pred['scores_3d'].detach().cpu().numpy()
    return boxes, scores


def _radar_to_lidar_points(radar_xyz: np.ndarray,
                           lidar2img_P0: np.ndarray,
                           radar2img_P0: np.ndarray) -> np.ndarray:
    """Convert radar points to LiDAR coordinate frame."""
    ones = np.ones((radar_xyz.shape[0], 1), dtype=radar_xyz.dtype)
    pts4 = np.concatenate([radar_xyz[:, :3], ones], axis=1)
    T = np.linalg.inv(lidar2img_P0) @ radar2img_P0
    pts_l4 = (T @ pts4.T).T
    return pts_l4[:, :3]


# ---------------------------------------------------------------------------
#  Open3D BEV rendering
# ---------------------------------------------------------------------------
def _render_bev_o3d(lidar_xyz: Optional[np.ndarray],
                    radar_xyz_lidar: Optional[np.ndarray],
                    pred_boxes_lidar: np.ndarray,
                    pc_range: List[float],
                    out_path: str,
                    point_size: float = 2.0):
    """Render a BEV (top-down) view using Open3D and save screenshot.

    Args:
        lidar_xyz: LiDAR points (N, 3) in LiDAR frame, or None.
        radar_xyz_lidar: Radar points (N, 3) in LiDAR frame, or None.
        pred_boxes_lidar: Predicted 3D boxes (M, 7) in LiDAR format
                          [x, y, z, w, l, h, yaw].
        pc_range: [x_min, y_min, z_min, x_max, y_max, z_max].
        out_path: Output PNG path.
        point_size: Open3D point size.
    """
    # --- Try Open3D, fall back to matplotlib if headless rendering unavailable ---
    if not _HAS_OPEN3D:
        _render_bev_mpl(lidar_xyz, radar_xyz_lidar, pred_boxes_lidar,
                        pc_range, out_path)
        return

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='BEV', width=1200, height=1200, visible=False)
    vc = vis.get_view_control()

    if vc is None:
        # Headless rendering not supported on this machine → fall back
        vis.destroy_window()
        _render_bev_mpl(lidar_xyz, radar_xyz_lidar, pred_boxes_lidar,
                        pc_range, out_path)
        return

    # --- LiDAR points (blue) ---
    if lidar_xyz is not None and lidar_xyz.shape[0] > 0:
        pts = lidar_xyz[:, :3].copy()
        if pts.shape[0] > 80000:
            idx = np.random.choice(pts.shape[0], 80000, replace=False)
            pts = pts[idx]
        pcd = geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.paint_uniform_color([0.0, 0.4, 0.8])  # blue
        vis.add_geometry(pcd)
        vis.get_render_option().point_size = point_size

    # --- Radar points (orange) ---
    if radar_xyz_lidar is not None and radar_xyz_lidar.shape[0] > 0:
        rpts = radar_xyz_lidar[:, :3].copy()
        rpcd = geometry.PointCloud()
        rpcd.points = o3d.utility.Vector3dVector(rpts)
        rpcd.paint_uniform_color([1.0, 0.5, 0.0])  # orange
        vis.add_geometry(rpcd)

    # --- Predicted boxes (red wireframe) ---
    if pred_boxes_lidar.shape[0] > 0:
        lidar_boxes = LiDARInstance3DBoxes(
            torch.as_tensor(pred_boxes_lidar, dtype=torch.float32),
            origin=(0.5, 0.5, 0))
        corners = lidar_boxes.corners.numpy()

        for box_corners in corners:
            # Bottom face (red, solid)
            points = o3d.utility.Vector3dVector(box_corners)
            lines = o3d.utility.Vector2iVector(
                np.vstack([_BOX_EDGES_BOTTOM, _BOX_EDGES_TOP, _BOX_EDGES_VERT]))
            ls = geometry.LineSet(points=points, lines=lines)
            ls.paint_uniform_color([1.0, 0.0, 0.0])  # red
            vis.add_geometry(ls)

    # --- Camera: BEV (top-down) ---
    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    extent = max(x_max - x_min, y_max - y_min) * 0.55

    vc.set_front([0.0, 0.0, -1.0])
    vc.set_up([0.0, -1.0, 0.0])
    vc.set_lookat([cx, cy, 0.0])
    vc.set_zoom(1.0 / extent)

    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])

    vis.poll_events()
    vis.update_renderer()

    mmcv.mkdir_or_exist(osp.dirname(out_path) or '.')
    vis.capture_screen_image(out_path)
    vis.destroy_window()


def _render_bev_mpl(lidar_xyz: Optional[np.ndarray],
                    radar_xyz_lidar: Optional[np.ndarray],
                    pred_boxes_lidar: np.ndarray,
                    pc_range: List[float],
                    out_path: str):
    """Fallback matplotlib BEV rendering (no open3d available)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 12))
    x_min, y_min, _, x_max, y_max, _ = pc_range
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([y_min, y_max])
    ax.set_aspect('equal', adjustable='box')
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis('off')

    # LiDAR points (blue, more visible)
    if lidar_xyz is not None and lidar_xyz.shape[0] > 0:
        pts = lidar_xyz
        if pts.shape[0] > 50000:
            idx = np.random.choice(pts.shape[0], 50000, replace=False)
            pts = pts[idx]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.0, c='#1f77b4', alpha=1.0,
                   rasterized=True, edgecolors='none')

    # Radar points (orange, more visible)
    if radar_xyz_lidar is not None and radar_xyz_lidar.shape[0] > 0:
        ax.scatter(radar_xyz_lidar[:, 0], radar_xyz_lidar[:, 1], s=4.0,
                   c='#ff7f0e', alpha=1.0, edgecolors='none')

    # Predicted boxes (red wireframe — bottom face in BEV)
    # Corner layout (LiDARInstance3DBoxes): bottom=[0,2,6,4], top=[1,3,7,5]
    if pred_boxes_lidar.shape[0] > 0:
        lidar_boxes = LiDARInstance3DBoxes(
            torch.as_tensor(pred_boxes_lidar, dtype=torch.float32),
            origin=(0.5, 0.5, 0))
        corners = lidar_boxes.corners.numpy()
        for c in corners:
            # bottom face rectangle (solid red) — linewidth 1.0 ≈ 2px at 150dpi
            bx = c[[0, 2, 6, 4, 0], 0]
            by = c[[0, 2, 6, 4, 0], 1]
            ax.plot(bx, by, color='red', linewidth=1.0, alpha=1.0)
            # top face rectangle (faint for depth cue)
            bx_top = c[[1, 3, 7, 5, 1], 0]
            by_top = c[[1, 3, 7, 5, 1], 1]
            ax.plot(bx_top, by_top, color='red', linewidth=0.6, alpha=0.4)
            # vertical edges
            for b, t in [(0,1), (2,3), (6,7), (4,5)]:
                ax.plot([c[b,0], c[t,0]], [c[b,1], c[t,1]],
                        color='red', linewidth=0.4, alpha=0.3)
    mmcv.mkdir_or_exist(osp.dirname(out_path) or '.')
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Main export function
# ---------------------------------------------------------------------------
def export_bev_for_model(cfg_path: str,
                         ckpt_path: str,
                         out_dir: str,
                         indices: List[int],
                         device: str = 'cuda:0',
                         score_thr: Optional[float] = None,
                         pc_range_override: Optional[List[float]] = None):
    """Export BEV visualizations for a single model checkpoint."""
    cfg, model = _load_model(cfg_path, ckpt_path, device)
    dataset, data_loader = _build_loader(cfg)

    # Determine point cloud range from config
    pc_range = pc_range_override
    if pc_range is None:
        pc_range = getattr(cfg, 'point_cloud_range', None)
    if pc_range is None:
        try:
            pc_range = cfg.model.get('test_cfg', {}).get('pts', {}).get(
                'post_center_range', [0, -25.6, -3, 51.2, 25.6, 2])
        except Exception:
            pc_range = [0, -25.6, -3, 51.2, 25.6, 2]

    # Auto-detect score threshold from config if not overridden
    _cfg_score_thr = None
    try:
        _cfg_score_thr = cfg.model.get('test_cfg', {}).get('pts', {}).get('score_threshold', None)
    except Exception:
        pass
    if score_thr is None and _cfg_score_thr is not None:
        score_thr = _cfg_score_thr

    sel = set(indices)
    mmcv.mkdir_or_exist(out_dir)
    count = 0

    for batch_idx, data in enumerate(data_loader):
        if batch_idx not in sel:
            continue

        dev = next(model.parameters()).device
        if next(model.parameters()).is_cuda:
            data_scattered = scatter(data, [dev.index])[0]
        else:
            data_scattered = data
            if 'img_metas' in data_scattered:
                data_scattered['img_metas'] = data_scattered['img_metas'][0].data
            if 'img' in data_scattered:
                data_scattered['img'] = data_scattered['img'][0].data
            if 'points' in data_scattered:
                data_scattered['points'] = data_scattered['points'][0].data
            if 'radar_points' in data_scattered:
                data_scattered['radar_points'] = data_scattered['radar_points'][0].data

        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data_scattered)

        # Extract predicted boxes
        pred_boxes, pred_scores = _extract_pred_boxes(result)
        if score_thr > 0:
            mask = pred_scores > score_thr
            pred_boxes = pred_boxes[mask]

        # ---- Helper: unwrap point data (handles nested lists, DC, etc.) ----
        def _unwrap_pts(pts_data):
            if pts_data is None:
                return None
            if isinstance(pts_data, DC):
                pts_data = pts_data.data
            while isinstance(pts_data, list):
                if len(pts_data) == 0:
                    return None
                pts_data = pts_data[0]
            if hasattr(pts_data, 'tensor'):
                pts_data = pts_data.tensor
            if torch.is_tensor(pts_data):
                return pts_data.detach().cpu().numpy()
            return None

        # ---- img_metas (unwrap until we get a dict) ----
        meta = data_scattered.get('img_metas', None)
        if isinstance(meta, DC):
            meta = meta.data
        while isinstance(meta, list):
            if len(meta) == 0:
                meta = None
                break
            meta = meta[0]

        # ---- LiDAR points (only if present in data) ----
        lidar_xyz = None
        pts_np = _unwrap_pts(data_scattered.get('points', None))
        if pts_np is not None and pts_np.shape[1] >= 3:
            lidar_xyz = pts_np[:, :3].astype(np.float64)

        # ---- Radar points (only if present in data) ----
        radar_xyz_lidar = None
        rpts_np = _unwrap_pts(data_scattered.get('radar_points', None))
        if rpts_np is not None:
            converted = False
            try:
                if isinstance(meta, dict):
                    calib = meta.get('calib', None)
                    if calib is not None:
                        P0 = np.asarray(calib['P0'], dtype=np.float32)
                        R0 = np.asarray(calib['R0_rect'], dtype=np.float32)
                        Trv2c = np.asarray(calib['Tr_velo_to_cam'], dtype=np.float32)
                        Trr2c = np.asarray(calib.get('Tr_radar_to_cam',
                                           calib.get('Tr_radar_cam', None)), dtype=np.float32)
                        if Trr2c is not None:
                            lidar2img_P0 = P0 @ R0 @ Trv2c
                            radar2img_P0 = P0 @ R0 @ Trr2c
                            radar_in_lidar = _radar_to_lidar_points(
                                rpts_np[:, :3], lidar2img_P0, radar2img_P0)
                            radar_xyz_lidar = radar_in_lidar.astype(np.float64)
                            converted = True
            except Exception:
                pass
            if not converted:
                radar_xyz_lidar = rpts_np[:, :3].astype(np.float64)

        # ---- Sample index ----
        sample_idx = meta.get('sample_idx', batch_idx) if isinstance(meta, dict) else batch_idx

        # ---- Render and save ----
        out_path = osp.join(out_dir, f'bev_{sample_idx:06d}.png')
        _render_bev_o3d(lidar_xyz, radar_xyz_lidar, pred_boxes, pc_range, out_path)

        count += 1
        if count % 10 == 0:
            print(f'  [bev] processed {count}/{len(indices)} frames')

    print(f'[bev] exported {count} frames to {out_dir}')
    return count


def parse_args():
    ap = argparse.ArgumentParser(description='Export BEV lidar+radar + pred boxes (Open3D)')
    ap.add_argument('--config', required=True, help='Config file path')
    ap.add_argument('--checkpoint', required=True, help='Checkpoint path')
    ap.add_argument('--out-dir', required=True, help='Output directory')
    ap.add_argument('--indices', type=int, nargs='+', required=True,
                    help='Dataset indices to process')
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--score-thr', type=float, default=None,
                    help='Score threshold (default: auto-detect from model config)')
    return ap.parse_args()


def main():
    args = parse_args()
    export_bev_for_model(
        cfg_path=args.config,
        ckpt_path=args.checkpoint,
        out_dir=args.out_dir,
        indices=args.indices,
        device=args.device,
        score_thr=args.score_thr)


if __name__ == '__main__':
    main()
