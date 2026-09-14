#python tools/A_export_td.py --config plugin/futr3d/configs/prompt_cam_lidar_radar/albert_lidar_radar_0075v_900q_cam-modified-for-vod.py --checkpoint work_dirs/prompt_lidar_radar_cam_with_four_ckpt/epoch_10.pth --out-dir work_dirs/viz_gate0 --max-samples 50
#!/usr/bin/env python3
"""
Export 3D bbox visualizations for one or more models:
 - 3D point cloud view with 3D boxes (OBJ + optional online snapshot)
 - 2D image overlays by projecting 3D boxes onto images

Usage examples:
  # Single model
python tools/A_export_td.py \
  --config plugin/futr3d/configs/prompt_cam_lidar_radar/clip_lidar_radar_0075v_900q_cam-modified-for-vod.py \
  --checkpoint work_dirs/clip-gate3-prompt-lidar-radar-cam/epoch_50.pth \
  --out-dir work_dirs/3dimg-pcd-clip-gate3-50epoch \
  --max-samples 50 --score-thr 0.1
"""

import argparse
import os
import os.path as osp
import warnings
from typing import Optional

import torch
import numpy as np
import mmcv
from mmcv import Config
from mmcv.parallel import scatter, DataContainer as DC

from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model
from mmdet3d.apis import show_result_meshlab
from mmdet3d.core import Box3DMode
from mmdet3d.core.bbox import (LiDARInstance3DBoxes, DepthInstance3DBoxes,
                               CameraInstance3DBoxes)

# Detect trimesh availability for box mesh export (show_result_meshlab internal)
try:
    import trimesh  # noqa: F401
    _HAS_TRIMESH = True
except Exception:
    _HAS_TRIMESH = False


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
            # Use plugin path directly from config (e.g. 'plugin/futr3d' -> 'plugin.futr3d')
            plugin_module = cfg.plugin.replace('/', '.')
            importlib.import_module(plugin_module)


def _load_model(cfg_path: str, ckpt_path: str, device: str = 'cuda:0'):
    cfg = Config.fromfile(cfg_path)
    _import_plugins_from_cfg(cfg, cfg_path)

    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    # load checkpoint
    map_loc = device if device.startswith('cuda') else 'cpu'
    checkpoint = mmcv.runner.load_checkpoint(model, ckpt_path, map_location=map_loc, strict=False)
    # attach cfg for apis
    model.cfg = cfg
    model.to(device)
    model.eval()
    return cfg, model


def _build_loader(cfg: Config, distributed: bool = False):
    # Ensure test mode
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    # 1 sample per gpu
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.get('workers_per_gpu', 2),
        dist=distributed,
        shuffle=False)
    return dataset, loader


def _get_img_meta(data):
    metas = data.get('img_metas', None)
    if metas is None:
        return None
    meta_entry = metas[0]
    if isinstance(meta_entry, DC):
        return meta_entry._data[0][0]
    # Unwrap nested lists until we get a dict
    while isinstance(meta_entry, list):
        if len(meta_entry) == 0:
            return None
        meta_entry = meta_entry[0]
    return meta_entry


def _extract_pred_results(result):
    """Extract boxes, scores and labels from model output.

    Returns:
        boxes (np.ndarray): 3D boxes of shape (N, box_dim).
        scores (np.ndarray): Scores of shape (N,).
        labels (np.ndarray): Class labels of shape (N,).
    """
    sample = result[0]
    if 'pts_bbox' in sample:
        pred = sample['pts_bbox']
    elif 'img_bbox' in sample:
        pred = sample['img_bbox']
    else:
        pred = sample
    boxes = pred['boxes_3d'].tensor.detach().cpu().numpy()
    scores = pred['scores_3d'].detach().cpu().numpy()
    labels = pred.get('labels_3d', None)
    if labels is not None:
        labels = labels.detach().cpu().numpy()
    return boxes, scores, labels





_BBOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7)
]

# Triangular faces for a cube defined over 8 corners [0..7]
# Faces (two triangles per quad) using 1-based OBJ indices
_BBOX_TRI_FACES = [
    # bottom (0,1,2,3)
    (0, 1, 2), (0, 2, 3),
    # top (4,5,6,7)
    (4, 5, 6), (4, 6, 7),
    # sides
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
]


def _write_bbox_lines(boxes: np.ndarray, box_mode, out_file: str):
    if boxes.size == 0:
        return False
    if box_mode == Box3DMode.LIDAR:
        box_inst = LiDARInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 0.5, 0))
    elif box_mode == Box3DMode.DEPTH:
        box_inst = DepthInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 0.5, 0))
    elif box_mode == Box3DMode.CAM:
        box_inst = CameraInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 1.0, 0.5))
    else:
        return False
    corners = box_inst.corners.detach().cpu().numpy()
    mmcv.mkdir_or_exist(osp.dirname(out_file))
    with open(out_file, 'w') as f:
        vid = 1
        for box_corners in corners:
            for corner in box_corners:
                f.write(f'v {corner[0]} {corner[1]} {corner[2]}\n')
            for s, e in _BBOX_EDGES:
                f.write(f'l {vid + s} {vid + e}\n')
            vid += 8
    return True


def _write_bbox_mesh(boxes: np.ndarray, box_mode, out_file: str):
    if boxes.size == 0:
        return False
    if box_mode == Box3DMode.LIDAR:
        box_inst = LiDARInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 0.5, 0))
    elif box_mode == Box3DMode.DEPTH:
        box_inst = DepthInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 0.5, 0))
    elif box_mode == Box3DMode.CAM:
        box_inst = CameraInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 1.0, 0.5))
    else:
        return False
    corners = box_inst.corners.detach().cpu().numpy()  # (N, 8, 3)
    mmcv.mkdir_or_exist(osp.dirname(out_file))
    with open(out_file, 'w') as f:
        vid = 1
        for box_corners in corners:
            for corner in box_corners:
                f.write(f'v {corner[0]} {corner[1]} {corner[2]}\n')
            # write faces using current block of 8 vertices (1-based in OBJ)
            for a, b, c in _BBOX_TRI_FACES:
                f.write(f'f {vid + a} {vid + b} {vid + c}\n')
            vid += 8
    return True


def _ensure_pred_obj(data, result, out_dir, score_thr):
    meta = _get_img_meta(data)
    if meta is None or 'pts_filename' not in meta:
        return
    file_name = osp.split(meta['pts_filename'])[-1].split('.')[0]
    pred_path = osp.join(out_dir, file_name, f'{file_name}_pred.obj')
    if osp.exists(pred_path):
        return
    boxes, scores, _labels = _extract_pred_results(result)
    if score_thr > 0:
        mask = scores > score_thr
        boxes = boxes[mask]
    if boxes.size == 0:
        return
    # Match the coordinate system used by show_result_meshlab for points.obj:
    # it converts everything to DEPTH before writing. So convert boxes to DEPTH
    # to keep pred.obj aligned with points.obj.
    cur_mode = meta.get('box_mode_3d', Box3DMode.LIDAR)
    if cur_mode != Box3DMode.DEPTH:
        try:
            boxes = Box3DMode.convert(boxes, cur_mode, Box3DMode.DEPTH)
            target_mode = Box3DMode.DEPTH
        except Exception:
            target_mode = cur_mode
    else:
        target_mode = Box3DMode.DEPTH
    # Export wireframe edges (3D box) instead of solid hexahedron faces
    success = _write_bbox_lines(boxes, target_mode, pred_path)
    if success:
        warnings.warn(
            f'Pred bbox mesh missing for sample {file_name}; wrote wireframe fallback.',
            UserWarning)


def _export_projection_mmdet(data, result, dataset, out_dir, score_thr=0.0):
    """Export 3D wireframe boxes projected onto 2D image — all red, thin lines.

    Uses mmdet3d's official draw_lidar/camera/depth_bbox3d_on_img for correct
    3D→2D projection.
    """
    from mmdet3d.core.visualizer.image_vis import (draw_lidar_bbox3d_on_img,
                                                    draw_camera_bbox3d_on_img,
                                                    draw_depth_bbox3d_on_img)

    meta = _get_img_meta(data)
    if meta is None:
        warnings.warn('Image metadata missing; skip projection.')
        return

    # If 'filename' is missing (e.g. LiDAR-only model), infer from pts_filename
    if 'filename' not in meta:
        pts_fn = meta.get('pts_filename', '')
        if pts_fn:
            # KITTI/VOD convention: velodyne/XXXXXX.bin -> image_2/XXXXXX.png
            img_candidate = pts_fn.replace('velodyne', 'image_2').replace('.bin', '.png')
            if osp.exists(img_candidate):
                meta = dict(meta)  # shallow copy
                meta['filename'] = img_candidate
            else:
                # Try .jpg
                img_candidate = pts_fn.replace('velodyne', 'image_2').replace('.bin', '.jpg')
                if osp.exists(img_candidate):
                    meta = dict(meta)
                    meta['filename'] = img_candidate
        if 'filename' not in meta:
            warnings.warn(f'Cannot infer image path from pts_filename={pts_fn}; skip projection.')
            return

    img_filename = meta['filename']
    file_name = osp.split(img_filename)[-1].split('.')[0]
    img = mmcv.imread(img_filename)  # BGR

    boxes, scores, _ = _extract_pred_results(result)

    if score_thr > 0:
        mask = scores > score_thr
        boxes = boxes[mask]

    if boxes.size == 0:
        return

    box_mode = meta.get('box_mode_3d', Box3DMode.LIDAR)

    # All boxes: red (BGR), thin lines
    RED = (0, 0, 255)
    THICKNESS = 1

    if box_mode == Box3DMode.LIDAR:
        if 'lidar2img' not in meta:
            warnings.warn('lidar2img not provided; skip projection.')
            return
        show_bboxes = LiDARInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 0.5, 0))
        img = draw_lidar_bbox3d_on_img(
            show_bboxes, img, meta['lidar2img'], meta,
            color=RED, thickness=THICKNESS)
    elif box_mode == Box3DMode.CAM:
        if 'cam2img' not in meta:
            warnings.warn('cam2img not provided; skip projection.')
            return
        show_bboxes = CameraInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32),
            box_dim=boxes.shape[-1], origin=(0.5, 1.0, 0.5))
        img = draw_camera_bbox3d_on_img(
            show_bboxes, img, meta['cam2img'], meta,
            color=RED, thickness=THICKNESS)
    elif box_mode == Box3DMode.DEPTH:
        show_bboxes = DepthInstance3DBoxes(
            torch.as_tensor(boxes, dtype=torch.float32), origin=(0.5, 0.5, 0))
        img = draw_depth_bbox3d_on_img(
            show_bboxes, img, None, meta,
            color=RED, thickness=THICKNESS)
    else:
        warnings.warn(f'Unsupported box_mode_3d {box_mode}; skip projection.')
        return

    mmcv.mkdir_or_exist(out_dir)
    out_file = osp.join(out_dir, f'{file_name}.png')
    mmcv.imwrite(img, out_file)



def export_for_model(cfg_path: str,
                     ckpt_path: str,
                     out_root: str,
                     max_samples: int = 50,
                     indices=None,
                     device: str = 'cuda:0',
                     score_thr: Optional[float] = None,
                     do_pcd: bool = True,
                     do_proj: bool = True):
    cfg, model = _load_model(cfg_path, ckpt_path, device)
    dataset, data_loader = _build_loader(cfg)

    # Auto-detect score threshold from config if not overridden
    if score_thr is None:
        try:
            score_thr = cfg.model.get('test_cfg', {}).get('pts', {}).get('score_threshold', 0.0)
        except Exception:
            score_thr = 0.0

    model_name = osp.splitext(osp.basename(ckpt_path))[0]
    model_out = osp.join(out_root, model_name)
    pcd_out = osp.join(model_out, 'pcd')
    proj_out = osp.join(model_out, 'proj')
    # If trimesh is unavailable in current environment, skip 3D OBJ export automatically
    if do_pcd and not _HAS_TRIMESH:
        warnings.warn('trimesh not available or missing io/creation; skip 3D OBJ export (pcd).')
        do_pcd = False

    if do_pcd:
        mmcv.mkdir_or_exist(pcd_out)
    else:
        print(f'[viz] skipping 3D OBJ export (pcd) for {model_name}')
    if do_proj:
        mmcv.mkdir_or_exist(proj_out)
    else:
        print(f'[viz] skipping image projection export (proj) for {model_name}')

    sel = None
    if indices is not None and len(indices) > 0:
        sel = set(indices)

    count = 0
    # Iterate batches (bs=1), reuse model forward and show_result_meshlab
    for batch_idx, data in enumerate(mmcv.track_iter_progress(data_loader)):
        if sel is not None and batch_idx not in sel:
            continue
        # Scatter DataContainers to device (mimic inference apis)
        dev = next(model.parameters()).device
        if next(model.parameters()).is_cuda:
            data_scattered = scatter(data, [dev.index])[0]
        else:
            # unwrap cpu-only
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

        data_for_viz = data_scattered
        # 3D point cloud + 3D boxes (det)
        if do_pcd:
            pcd_success = True
            try:
                show_result_meshlab(
                    data_for_viz,
                    result,
                    out_dir=pcd_out,
                    score_thr=score_thr,
                    task='det',
                    show=False)
            except Exception as e:
                pcd_success = False
                warnings.warn(f'3D OBJ export failed (pcd). Skipped. Reason: {e}')
            finally:
                _ensure_pred_obj(data_for_viz, result, pcd_out, score_thr)
        # Projected onto image with mmdet's imshow_det_bboxes (color-coded by class)
        if do_proj:
            try:
                _export_projection_mmdet(data_for_viz, result, dataset, proj_out, score_thr=score_thr)
            except Exception as e:
                warnings.warn(f'2D projection export failed. Skipped. Reason: {e}')

        count += 1
        if max_samples > 0 and count >= max_samples:
            break

    return model_out, count


def parse_args():
    ap = argparse.ArgumentParser(description='Export 3D bbox visualizations (3D + projected) for one/multiple models')
    ap.add_argument('--config', action='append', required=True, help='Path to config. Repeatable.')
    ap.add_argument('--checkpoint', action='append', required=True, help='Path to checkpoint. Repeatable, same count as --config.')
    ap.add_argument('--out-dir', required=True, help='Output root directory')
    ap.add_argument('--max-samples', type=int, default=50, help='Max samples per model (0=all)')
    ap.add_argument('--indices', type=int, nargs='+', default=None, help='Specific dataset indices to export (batch indices)')
    ap.add_argument('--score-thr', type=float, default=None,
                    help='Score threshold (default: auto-detect from model config)')
    ap.add_argument('--device', type=str, default='cuda:0', help='Device, e.g., cuda:0 or cpu')
    ap.add_argument('--no-pcd', action='store_true', help='Disable 3D point cloud view export')
    ap.add_argument('--no-proj', action='store_true', help='Disable projected-on-image export')
    return ap.parse_args()


def main():
    args = parse_args()
    if len(args.config) != len(args.checkpoint):
        raise ValueError(f'--config count ({len(args.config)}) != --checkpoint count ({len(args.checkpoint)})')
    mmcv.mkdir_or_exist(args.out_dir)

    for cfg_path, ckpt_path in zip(args.config, args.checkpoint):
        print(f'[viz] exporting for model: cfg={cfg_path}, ckpt={ckpt_path}')
        out_dir, n = export_for_model(
            cfg_path,
            ckpt_path,
            out_root=args.out_dir,
            max_samples=args.max_samples,
            indices=args.indices,
            device=args.device,
            score_thr=args.score_thr,
            do_pcd=not args.no_pcd,
            do_proj=not args.no_proj)
        print(f'[viz] saved {n} samples under: {out_dir}')


if __name__ == '__main__':
    main()
