#!/usr/bin/env python3
"""FUTR3D 多模态 feature map 热力图可视化脚本.
使用示例：
python tools/A_visualize_sensor_combos.py plugin/futr3d/configs/prompt_cam_lidar_radar/albert_lidar_radar_0075v_900q_cam-modified-for-vod.py work_dirs/albert-gate3-sparse_cross_8-prompt_lidar_radar_cam/epoch_15.pth --split test --feature-level 0 --out-dir work_dirs/feature_heatmaps_albert_gate3_15epoch
"""
import argparse
import pathlib
import pickle
import copy
import itertools
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.parallel import collate, scatter, DataContainer
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg

# 默认的 KITTI 风格标定文件目录（仅在 img_metas 缺失对应矩阵时作为后备使用）
CALIB_LIDAR_DIR = 'data/vod/lidar/training/calib'
CALIB_RADAR_DIR = 'data/vod/radar/training/calib'
# 默认 info pkl（包含每帧的 image/calib/annos），用于优先级更高的回退
ANN_INFO_PKL = 'data/vod/lidar/kitti-prompt_infos_train.pkl'


def parse_args():
    parser = argparse.ArgumentParser(description='FUTR3D 多模态 feature heatmap 可视化')
    parser.add_argument('config', help='配置文件路径')
    parser.add_argument('checkpoint', help='checkpoint 路径')
    parser.add_argument('--sample-idx', type=int, default=0, help='数据集中要可视化的 index')
    parser.add_argument('--split',
                        default='test',
                        choices=['train', 'val', 'test'],
                        help='cfg.data 中使用哪个 split（默认 test）')
    parser.add_argument('--device', default='cuda:0', help='推理设备，如 cuda:0 或 cpu')
    parser.add_argument('--out-dir', default='feature_combo_vis', help='输出目录')
    parser.add_argument('--feature-level',
                        type=int,
                        default=0,
                        help='FPN 级别（0 表示最高分辨率）')
    parser.add_argument('--fusion-op',
                        default='mean',
                        choices=['mean', 'max', 'sum'],
                        help='多模态 heatmap 融合方式')
    # 批量范围（默认 0-50 帧）
    parser.add_argument('--batch-start', type=int, default=0, help='批量起始样本索引（含），默认 0')
    parser.add_argument('--batch-end', type=int, default=50, help='批量结束样本索引（含），默认 50')
    return parser.parse_args()


def import_plugins(cfg: Config, config_path: str):
    """根据 config 中的 plugin / plugin_dir 字段导入自定义模块."""
    plugin_spec = getattr(cfg, 'plugin', None)
    if not plugin_spec:
        return
    import importlib

    if isinstance(plugin_spec, str):
        module_path = plugin_spec.replace('/', '.')
        importlib.import_module(module_path)
        return

    plugin_dir = getattr(cfg, 'plugin_dir', None)
    if plugin_dir:
        module_path = plugin_dir.replace('/', '.')
        importlib.import_module(module_path)
        return

    # 回退：使用 config 所在目录作为模块路径
    module_dir = os.path.dirname(os.path.abspath(config_path))
    if module_dir:
        module_path = module_dir.replace('/', '.')
        importlib.import_module(module_path)


def build_model_from_cfg(cfg: Config, checkpoint: str, device: torch.device):
    cfg = compat_cfg(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if checkpoint:
        load_checkpoint(model, checkpoint, map_location='cpu')
    model.cfg = cfg
    model.to(device)
    model.eval()
    return model


def scatter_to_device(batch: Dict, device: torch.device) -> Dict:
    if device.type == 'cuda':
        dev_index = device.index if device.index is not None else 0
        return scatter(batch, [dev_index])[0]

    # CPU 情形手动解包 DataContainer
    prepared = {}
    for key, value in batch.items():
        if isinstance(value, DataContainer):
            prepared[key] = value.data[0]
        elif isinstance(value, list) and len(value) == 1:
            prepared[key] = value[0]
        else:
            prepared[key] = value
    return prepared


def sanitize_batch_for_inference(batch: Dict) -> Dict:
    """去除 forward_test 不需要的 GT 字段，避免 simple_test 报意外参数。"""
    drop_keys = {
        'gt_bboxes', 'gt_labels', 'gt_bboxes_ignore', 'gt_masks', 'gt_semantic_seg',
        'gt_bboxes_3d', 'gt_labels_3d', 'gt_inds', 'gt_labels_2d', 'gt_pts_masks',
        'gt_bboxes_cam', 'gt_bboxes_depth', 'bbox_targets', 'pts_instance_mask',
        'pts_semantic_mask', 'centers2d', 'depths', 'gt_names', 'gt_names_3d',
    }
    cleaned = dict(batch)
    for key in list(cleaned.keys()):
        if key in drop_keys or key.startswith('gt_'):
            cleaned.pop(key)
    return cleaned


def unwrap_batch_data(batch: Dict) -> Dict:
    """递归展开 DataContainer，确保传入 extract_feat 的是真实张量/列表."""

    def unwrap(value):
        if isinstance(value, DataContainer):
            return value.data
        if isinstance(value, list):
            return [unwrap(v) for v in value]
        if isinstance(value, tuple):
            return [unwrap(v) for v in value]
        return value

    return {k: unwrap(v) for k, v in batch.items()}


def get_tensor_from_output(output, level_idx: int) -> torch.Tensor:
    tensor = output
    if isinstance(tensor, (list, tuple)):
        if len(tensor) == 0:
            raise ValueError('空的特征列表，无法提取 heatmap')
        idx = min(level_idx, len(tensor) - 1)
        tensor = tensor[idx]
    if isinstance(tensor, (list, tuple)):
        raise ValueError('嵌套 List/Tuple 尚未支持，请检查模块输出形态')
    if not torch.is_tensor(tensor):
        raise TypeError(f'期望拿到 torch.Tensor，实际为 {type(tensor)}')
    return tensor


def tensor_to_heatmap(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dim() == 5:
        # [B, num_cam, C, H, W] -> 聚合相机维度
        tensor = tensor.mean(dim=1)
    if tensor.dim() == 4:
        tensor = tensor[0]
    elif tensor.dim() == 3:
        tensor = tensor
    else:
        raise ValueError(f'不支持的特征尺寸: {tuple(tensor.shape)}')

    heat = tensor.detach().float().abs().mean(dim=0).cpu().numpy()
    heat -= heat.min()
    denom = heat.max() - heat.min()
    if denom > 0:
        heat /= denom
    return heat


def resize_heatmap(heat: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    if heat.shape == tuple(target_shape):
        return heat
    tensor = torch.from_numpy(heat).unsqueeze(0).unsqueeze(0)
    tensor = F.interpolate(tensor, size=target_shape, mode='bilinear', align_corners=False)
    return tensor.squeeze(0).squeeze(0).cpu().numpy()


def fuse_heatmaps(maps: List[np.ndarray], target_shape: Sequence[int], method: str) -> np.ndarray:
    aligned = [resize_heatmap(m, target_shape) for m in maps]
    stack = np.stack(aligned, axis=0)
    if method == 'max':
        fused = stack.max(axis=0)
    elif method == 'sum':
        fused = stack.sum(axis=0)
    else:
        fused = stack.mean(axis=0)
    fused -= fused.min()
    denom = fused.max() - fused.min()
    if denom > 0:
        fused /= denom
    return fused


def _as_numpy_matrix(x):
    import numpy as _np
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [_as_numpy_matrix(v) for v in x]
    try:
        return _np.asarray(x)
    except Exception:
        return None


def _get_scale_factors(meta: Dict):
    sf = meta.get('scale_factor', None)
    if sf is None:
        return 1.0, 1.0
    # mmcv sometimes stores as float or (w, h, w, h)
    if isinstance(sf, (tuple, list)):
        if len(sf) == 4:
            return float(sf[0]), float(sf[1])
        if len(sf) == 2:
            return float(sf[0]), float(sf[1])
    try:
        f = float(sf)
        return f, f
    except Exception:
        return 1.0, 1.0


def _extend_to_4x4(M: np.ndarray) -> np.ndarray:
    if M.shape == (4, 4):
        return M
    if M.shape == (3, 4):
        out = np.eye(4, dtype=M.dtype)
        out[:3, :] = M
        return out
    if M.shape == (3, 3):
        out = np.eye(4, dtype=M.dtype)
        out[:3, :3] = M
        return out
    raise ValueError(f'Unsupported matrix shape: {M.shape}')


def _parse_kitti_calib_file(txt_path: str) -> Dict[str, np.ndarray]:
    """解析 KITTI/VOD 风格 calib 文本，返回需要的矩阵。"""
    p = pathlib.Path(txt_path)
    if not p.exists():
        return {}
    lines = p.read_text(encoding='utf-8', errors='ignore').strip().splitlines()
    mats: Dict[str, np.ndarray] = {}
    for line in lines:
        if ':' not in line:
            continue
        key, vals = line.split(':', 1)
        key = key.strip()
        arr = vals.strip().split()
        try:
            arr = np.array([float(x) for x in arr], dtype=np.float32)
        except ValueError:
            continue
        if key.startswith('P') and arr.size == 12:
            mats[key] = arr.reshape(3, 4)
        elif key in ('R0_rect', 'R_rect') and arr.size == 9:
            mats['R0_rect'] = arr.reshape(3, 3)
        elif key in ('Tr_velo_to_cam', 'Tr_velo_to_cam0', 'Tr_velo_cam') and arr.size == 12:
            mats['Tr_velo_to_cam'] = arr.reshape(3, 4)
        elif key in ('Tr_radar_to_cam', 'Tr_radar_cam') and arr.size == 12:
            mats['Tr_radar_to_cam'] = arr.reshape(3, 4)
    # 扩展到 4x4
    if 'R0_rect' in mats:
        mats['R0_rect'] = _extend_to_4x4(mats['R0_rect'])
    if 'Tr_velo_to_cam' in mats:
        mats['Tr_velo_to_cam'] = _extend_to_4x4(mats['Tr_velo_to_cam'])
    if 'Tr_radar_to_cam' in mats:
        mats['Tr_radar_to_cam'] = _extend_to_4x4(mats['Tr_radar_to_cam'])
    if 'P0' in mats:
        mats['P0'] = _extend_to_4x4(mats['P0'])
    if 'P2' in mats:
        mats['P2'] = _extend_to_4x4(mats['P2'])
    return mats


def _build_proj_from_kitti(sample_idx: int) -> Dict[str, np.ndarray]:
    """从默认 calib 目录构建投影矩阵（仅作为缺省回退）。"""
    out: Dict[str, np.ndarray] = {}
    # LiDAR calib
    lidar_file = pathlib.Path(CALIB_LIDAR_DIR) / f'{sample_idx:06d}.txt'
    mats_l = _parse_kitti_calib_file(str(lidar_file))
    if mats_l:
        if all(k in mats_l for k in ('P2', 'R0_rect', 'Tr_velo_to_cam')):
            out['lidar2img'] = (mats_l['P2'] @ mats_l['R0_rect'] @ mats_l['Tr_velo_to_cam']).astype(np.float32)
        if all(k in mats_l for k in ('P0', 'R0_rect', 'Tr_velo_to_cam')):
            out['lidar2img_P0'] = (mats_l['P0'] @ mats_l['R0_rect'] @ mats_l['Tr_velo_to_cam']).astype(np.float32)
    # Radar calib（可选）
    radar_file = pathlib.Path(CALIB_RADAR_DIR) / f'{sample_idx:06d}.txt'
    mats_r = _parse_kitti_calib_file(str(radar_file)) if radar_file.exists() else {}
    if mats_r and 'Tr_radar_to_cam' in mats_r:
        # 优先复用 LiDAR 文件的 P0/R0_rect
        P0 = mats_l.get('P0') if mats_l else None
        R0 = mats_l.get('R0_rect') if mats_l else None
        if P0 is None and 'P0' in mats_r:
            P0 = mats_r['P0']
        if R0 is None and 'R0_rect' in mats_r:
            R0 = mats_r['R0_rect']
        if P0 is not None and R0 is not None:
            out['radar2img_P0'] = (P0 @ R0 @ mats_r['Tr_radar_to_cam']).astype(np.float32)
    return out


def _build_proj_from_info_pkl(sample_idx: int) -> Dict[str, np.ndarray]:
    """从默认 info pkl（data/vod/lidar/kitti-prompt_infos_train.pkl）中构建投影矩阵。

    预期结构为 list[dict]，单个 dict 包含：
    - image.image_idx
    - calib.{P0,P2,R0_rect,Tr_velo_to_cam[,Tr_radar_to_cam]}
    """
    out: Dict[str, np.ndarray] = {}
    p = pathlib.Path(ANN_INFO_PKL)
    if not p.exists():
        return out
    try:
        with p.open('rb') as f:
            infos = pickle.load(f)
    except Exception:
        return out
    # 找到对应 sample_idx 的条目
    hit = None
    for info in infos:
        try:
            if int(info['image']['image_idx']) == int(sample_idx):
                hit = info
                break
        except Exception:
            continue
    if hit is None:
        return out
    calib = hit.get('calib', {})
    # 取出矩阵并扩展到 4x4
    def get4(name):
        M = calib.get(name, None)
        if M is None:
            return None
        M = np.asarray(M, dtype=np.float32)
        return _extend_to_4x4(M)

    P0 = get4('P0')
    P2 = get4('P2')
    R0 = get4('R0_rect')
    Trv2c = get4('Tr_velo_to_cam')
    Trr2c = get4('Tr_radar_to_cam')

    if P2 is not None and R0 is not None and Trv2c is not None:
        out['lidar2img'] = (P2 @ R0 @ Trv2c).astype(np.float32)
    if P0 is not None and R0 is not None and Trv2c is not None:
        out['lidar2img_P0'] = (P0 @ R0 @ Trv2c).astype(np.float32)
    if P0 is not None and R0 is not None and Trr2c is not None:
        out['radar2img_P0'] = (P0 @ R0 @ Trr2c).astype(np.float32)
    return out

def _project_points_to_pixels(pts_xyz: np.ndarray, proj: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D lidar/radar points to pixel coordinates using a 3x4 or 4x4 matrix.

    Returns (u, v, depth) where depth is the third homogeneous component before division.
    """
    assert pts_xyz.shape[1] >= 3
    ones = np.ones((pts_xyz.shape[0], 1), dtype=pts_xyz.dtype)
    pts_h = np.concatenate([pts_xyz[:, :3], ones], axis=1)  # [N,4]
    if proj.shape == (3, 4):
        uvw = pts_h @ proj.T  # [N,3]
        u = uvw[:, 0] / (uvw[:, 2] + 1e-6)
        v = uvw[:, 1] / (uvw[:, 2] + 1e-6)
        d = uvw[:, 2]
    elif proj.shape == (4, 4):
        uvw = pts_h @ proj.T  # [N,4]
        u = uvw[:, 0] / (uvw[:, 2] + 1e-6)
        v = uvw[:, 1] / (uvw[:, 2] + 1e-6)
        d = uvw[:, 2]
    else:
        raise ValueError(f'Unsupported projection shape: {proj.shape}')
    return u, v, d


def _gather_bilinear(feat: torch.Tensor, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Bilinear sample features at fractional x,y coordinates.

    feat: (C, H, W)
    xs, ys: (N,) in feature map coordinates (0..W-1 / 0..H-1)
    return: (N, C)
    """
    C, H, W = feat.shape
    x0 = torch.clamp(xs.floor().long(), 0, W - 1)
    y0 = torch.clamp(ys.floor().long(), 0, H - 1)
    x1 = torch.clamp(x0 + 1, 0, W - 1)
    y1 = torch.clamp(y0 + 1, 0, H - 1)

    wa = (x1.float() - xs) * (y1.float() - ys)
    wb = (xs - x0.float()) * (y1.float() - ys)
    wc = (x1.float() - xs) * (ys - y0.float())
    wd = (xs - x0.float()) * (ys - y0.float())

    Ia = feat[:, y0, x0].permute(1, 0)  # (N, C)
    Ib = feat[:, y0, x1].permute(1, 0)
    Ic = feat[:, y1, x0].permute(1, 0)
    Id = feat[:, y1, x1].permute(1, 0)

    out = (Ia * wa.unsqueeze(1) + Ib * wb.unsqueeze(1) + Ic * wc.unsqueeze(1) + Id * wd.unsqueeze(1))
    return out


def camera_bev_from_points(img_feats_level: torch.Tensor,
                           carrier_points: torch.Tensor,
                           img_meta: Dict,
                           img_input_shape: Tuple[int, int],
                           bev_shape: Tuple[int, int],
                           pc_range: Sequence[float],
                           proj_mats: Sequence[np.ndarray]) -> np.ndarray:
    """Generate BEV heatmap for camera by sampling camera features at projected 3D points.

    - img_feats_level: (N_cam, C, Hf, Wf)
    - carrier_points: (N_pts, C>=3) in LiDAR or RADAR coordinate consistent with proj_mats
    - img_meta: dict with 'img_shape' and 'scale_factor' if image resized
    - img_input_shape: (H_in, W_in) fed to backbone
    - bev_shape: (H_bev, W_bev)
    - pc_range: [x_min, y_min, z_min, x_max, y_max, z_max]
    - proj_mats: list of projection matrices from the carrier frame to each camera image
    """
    assert carrier_points.dim() == 2 and carrier_points.size(1) >= 3
    device = img_feats_level.device

    # Prepare BEV accumulator
    H_bev, W_bev = bev_shape
    bev_sum = torch.zeros((H_bev, W_bev), dtype=torch.float32, device=device)
    bev_cnt = torch.zeros((H_bev, W_bev), dtype=torch.float32, device=device)

    # Convert tensors to numpy for projection
    pts_np = carrier_points[:, :3].detach().cpu().numpy()

    # Image resize factors
    w_sf, h_sf = _get_scale_factors(img_meta)
    H_in, W_in = img_input_shape

    # For each camera, project and sample
    N_cam = img_feats_level.size(0)
    assert len(proj_mats) == N_cam or len(proj_mats) == 1, 'proj_mats must be len==N_cam or 1'

    for cam_idx in range(N_cam):
        proj = proj_mats[cam_idx] if len(proj_mats) > 1 else proj_mats[0]
        u, v, d = _project_points_to_pixels(pts_np, proj)
        # keep only points in front of the camera
        valid = (d > 1e-5)

        # apply image scaling to match network input
        u = u * w_sf
        v = v * h_sf

        # clip to image bounds
        umin, vmin = 0.0, 0.0
        umax, vmax = float(W_in - 1), float(H_in - 1)
        valid = valid & (u >= umin) & (u <= umax) & (v >= vmin) & (v <= vmax)
        if not np.any(valid):
            continue

        u = u[valid]
        v = v[valid]
        pts_valid = carrier_points[valid]

        # Map image pixels to feature map coordinates
        C, Hf, Wf = img_feats_level.size(1), img_feats_level.size(2), img_feats_level.size(3)
        xs = torch.as_tensor(u * (Wf / W_in), dtype=torch.float32, device=device)
        ys = torch.as_tensor(v * (Hf / H_in), dtype=torch.float32, device=device)

        # Sample per-point camera feature intensity (mean abs across channels)
        feat = img_feats_level[cam_idx]  # (C,Hf,Wf)
        sampled = _gather_bilinear(feat, xs, ys)  # (N_valid,C)
        intens = sampled.abs().mean(dim=1)  # (N_valid)

        # Map 3D points to BEV grid indices (x->W, y->H)
        x_min, y_min, _, x_max, y_max, _ = pc_range
        xs_m = pts_valid[:, 0]
        ys_m = pts_valid[:, 1]
        # normalized to [0,1)
        gx = (xs_m - x_min) / max(1e-6, (x_max - x_min))
        gy = (ys_m - y_min) / max(1e-6, (y_max - y_min))
        ix = torch.clamp((gx * W_bev).long(), 0, W_bev - 1)
        iy = torch.clamp((gy * H_bev).long(), 0, H_bev - 1)

        bev_sum.index_put_((iy, ix), intens, accumulate=True)
        one = torch.ones_like(intens)
        bev_cnt.index_put_((iy, ix), one, accumulate=True)

    # Avoid division by zero
    bev = torch.where(bev_cnt > 0, bev_sum / bev_cnt, torch.zeros_like(bev_sum))
    bev_np = bev.detach().cpu().numpy()
    # normalize to [0,1]
    bev_np = bev_np - bev_np.min()
    denom = bev_np.max() - bev_np.min()
    if denom > 0:
        bev_np = bev_np / denom
    return bev_np


def save_heatmap(heat: np.ndarray, title: str, path: str, extent=None):
    plt.figure(figsize=(6, 4))
    if extent is not None:
        plt.imshow(heat, cmap='magma', origin='lower', extent=extent)
        plt.xlabel('x (m)')
        plt.ylabel('y (m)')
    else:
        plt.imshow(heat, cmap='magma', origin='upper')
    plt.title(title)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def enumerate_combos(sensors: Iterable[str]) -> List[Tuple[str, ...]]:
    ordered = [s for s in ['lidar', 'camera', 'radar'] if s in sensors]
    combos: List[Tuple[str, ...]] = []
    for r in range(1, len(ordered) + 1):
        combos.extend(itertools.combinations(ordered, r))
    return combos


def _process_one_sample(cfg: Config,
                        model,
                        dataset,
                        args,
                        idx: int):
    """处理单个样本并保存热力图。"""
    # 让后续回退逻辑在缺少 meta.sample_idx 时仍可用
    args.sample_idx = idx

    sample = dataset[idx]
    batch = collate([sample], samples_per_gpu=1)
    device = next(model.parameters()).device
    batch = scatter_to_device(batch, device)
    batch = sanitize_batch_for_inference(batch)
    # 保持 GPU 路径下的 DataContainer，不要展开成 list，避免 img 退化为 list 而非 Tensor
    if device.type != 'cuda':
        batch = unwrap_batch_data(batch)

    img = batch.get('img', None)
    points = batch.get('points', None)
    radar_points = batch.get('radar_points', None)
    img_metas = batch.get('img_metas', None)
    prompt = batch.get('prompt', None)

    # 确保 img 为 Tensor，img_metas 为 list[dict]（直接调用 extract_feat 需要原生类型）
    def _first_tensor(x):
        if torch.is_tensor(x):
            return x
        if isinstance(x, DataContainer):
            return _first_tensor(x.data)
        if isinstance(x, (list, tuple)) and len(x) > 0:
            return _first_tensor(x[0])
        return None

    def _to_list_of_dicts(m):
        if isinstance(m, DataContainer):
            m = m.data
        # 压平单元素嵌套
        while isinstance(m, (list, tuple)) and len(m) == 1:
            m = m[0]
        # 若是单个 dict，包成列表
        if isinstance(m, dict):
            m = [m]
        # 现在 m 期望是 list[dict]
        return m

    img = _first_tensor(img)
    img_metas = _to_list_of_dicts(img_metas)
    # points / radar_points 需要是 list[Tensor]
    def _to_tensor_list(x):
        if isinstance(x, DataContainer):
            x = x.data
        # 压平单元素嵌套但保留列表语义
        while isinstance(x, (list, tuple)) and len(x) == 1 and not torch.is_tensor(x[0]):
            x = x[0]
        def as_tensor(e):
            if torch.is_tensor(e):
                return e
            t = getattr(e, 'tensor', None)
            if isinstance(t, torch.Tensor):
                return t
            try:
                return torch.as_tensor(e)
            except Exception:
                return None
        if isinstance(x, (list, tuple)):
            out = []
            for e in x:
                t = as_tensor(e)
                if t is not None:
                    out.append(t)
            if len(out) > 0:
                return out
        else:
            t = as_tensor(x)
            if t is not None:
                return [t]
        return x

    points = _to_tensor_list(points)
    radar_points = _to_tensor_list(radar_points)

    with torch.no_grad():
        img_feats, pts_feats, radar_feats, _ = model.extract_feat(
            points=points,
            img=img,
            radar=radar_points,
            img_metas=img_metas,
            prompt=prompt)

    heatmaps: Dict[str, np.ndarray] = {}
    if pts_feats is not None:
        tensor = get_tensor_from_output(pts_feats, args.feature_level)
        heatmaps['lidar'] = tensor_to_heatmap(tensor)
    if radar_feats is not None:
        tensor = get_tensor_from_output(radar_feats, 0)
        heatmaps['radar'] = tensor_to_heatmap(tensor)
    camera_needs_bev = img_feats is not None

    if not heatmaps:
        raise RuntimeError('没有成功提取任何模态的特征，请检查输入数据/配置。')

    reference_shape = None
    for key in ('lidar', 'radar'):
        if key in heatmaps:
            reference_shape = heatmaps[key].shape
            break
    if reference_shape is None and heatmaps:
        reference_shape = next(iter(heatmaps.values())).shape

    aligned_heatmaps: Dict[str, np.ndarray] = {}
    if camera_needs_bev:
        # 提取 img_metas
        meta_list = img_metas
        if isinstance(meta_list, (list, tuple)):
            meta = meta_list[0]
        else:
            meta = meta_list

        # 确定用于投影的 3D 载体点（优先使用 LiDAR，其次 Radar）
        carrier = None
        proj_mats = None
        # LiDAR 载体
        if points is not None and isinstance(points, (list, tuple)) and len(points) > 0 and torch.is_tensor(points[0]):
            carrier = points[0]
            lidar2img = _as_numpy_matrix(meta.get('lidar2img', None))
            if lidar2img is None:
                try:
                    sample_idx = int(meta.get('sample_idx', args.sample_idx))
                except Exception:
                    sample_idx = args.sample_idx
                proj = _build_proj_from_info_pkl(sample_idx)
                if not proj:
                    proj = _build_proj_from_kitti(sample_idx)
                lidar2img = proj.get('lidar2img', None)
            if lidar2img is not None:
                if isinstance(lidar2img, list):
                    proj_mats = [np.asarray(m) for m in lidar2img]
                else:
                    proj_mats = [np.asarray(lidar2img)]
        # Radar 载体（仅在未找到 LiDAR 的情况下）
        if carrier is None and radar_points is not None and isinstance(radar_points, (list, tuple)) and len(radar_points) > 0 and torch.is_tensor(radar_points[0]):
            carrier = radar_points[0]
            rad2img = _as_numpy_matrix(meta.get('radar2img', None) or meta.get('radar2img_P0', None))
            if rad2img is None:
                try:
                    sample_idx = int(meta.get('sample_idx', args.sample_idx))
                except Exception:
                    sample_idx = args.sample_idx
                proj = _build_proj_from_info_pkl(sample_idx)
                if not proj:
                    proj = _build_proj_from_kitti(sample_idx)
                rad2img = proj.get('radar2img_P0', None)
            if rad2img is not None:
                if isinstance(rad2img, list):
                    proj_mats = [np.asarray(m) for m in rad2img]
                else:
                    proj_mats = [np.asarray(rad2img)]

        # 如果存在 3D 载体且可获得投影矩阵，则生成相机 BEV
        if carrier is not None and proj_mats is not None and reference_shape is not None:
            img_tensor_level = get_tensor_from_output(img_feats, args.feature_level)
            if img_tensor_level.dim() == 5:
                cam_feats_lvl = img_tensor_level[0]
            elif img_tensor_level.dim() == 4:
                cam_feats_lvl = img_tensor_level
            else:
                raise ValueError(f'Unexpected image feat dims: {tuple(img_tensor_level.shape)}')

            # 网络输入尺寸
            if img is not None and torch.is_tensor(img):
                if img.dim() == 5:
                    H_in, W_in = int(img.shape[-2]), int(img.shape[-1])
                elif img.dim() == 4:
                    H_in, W_in = int(img.shape[-2]), int(img.shape[-1])
                else:
                    raise ValueError(f'Unexpected img dims: {tuple(img.shape)}')
            else:
                ishape = meta.get('img_shape', None)
                if ishape is None:
                    raise RuntimeError('无法确定图像输入尺寸，无法生成相机 BEV 热力图。')
                H_in, W_in = int(ishape[0]), int(ishape[1])

            cam_bev = camera_bev_from_points(
                img_feats_level=cam_feats_lvl,
                carrier_points=carrier,
                img_meta=meta,
                img_input_shape=(H_in, W_in),
                bev_shape=reference_shape,
                pc_range=getattr(cfg, 'point_cloud_range', None),
                proj_mats=proj_mats)
            heatmaps['camera'] = cam_bev
        else:
            print('[WARN] 无法生成相机 BEV 热力图：缺少 3D 载体点或投影矩阵（无点云/无radar或无lidar2img/radar2img）。')

    # 对已有热力图进行分辨率对齐
    for sensor, heat in heatmaps.items():
        aligned_heatmaps[sensor] = resize_heatmap(heat, reference_shape) \
            if heat.shape != reference_shape else heat

    pc_range = getattr(cfg, 'point_cloud_range', None)
    bev_extent = None
    if pc_range and len(pc_range) >= 6:
        bev_extent = [pc_range[0], pc_range[3], pc_range[1], pc_range[4]]

    sample_tag = f'sample_{idx:06d}'

    for sensor, heat in aligned_heatmaps.items():
        extent = bev_extent
        out_path = os.path.join(args.out_dir, f'{sample_tag}_{sensor}.png')
        save_heatmap(heat, f'{sensor.upper()} only', out_path, extent)

    combos = enumerate_combos(aligned_heatmaps.keys())
    for combo in combos:
        if len(combo) == 1:
            continue
        fused = fuse_heatmaps([aligned_heatmaps[s] for s in combo], reference_shape, args.fusion_op)
        extent = bev_extent
        combo_name = '+'.join(combo)
        title = f'{combo_name} ({args.fusion_op})'
        out_path = os.path.join(args.out_dir, f'{sample_tag}_{combo_name}_{args.fusion_op}.png')
        save_heatmap(fused, title, out_path, extent)

def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    import_plugins(cfg, args.config)

    dataset_cfg = copy.deepcopy(cfg.data[args.split])
    dataset_cfg.test_mode = True
    dataset = build_dataset(dataset_cfg)
    device = torch.device(args.device)
    model = build_model_from_cfg(cfg, args.checkpoint, device)
    os.makedirs(args.out_dir, exist_ok=True)
    start = max(0, int(getattr(args, 'batch_start', 0)))
    end = int(getattr(args, 'batch_end', 50))
    if start > end:
        raise ValueError(f'批量范围无效: start({start}) > end({end})')
    end = min(end, len(dataset) - 1)
    for idx in range(start, end + 1):
        _process_one_sample(cfg, model, dataset, args, idx)
    print(f'可视化完成，结果保存在: {os.path.abspath(args.out_dir)}')


if __name__ == '__main__':
    main()