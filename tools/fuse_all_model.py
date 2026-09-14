import torch

CAM_CKPT = 'work_dirs/detr3d_cam/detr3d_resnet101.pth'
LIDAR_CKPT = 'work_dirs/lidar_0075v_900q-modified-for-vod/latest.pth'
RADAR_CKPT = 'work_dirs/TJ4D_radar_only/epoch_80.pth'
OUT_CKPT = 'work_dirs/fused_checkpoints/TJ4D-fused_lidar_radar_cam.pth'

# Prefixes that uniquely identify LiDAR / radar modules in FUTR3D.
LIDAR_PREFIXES = ('pts_',)
RADAR_PREFIXES = ('radar_',)


def _matches_prefix(key, prefixes):
    """Return True if key belongs to one of the provided module prefixes."""
    for prefix in prefixes:
        if key.startswith(prefix) or key.startswith(f'module.{prefix}'):
            return True
    return False


def _filter_state_dict(state_dict, prefixes):
    """Keep only the keys whose module names belong to given prefixes."""
    if not prefixes:
        return {}
    return {k: v for k, v in state_dict.items() if _matches_prefix(k, prefixes)}


def fuse():
    state_dict_img = torch.load(CAM_CKPT)['state_dict']
    state_dict_lidar = torch.load(LIDAR_CKPT)['state_dict']
    state_dict_radar = torch.load(RADAR_CKPT)['state_dict']

    fused = state_dict_img.copy()
    fused.update(_filter_state_dict(state_dict_lidar, LIDAR_PREFIXES))
    fused.update(_filter_state_dict(state_dict_radar, RADAR_PREFIXES))

    torch.save({'state_dict': fused}, OUT_CKPT)
    print(f'Fused checkpoint saved to {OUT_CKPT}')


if __name__ == '__main__':
    fuse()

