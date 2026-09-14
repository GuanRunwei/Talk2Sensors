import torch

img_ckpt = torch.load('work_dirs/detr3d_cam/detr3d_resnet101.pth')
state_dict1 = img_ckpt['state_dict']

pts_ckpt = torch.load('work_dirs/lidar_0075v_900q-modified-for-vod/latest.pth')
state_dict2 = pts_ckpt['state_dict']
# pts_head in camera checkpoint will be overwrite by lidar checkpoint
state_dict1.update(state_dict2)

merged_state_dict = state_dict1

save_checkpoint = {'state_dict':merged_state_dict }

torch.save(save_checkpoint, 'work_dirs/fused_checkpoints/lidar_cam_fusion.pth')
