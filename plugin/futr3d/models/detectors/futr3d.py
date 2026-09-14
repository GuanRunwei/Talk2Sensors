import warnings
import logging

import torch
from torch.nn import functional as F

from mmcv.ops import Voxelization
from mmcv.runner import force_fp32

from mmcv.parallel import DataContainer
from mmdet3d.models import builder
from mmdet3d.models.builder import DETECTORS
from mmdet3d.models.detectors import Base3DDetector, MVXTwoStageDetector
from mmdet3d.core import bbox3d2result, merge_aug_bboxes_3d
from plugin.futr3d.models.utils.grid_mask import GridMask

@DETECTORS.register_module()
class FUTR3D(MVXTwoStageDetector):
    def __init__(self,
                 use_lidar=True,
                 use_camera=False,
                 use_radar=False,
                 use_grid_mask=False,
                 pts_voxel_layer=None,
                 pts_voxel_encoder=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 radar_voxel_layer=None,
                 radar_voxel_encoder=None,
                 radar_middle_encoder=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 freeze_backbone=False,
                 aux_weight=1.0,
                 use_text=False,
                 text_backbone=None,
                 init_cfg=None):
        super(FUTR3D, self).__init__(init_cfg=init_cfg)

        self.use_lidar = use_lidar
        self.use_camera = use_camera
        self.use_radar = use_radar
        self.use_text = use_text and text_backbone is not None
        self.use_grid_mask = use_grid_mask
        if self.use_grid_mask:
            self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)

        if pts_voxel_layer:
            self.pts_voxel_layer = Voxelization(**pts_voxel_layer)
        if pts_voxel_encoder:
            self.pts_voxel_encoder = builder.build_voxel_encoder(
                pts_voxel_encoder)
        if pts_middle_encoder:
            self.pts_middle_encoder = builder.build_middle_encoder(
                pts_middle_encoder)
        if pts_backbone:
            self.pts_backbone = builder.build_backbone(pts_backbone)
        if pts_fusion_layer:
            self.pts_fusion_layer = builder.build_fusion_layer(
                pts_fusion_layer)
        if pts_neck is not None:
            self.pts_neck = builder.build_neck(pts_neck)
        
        if radar_voxel_layer:
            self.radar_voxel_layer = Voxelization(**radar_voxel_layer)
        if radar_voxel_encoder:
            self.radar_voxel_encoder = builder.build_voxel_encoder(
                radar_voxel_encoder)
        if radar_middle_encoder:
            self.radar_middle_encoder = builder.build_middle_encoder(
                radar_middle_encoder)

        if pts_bbox_head:
            pts_train_cfg = train_cfg.pts if train_cfg else None
            pts_bbox_head.update(train_cfg=pts_train_cfg)
            pts_test_cfg = test_cfg.pts if test_cfg else None
            pts_bbox_head.update(test_cfg=pts_test_cfg)
            self.pts_bbox_head = builder.build_head(pts_bbox_head)

        if img_backbone:
            self.img_backbone = builder.build_backbone(img_backbone)
        if img_neck is not None:
            self.img_neck = builder.build_neck(img_neck)
        if img_rpn_head is not None:
            self.img_rpn_head = builder.build_head(img_rpn_head)
        if img_roi_head is not None:
            self.img_roi_head = builder.build_head(img_roi_head)
        if text_backbone is not None:
            # self.text_backbone = builder.build_backbone(text_backbone)
            self.text_backbone = builder.build_backbone(text_backbone)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.aux_weight = aux_weight
        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for modules in [self.img_backbone, self.img_neck, self.pts_backbone, \
                        self.pts_middle_encoder, self.pts_neck]: 
            if modules is not None:
                modules.eval()
                for param in modules.parameters():
                    param.requires_grad = False

    def _log_prompt_debug(self, prompt, img_metas=None, stage='train'):
        """Prompt logging (disabled): below is the original logger, commented out.

        To re-enable, uncomment the block and adjust verbosity as needed.
        """
        # try:
        #     logger = logging.getLogger('mmdet')
        #     # normalize into a flat list of entries matching data flow
        #     if isinstance(prompt, DataContainer):
        #         prompt = prompt.data
        #     prompt_list = prompt if isinstance(prompt, (list, tuple)) else [prompt]
        #     # Flatten potential nested lists/containers (e.g., from TTA wrappers)
        #     normalized = []
        #     queue = list(prompt_list)
        #     while queue:
        #         entry = queue.pop(0)
        #         if isinstance(entry, DataContainer):
        #             normalized.append(entry.data)
        #         elif isinstance(entry, (list, tuple)):
        #             queue.extend(entry)
        #         else:
        #             normalized.append(entry)
        #     prompt_list = normalized
        #
        #     bs = len(prompt_list)
        #     non_empty = 0
        #     tokenized = 0
        #     details = []
        #     for i, entry in enumerate(prompt_list):
        #         sid = None
        #         if isinstance(img_metas, (list, tuple)) and i < len(img_metas):
        #             sid = img_metas[i].get('sample_idx', None)
        #         text = ''
        #         ids_len = None
        #         mask_len = None
        #         token_type_len = None
        #         if isinstance(entry, dict):
        #             text = entry.get('text_prompt', '')
        #             ids = entry.get('input_ids', None)
        #             am = entry.get('attention_mask', None)
        #             tt = entry.get('token_type_ids', None)
        #             if ids is not None:
        #                 tokenized += 1
        #                 try:
        #                     ids_len = int(getattr(ids, 'shape', [0])[-1])
        #                 except Exception:
        #                     ids_len = None
        #             if am is not None:
        #                 try:
        #                     mask_len = int(getattr(am, 'shape', [0])[-1])
        #                 except Exception:
        #                     mask_len = None
        #             if tt is not None:
        #                 try:
        #                     token_type_len = int(getattr(tt, 'shape', [0])[-1])
        #                 except Exception:
        #                     token_type_len = None
        #         if text is None:
        #             text = ''
        #         if isinstance(text, str) and len(text.strip()) > 0:
        #             non_empty += 1
        #         if i < 2:  # show up to first 2 entries in detail
        #             preview = text.strip().replace('\n', ' ')[:64] if isinstance(text, str) else str(type(text))
        #             details.append(
        #                 f"i={i} sid={sid} text_len={len(text) if isinstance(text, str) else 'NA'} "
        #                 f"preview=\"{preview}\" ids_len={ids_len} mask_len={mask_len} token_type_len={token_type_len}")
        #     summary = f"[{stage}] prompts={bs} non_empty={non_empty} tokenized={tokenized}"
        #     if details:
        #         summary += "; " + "; ".join(details)
        #     logger.info(summary)
        #     if non_empty == 0:
        #         warnings.warn(f'All prompts in this batch are empty during {stage}; proceeding.')
        # except Exception:
        #     # Do not break the training/testing due to logging failures
        #     return
        return

    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        B = img.size(0)
        if img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)

            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_()
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.view(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img = img.float() #zrx for vod
            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        assert len(img_feats_reshaped) > 0, 'Image features empty'  # final inspection
        assert img_feats_reshaped[0].size(0) == B, 'Image feature batch mismatch'  # final inspection
        assert torch.isfinite(img_feats_reshaped[0]).all(), 'Image features contain NaN/Inf'  # final inspection
        return img_feats_reshaped

    def extract_pts_feat(self, pts):
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        
        voxels, num_points, coors = self.voxelize(pts)

        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        batch_size = coors[-1, 0] + 1
       
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        # x could be a list (e.g., FPN outputs) or a tensor
        if isinstance(x, (list, tuple)) and len(x) > 0:
            assert x[0].size(0) == batch_size, 'LiDAR feature batch mismatch'  # final inspection
            assert torch.isfinite(x[0]).all(), 'LiDAR features contain NaN/Inf'  # final inspection
        elif torch.is_tensor(x):
            assert x.size(0) == batch_size, 'LiDAR feature batch mismatch'  # final inspection
            assert torch.isfinite(x).all(), 'LiDAR features contain NaN/Inf'  # final inspection
        return x
    
    def extract_radar_feat(self, radar, img_metas):
        """Extract features of points."""

        voxels, num_points, coors = self.radar_voxelize(radar)

        voxel_features = self.radar_voxel_encoder(voxels, num_points, coors)
        batch_size = coors[-1, 0] + 1
        
        x = self.radar_middle_encoder(voxel_features, coors, batch_size)
        assert torch.is_tensor(x) and x.size(0) == batch_size, 'Radar feature batch mismatch'  # final inspection
        assert torch.isfinite(x).all(), 'Radar features contain NaN/Inf'  # final inspection
        return [x]

    def extract_text_feat(self, prompt):
        """Tokenize prompt tensors into ALBERT features."""
        if isinstance(prompt, DataContainer):
            prompt = prompt.data
        if isinstance(prompt, list) and len(prompt) > 0 and isinstance(prompt[0], DataContainer):
            prompt = [p.data for p in prompt]
        # Prompt input sanity: if dict missing text_prompt, treat as empty and warn
        if prompt is not None:
            first_prompt = prompt[0] if isinstance(prompt, (list, tuple)) else prompt
            if isinstance(first_prompt, dict) and 'text_prompt' not in first_prompt:
                warnings.warn('Prompt dictionary missing `text_prompt`; treating as empty.')
                first_prompt['text_prompt'] = ''
        if not self.use_text or prompt is None or self.text_backbone is None:
            return None
        if isinstance(prompt, (list, tuple)):
            prompt_list = list(prompt)
        else:
            prompt_list = [prompt]
        # 在测试/评估阶段，prompt 可能被多重列表或 DataContainer 包裹
        # 这里统一展开并提取 DataContainer.data，保证 entry 为字典
        normalized_prompt = []
        queue = list(prompt_list)
        while queue:
            entry = queue.pop(0)
            if isinstance(entry, DataContainer):
                normalized_prompt.append(entry.data)
            elif isinstance(entry, (list, tuple)):
                queue.extend(entry)
            else:
                normalized_prompt.append(entry)
        prompt_list = normalized_prompt
        tensor_keys = ['input_ids', 'attention_mask', 'token_type_ids']
        stacked = {}
        for key in tensor_keys:
            tensors = []
            missing = False
            for entry in prompt_list:
                value = entry.get(key, None)
                if value is None:
                    missing = True
                    break
                if not torch.is_tensor(value):
                    value = torch.as_tensor(value)
                tensors.append(value)
            if missing or len(tensors) == 0:
                continue
            stacked[key] = torch.stack(tensors, dim=0).to(
                next(self.text_backbone.parameters()).device if list(
                    self.text_backbone.parameters()) else tensors[0].device)
        if 'input_ids' not in stacked or 'attention_mask' not in stacked:
            warnings.warn('Token tensors missing required keys; skipping text backbone.')
            return None
        text_features, text_cls, text_pad_mask = self.text_backbone(stacked)
        assert text_features.size(0) == stacked['input_ids'].size(0), 'Text feature batch mismatch'  # final inspection
        assert torch.isfinite(text_features).all(), 'Text features contain NaN/Inf'  # final inspection
        return dict(
            token=text_features,
            cls=text_cls,
            pad_mask=text_pad_mask)

    # def extract_feat(self, points, img, radar, img_metas):
    def extract_feat(self, points, img, radar, img_metas, prompt=None):
        """Extract features from images and points.

        Args:
            points (list[torch.Tensor]): Lidar point inputs.
            img (torch.Tensor): Image inputs.
            radar (list[torch.Tensor]): Radar point inputs.
            img_metas (list[dict]): Meta info.
            prompt (Any, optional): Text prompt or related metadata that
                flows through the forward pipeline.
        """
        
        img_feats = self.extract_img_feat(img, img_metas) if self.use_camera else None
        pts_feats = self.extract_pts_feat(points) if self.use_lidar else None
        radar_feats = self.extract_radar_feat(radar, img_metas) if self.use_radar else None
        text_feats = self.extract_text_feat(prompt)
        return (img_feats, pts_feats, radar_feats, text_feats)

    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        return voxels, num_points, coors_batch

    @torch.no_grad()
    @force_fp32()
    def radar_voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.radar_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        return voxels, num_points, coors_batch

    # def forward_train(self,
    #                   points=None,
    #                   img_metas=None,
    #                   radar_points=None,
    #                   gt_bboxes_3d=None,
    #                   gt_labels_3d=None,
    #                   gt_labels=None,
    #                   gt_bboxes=None,
    #                   img=None,
    #                   radar=None, # defined by futr3d, not used in ours
    #                   proposals=None,
    #                   gt_bboxes_ignore=None):
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      radar_points=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      radar=None, # defined by futr3d, not used in ours
                      proposals=None,
                      gt_bboxes_ignore=None,
                      prompt=None):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor, optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        if self.use_lidar:
            assert points is not None and len(points) == len(img_metas), \
                'LiDAR batch mismatch'  # final inspection
        if self.use_camera:
            assert img is not None and img.size(0) == len(img_metas), \
                'Camera batch mismatch'  # final inspection
        if self.use_radar:
            assert radar_points is not None and len(radar_points) == len(img_metas), \
                'Radar batch mismatch'  # final inspection
        if self.use_text:
            # No hard assertions; prompt logging disabled.
            if prompt is None:
                # warnings.warn('Prompt input missing in train stage; proceeding without text.')
                pass

        self._log_prompt_debug(prompt, img_metas=img_metas, stage='train')
        # img_feats, pts_feats, radar_feats = self.extract_feat(
        #     # points=points, img=img, radar=radar, img_metas=img_metas) # need change: add radar_points etc - zrx
        #     points=points, img=img, radar=radar_points, img_metas=img_metas)
        img_feats, pts_feats, radar_feats, text_feats = self.extract_feat(
            points=points,
            img=img,
            radar=radar_points,
            img_metas=img_metas,
            prompt=prompt)
        
        losses = dict()
        losses_pts = self.forward_pts_train(pts_feats, img_feats, radar_feats, text_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        
        return losses

    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          radar_feats,
                          text_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        outputs_classes, outputs_coords, aux_outs = \
            self.pts_bbox_head(pts_feats, img_feats, radar_feats, img_metas, text_feats=text_feats)
        loss_inputs = (outputs_classes, outputs_coords, gt_bboxes_3d, gt_labels_3d, img_metas)
        
        losses = self.pts_bbox_head.loss(
            *loss_inputs, gt_bboxes_ignore=gt_bboxes_ignore)
        
        if aux_outs is not None:
            aux_loss_inputs = [gt_bboxes_3d, gt_labels_3d, aux_outs]
            aux_losses = self.pts_bbox_head.aux_head.loss(*aux_loss_inputs)
            for k, v in aux_losses.items():
                losses[f'aux_{k}'] = v * self.aux_weight
        return losses
    
    # def forward_test(self, img_metas, points=None, img=None, radar=None, **kwargs):
    def forward_test(self,
                     img_metas,
                     points=None,
                     img=None,
                     radar=None,
                     prompt=None,
                     **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        radar = kwargs.pop('radar_points', radar)
        prompt = kwargs.pop('prompt', prompt)
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var))) 
        img = [img] if img is None else img
        points = [points] if points is None else points
        radar = [radar] if radar is None else radar
        
        # Normalize and select first augmentation group (no TTA by default)
        ref_img_metas = img_metas[0] if isinstance(img_metas[0], (list, tuple)) else img_metas
        cur_points = points[0] if isinstance(points, (list, tuple)) else points
        cur_img = img[0] if isinstance(img, (list, tuple)) else img
        cur_radar = radar[0] if isinstance(radar, (list, tuple)) else radar

        # Old (buggy) return sliced the batch image tensor per-sample; keep for reference.
        # return self.simple_test(img_metas[0], points[0], img[0], radar[0], **kwargs)
        # Correct: pass full-batch tensors to simple_test so that batch size matches img_metas.
        return self.simple_test(
            ref_img_metas,
            cur_points,
            cur_img,
            cur_radar,
            prompt=(prompt[0] if isinstance(prompt, (list, tuple)) else prompt),
            **kwargs)

    # def dummy_forward(self, img_metas, img=None, radar=None, points=None):
    def dummy_forward(self,
                      img_metas,
                      img=None,
                      radar=None,
                      points=None,
                      prompt=None):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var))) 
        img = [img] if img is None else img
        points = [points] if points is None else points
        radar = [radar] if radar is None else radar
        
        self._log_prompt_debug(prompt, img_metas=img_metas, stage='dummy')
        # img_feats, pts_feats, radar_feats = self.extract_feat(
        #     points=points, img=img, radar=radar, img_metas=img_metas)
        ref_img_metas = img_metas[0] if isinstance(img_metas[0], list) else img_metas
        cur_points = points[0] if isinstance(points, (list, tuple)) else points
        cur_img = img[0] if isinstance(img, (list, tuple)) else img
        cur_radar = radar[0] if isinstance(radar, (list, tuple)) else radar
        img_feats, pts_feats, radar_feats, text_feats = self.extract_feat(
            points=cur_points,
            img=cur_img,
            radar=cur_radar,
            img_metas=ref_img_metas,
            prompt=(prompt[0] if isinstance(prompt, (list, tuple)) else prompt))
        
        bbox_list = [dict() for i in range(len(img_metas))]
        
        outs = self.pts_bbox_head(
            pts_feats, img_feats, radar_feats, img_metas, text_feats=text_feats)
        return outs

    def simple_test_pts(self, pts_feats, img_feats, radar_feats, img_metas, text_feats=None, rescale=False):
        """Test function of point cloud branch."""
        outputs_classes, outputs_coords, aux_outs = \
            self.pts_bbox_head(pts_feats, img_feats, radar_feats, img_metas, text_feats=text_feats)
        outs = (outputs_classes, outputs_coords)
        
        bbox_list = self.pts_bbox_head.get_bboxes(
            *outs, img_metas, rescale=rescale)
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        return bbox_results

    # def simple_test(self, img_metas, points=None, img=None, radar=None, rescale=False):
    def simple_test(self,
                    img_metas,
                    points=None,
                    img=None,
                    radar=None,
                    prompt=None,
                    rescale=False):
        """Test function without augmentaiton."""
        if self.use_lidar:
            assert points is not None and len(points) == len(img_metas), \
                'LiDAR batch mismatch (test)'  # final inspection
        if self.use_camera:
            assert img is not None and img.size(0) == len(img_metas), \
                'Camera batch mismatch (test)'  # final inspection
        if self.use_radar:
            assert radar is not None and len(radar) == len(img_metas), \
                'Radar batch mismatch (test)'  # final inspection
        if self.use_text:
            # Handle potential TTA nesting for prompt
            if isinstance(prompt, (list, tuple)) and len(prompt) > 0 and isinstance(prompt[0], (list, tuple)):
                prompt = prompt[0]
            if prompt is None:
                # warnings.warn('Prompt input missing (test); proceeding without text.')
                pass

        self._log_prompt_debug(prompt, img_metas=img_metas, stage='test')
        # img_feats, pts_feats, radar_feats = self.extract_feat(
        #     points=points, img=img, radar=radar, img_metas=img_metas)
        img_feats, pts_feats, radar_feats, text_feats = self.extract_feat(
            points=points,
            img=img,
            radar=radar,
            img_metas=img_metas,
            prompt=prompt)

        bbox_list = [dict() for i in range(len(img_metas))]
        
        bbox_pts = self.simple_test_pts(
            pts_feats, img_feats, radar_feats, img_metas, text_feats=text_feats, rescale=rescale)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        
        return bbox_list
    
    # def aug_test(self, img_metas, points=None, imgs=None, radar=None, rescale=False):
    def aug_test(self,
                 img_metas,
                 points=None,
                 imgs=None,
                 radar=None,
                 prompt=None,
                 rescale=False):
        """Test function with augmentaiton."""
        img_feats, pts_feats = self.extract_feats(points, img_metas, imgs)

        bbox_list = dict()
        if pts_feats and self.with_pts_bbox:
            bbox_pts = self.aug_test_pts(pts_feats, img_metas, rescale)
            bbox_list.update(pts_bbox=bbox_pts)
        return [bbox_list]

    def aug_test_pts(self, feats, img_metas, rescale=False):
        """Test function of point cloud branch with augmentaiton."""
        # only support aug_test for one sample
        aug_bboxes = []
        for x, img_meta in zip(feats, img_metas):
            outs = self.pts_bbox_head(x)
            bbox_list = self.pts_bbox_head.get_bboxes(
                *outs, img_meta, rescale=rescale)
            bbox_list = [
                dict(boxes_3d=bboxes, scores_3d=scores, labels_3d=labels)
                for bboxes, scores, labels in bbox_list
            ]
            aug_bboxes.append(bbox_list[0])

        # after merging, bboxes will be rescaled to the original image size
        merged_bboxes = merge_aug_bboxes_3d(aug_bboxes, img_metas,
                                            self.pts_bbox_head.test_cfg)
        return merged_bboxes
