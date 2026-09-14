import numpy as np
import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional  
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import (ATTENTION,
                                      TRANSFORMER_LAYER_SEQUENCE)
from mmcv.cnn.bricks.transformer import (MultiScaleDeformableAttention,
                                         TransformerLayerSequence,
                                         build_transformer_layer_sequence)
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction
from mmcv.runner.base_module import BaseModule
from mmcv.utils import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE
from mmdet.models.utils.builder import TRANSFORMER


def inverse_sigmoid(x, eps=1e-5):
    """Inverse function of sigmoid.
    Args:
        x (Tensor): The tensor to do the
            inverse.
        eps (float): EPS avoid numerical
            overflow. Defaults 1e-5.
    Returns:
        Tensor: The x has passed the inverse
            function of sigmoid, has same
            shape with input.
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


@ATTENTION.register_module()
class FUTR3DAttention(BaseModule):
    """An attention module used in Deformable-Detr.
    `Deformable DETR: Deformable Transformers for End-to-End Object Detection.
    <https://arxiv.org/pdf/2010.04159.pdf>`_.
    Args:
        embed_dims (int): The embedding dimension of Attention.
            Default: 256.
        num_heads (int): Parallel attention heads. Default: 8.
        num_levels (int): The number of feature map used in
            Attention. Default: 4.
        num_points (int): The number of sampling points for
            each query in each head. Default: 4.
        im2col_step (int): The step used in image_to_column.
            Default: 64.
        dropout (float): A Dropout layer on `inp_identity`.
            Default: 0.1.
        batch_first (bool): Key, Query and Value are shape of
            (batch, n, embed_dim)
            or (n, batch, embed_dim). Default to False.
        norm_cfg (dict): Config dict for normalization layer.
            Default: None.
        init_cfg (obj:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
    """

    # 原始签名（保留）：
    # def __init__(self,
    #              use_lidar=True,
    #              use_camera=False,
    #              use_radar=False,
    #              use_text=False,
    #              embed_dims=256,
    #              radar_dims=64,
    #              text_dim=768,
    #              num_cams=6,
    #              num_heads=8,
    #              num_levels=4,
    #              num_points=4,
    #              im2col_step=64,
    #              dropout=0.1,
    #              pc_range=None,
    #              rad_cuda=True,
    #              batch_first=False,
    #              norm_cfg=None,
    #              init_cfg=None):
    def __init__(self,
                 use_lidar=True,
                 use_camera=False,
                 use_radar=False,
                 use_text=False,
                 embed_dims=256,
                 radar_dims=64,
                 text_dim=768,
                 num_cams=6,
                 num_heads=8,
                 num_levels=4,
                 num_points=4,
                 im2col_step=64,
                 dropout=0.1,
                 pc_range=None,
                 rad_cuda=True,
                 batch_first=False,
                 norm_cfg=None,
                 init_cfg=None,
                 # td+配置开关：三种融合机制选择（默认沿用原始融合逻辑）
                 fusion_mechanism: str = 'original',  # one of: 'original', 'dynamic_gated', 'sparse_cross', 'adaptive'
                 # td+稀疏交叉注意力：top-k 超参（若 <=0 则不启用）
                 sparse_k: int = 0,
                 # 可选：相机分支 top-k，若不设则复用 sparse_k
                 img_sparse_k: Optional[int] = None,
                 # 可选：雷达/激光分支 top-k，若不设则复用 sparse_k
                 lidar_sparse_k: Optional[int] = None,                                                                                                       
                 radar_sparse_k: Optional[int] = None,
                 # two_phase_text_guided 超参
                 phase1_hidden_dim: int = 128,
                 phase2_cross_heads: int = 8,
                 phase2_topk_modalities: int = 0):  # 0 = use all
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.use_lidar = use_lidar
        self.use_camera = use_camera
        self.use_radar = use_radar
        self.use_text = use_text
        self.pc_range = pc_range
        self.num_cams = num_cams
        self.rad_cuda = rad_cuda

        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.fused_embed = 0
        # td+融合机制选择（original | dynamic_gated | sparse_cross | adaptive）
        self.fusion_mechanism = fusion_mechanism
        # td+稀疏交叉注意力：各分支 top-k 配置
        self.sparse_k = max(int(sparse_k), 0)
        self.img_sparse_k = max(int(img_sparse_k), 0) if img_sparse_k is not None else self.sparse_k
        self.lidar_sparse_k = max(int(lidar_sparse_k), 0) if lidar_sparse_k is not None else self.sparse_k
        self.radar_sparse_k = max(int(radar_sparse_k), 0) if radar_sparse_k is not None else self.sparse_k
        # two_phase_text_guided 配置
        self.phase1_hidden_dim = phase1_hidden_dim
        self.phase2_cross_heads = phase2_cross_heads
        self.phase2_topk_modalities = max(int(phase2_topk_modalities), 0)
        # ===== 传感器权重可视化钩子 =====
        # 当 _capture_fusion_weights=True 时，每次 forward 会缓存各解码层的
        #   gates:        [B, NQ, M]  每个 query 对每个传感器模态的融合权重
        #   global_gates: [B, M]      全局（按样本）模态权重
        #   ref_pts:      [B, NQ, 3]  query 的 3D 参考点（归一化 xyz）
        #   order:        模态名列表，例如 ['cam', 'lidar']，对应 gates 的通道顺序
        self._capture_fusion_weights = False
        self._fusion_weight_cache = {'gates': [], 'global_gates': [], 'ref_pts': [], 'order': None,
                                     'global_logits': [], 'spatial_scores': [],
                                     'modality_gates': [], 'gate_logits': [],
                                     'text_scale_lidar': [], 'text_scale_img': [], 'text_scale_radar': [],
                                     'feats_map': [], 'text_kv': []}
        if self.use_lidar:
            self.sampling_offsets = nn.Linear(
                embed_dims, num_heads * num_levels * num_points * 2)
            self.attention_weights = nn.Linear(embed_dims,
                                            num_heads * num_levels * num_points)
            self.value_proj = nn.Linear(embed_dims, embed_dims)
            self.output_proj = nn.Linear(embed_dims, embed_dims)
            self.fused_embed += embed_dims
        
        if self.use_camera:
            self.img_attention_weights = nn.Linear(embed_dims,
                                           num_cams*num_levels)

            self.img_output_proj = nn.Linear(embed_dims, embed_dims)
        
            self.position_encoder = nn.Sequential(
                nn.Linear(3, self.embed_dims), 
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dims, self.embed_dims), 
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=True),
            )
            self.weight_dropout = nn.Dropout(0.0)
            self.fused_embed += embed_dims
        if self.use_radar:
            self.rad_sampling_offsets = nn.Linear(
                embed_dims, num_heads * num_points * 2)
            self.rad_attention_weights = nn.Linear(embed_dims,
                                            num_heads * num_points)
            self.rad_value_proj = nn.Linear(radar_dims, radar_dims)
            self.rad_output_proj = nn.Linear(radar_dims, radar_dims)
            self.fused_embed += radar_dims

        if self.use_text:
            # 原始 FUTR3D 没有文本分支，此处保留注释用以对比。
            self.text_key_proj = nn.Linear(text_dim, embed_dims)
            self.text_value_proj = nn.Linear(text_dim, embed_dims)
            self.text_query_proj = nn.Linear(embed_dims, embed_dims)
            self.text_output_proj = nn.Linear(embed_dims, embed_dims)
            self.fused_embed += embed_dims

        if self.fused_embed > embed_dims:
            self.modality_fusion_layer = nn.Sequential(
                nn.Linear(self.fused_embed, self.embed_dims),
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=False),
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims),
            )

        # td+动态门控融合：门控生成器（简化实现，基于文本全局门+模态局部门）
        # 仅当选择 dynamic_gated 或 adaptive 时会用到这些层
        if self.fusion_mechanism in ('dynamic_gated', 'adaptive', 'sparse_cross'):
            # 文本->全局门（B, 3），稍后在 forward 用 softmax 归一
            self.dg_text_to_gate = nn.Sequential(
                nn.Linear(self.embed_dims, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(512, 3)
            )
            # 模态局部门（对每个 query 位置产出各自分数，再归一）
            self.dg_gate_img = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims // 4),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dims // 4, 1)
            ) if self.use_camera else None
            self.dg_gate_lidar = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims // 4),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dims // 4, 1)
            ) if self.use_lidar else None
            self.dg_gate_radar = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims // 4),
                nn.ReLU(inplace=True),
                nn.Linear(self.embed_dims // 4, 1)
            ) if self.use_radar else None

        # 雷达分支原始维度与 embed_dims 不一致，需先对齐（在所有需要多模态融合的机制中都需要）
        if self.use_radar and self.fusion_mechanism in ('dynamic_gated', 'adaptive', 'sparse_cross', 'two_phase_text_guided'):
            self.rad2embed = nn.Linear(radar_dims, embed_dims)
        else:
            self.rad2embed = None

        # td+自适应融合：可学习权重+残差+FFN
        if self.fusion_mechanism == 'adaptive':
            # 两路：文本输出 vs 多模态注意输出
            self.af_fusion_weights = nn.Parameter(torch.ones(2))
            self.af_norm1 = nn.LayerNorm(self.embed_dims)
            self.af_norm2 = nn.LayerNorm(self.embed_dims)
            self.af_ffn = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims * 4),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(self.embed_dims * 4, self.embed_dims)
            )

        # ========== Two-Phase Text-Guided Fusion ==========
        # Phase 1: 文本-传感器点积粗糙锚定（在各传感器采样时对文本特征做点积，
        #          产生空间注意力权重，粗略锁定目标区域）
        # Phase 2: 软门控交叉注意力融合（文本特征与多传感器特征做跨模态交叉注意力，
        #          通过软门控机制动态选择不同模态的重要程度）
        if self.fusion_mechanism == 'two_phase_text_guided':
            # ---- Phase 1 模块 ----
            # 文本投影层：将文本特征投影到与传感器特征相同的维度，用于点积
            self.p1_text_proj_lidar = nn.Linear(self.embed_dims, self.embed_dims) if self.use_lidar else None
            self.p1_text_proj_img = nn.Linear(self.embed_dims, self.embed_dims) if self.use_camera else None
            self.p1_text_proj_radar = nn.Linear(self.embed_dims, self.embed_dims) if self.use_radar else None

            # 文本全局上下文投影（用于生成粗糙锚定的偏置）
            self.p1_text_global_proj = nn.Sequential(
                nn.Linear(self.embed_dims, self.phase1_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.phase1_hidden_dim, self.embed_dims)
            )

            # 各模态点积融合层：将点积结果与原始注意力权重融合
            # 产出缩放因子，调制原始 attention weights
            # 简化设计：直接用 sigmoid(dot_product) 作为缩放因子，不再经过 MLP
            # 保留可学习的温度参数以控制 sigmoid 的锐度
            self.p1_temp_lidar = nn.Parameter(torch.ones(1)) if self.use_lidar else None
            self.p1_temp_img = nn.Parameter(torch.ones(1)) if self.use_camera else None
            self.p1_temp_radar = nn.Parameter(torch.ones(1)) if self.use_radar else None

            # ---- Phase 2 模块 ----
            # 软门控：文本特征 → 模态门控权重（每个 query 对每个模态的权重）
            modalities_count = int(self.use_lidar) + int(self.use_camera) + int(self.use_radar)
            self.p2_modality_gates = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.ReLU(inplace=True),
                nn.LayerNorm(self.embed_dims),
                nn.Linear(self.embed_dims, max(modalities_count, 1))
            )

            # 最终交叉注意力层：融合后的多传感器特征与文本特征的交叉注意力
            self.p2_final_cross_attn = nn.MultiheadAttention(
                embed_dim=self.embed_dims,
                num_heads=self.phase2_cross_heads,
                dropout=0.1,
                batch_first=True
            ) if self.use_text else None

            # 雷达维度对齐层（如果雷达原始维度不同于 embed_dims）
            self.p2_radar_align = nn.Linear(radar_dims, self.embed_dims) if self.use_radar else None

            # 交叉注意力后的融合 FFN
            self.p2_fusion_ffn = nn.Sequential(
                nn.Linear(self.embed_dims, self.embed_dims * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(self.embed_dims * 2, self.embed_dims)
            )
            self.p2_fusion_norm1 = nn.LayerNorm(self.embed_dims)
            self.p2_fusion_norm2 = nn.LayerNorm(self.embed_dims)

        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        
        device = next(self.parameters()).device
        thetas = torch.arange(
            self.num_heads, dtype=torch.float32,
            device=device) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
                         self.num_heads, 1, 1,
                         2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1
        if self.use_lidar:
            constant_init(self.sampling_offsets, 0.)
            self.sampling_offsets.bias.data = grid_init.view(-1)
            constant_init(self.attention_weights, val=0., bias=0.)
            xavier_init(self.value_proj, distribution='uniform', bias=0.)
            xavier_init(self.output_proj, distribution='uniform', bias=0.)
        if self.use_camera:
            constant_init(self.img_attention_weights, val=0., bias=0.)
            xavier_init(self.img_output_proj, distribution='uniform', bias=0.)
        if self.use_radar:
            constant_init(self.rad_sampling_offsets, 0.)
            self.rad_sampling_offsets.bias.data = grid_init[:, 0].reshape(-1)
            constant_init(self.rad_attention_weights, val=0., bias=0.)
            xavier_init(self.rad_value_proj, distribution='uniform', bias=0.)
            xavier_init(self.rad_output_proj, distribution='uniform', bias=0.)
        if self.use_text:
            xavier_init(self.text_key_proj, distribution='uniform', bias=0.)
            xavier_init(self.text_value_proj, distribution='uniform', bias=0.)
            xavier_init(self.text_query_proj, distribution='uniform', bias=0.)
            xavier_init(self.text_output_proj, distribution='uniform', bias=0.)

        # two_phase_text_guided 初始化
        if self.fusion_mechanism == 'two_phase_text_guided':
            if self.use_lidar and self.p1_text_proj_lidar is not None:
                xavier_init(self.p1_text_proj_lidar, distribution='uniform', bias=0.)
            if self.use_camera and self.p1_text_proj_img is not None:
                xavier_init(self.p1_text_proj_img, distribution='uniform', bias=0.)
            if self.use_radar and self.p1_text_proj_radar is not None:
                xavier_init(self.p1_text_proj_radar, distribution='uniform', bias=0.)
            if self.use_radar and self.p2_radar_align is not None:
                xavier_init(self.p2_radar_align, distribution='uniform', bias=0.)
        self._is_init = True

    
    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                pts_feats=None,
                img_feats=None,
                rad_feats=None,
                rad_key_padding_mask=None,
                rad_spatial_shapes=None,
                rad_level_start_index=None,
                text_feats=None,
                text_pad_mask=None,
                **kwargs):
        """Forward Function of MultiScaleDeformAttention.
        Args:
            query (torch.Tensor): Query of Transformer with shape
                (num_query, bs, embed_dims).
            key (torch.Tensor): The key tensor with shape
                `(num_key, bs, embed_dims)`.
            value (torch.Tensor): The value tensor with shape
                `(num_key, bs, embed_dims)`.
            identity (torch.Tensor): The tensor used for addition, with the
                same shape as `query`. Default None. If None,
                `query` will be used.
            query_pos (torch.Tensor): The positional encoding for `query`.
                Default: None.
            key_padding_mask (torch.Tensor): ByteTensor for `query`, with
                shape [bs, num_key].
            reference_points (torch.Tensor):  The normalized reference
                points with shape (bs, num_query, num_levels, 2),
                all elements is range in [0, 1], top-left (0,0),
                bottom-right (1, 1), including padding area.
                or (N, Length_{query}, num_levels, 4), add
                additional two dimensions is (w, h) to
                form reference boxes.
            spatial_shapes (torch.Tensor): Spatial shape of features in
                different levels. With shape (num_levels, 2),
                last dimension represents (h, w).
            level_start_index (torch.Tensor): The start index of each level.
                A tensor has shape ``(num_levels, )`` and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            text_feats (torch.Tensor, optional): Token-level embeddings from ALBERT.
            text_pad_mask (torch.Tensor, optional): Padding mask aligned with ``text_feats``.
        Returns:
            torch.Tensor: forwarded results with shape
            [num_query, bs, embed_dims].
        """
        if value is None:
            value = query
        if identity is None:
            identity = query
        if query_pos is not None:
            query = query + query_pos
        if not self.batch_first:
            # change to (bs, num_query ,embed_dims)
            query = query.permute(1, 0, 2)
            value = value.permute(1, 0, 2)

        bs, num_query, _ = query.shape
        if self._capture_fusion_weights and reference_points is not None:
            self._fusion_weight_cache['ref_pts'].append(reference_points.detach().cpu())
        pts_output = None
        img_output = None
        radar_output = None
        text_output = None
        
        # 为two_phase_text_guided准备文本全局上下文和各模态投影
        text_global_for_p1 = None
        text_proj_lidar_for_p1 = None
        text_proj_img_for_p1 = None
        text_proj_radar_for_p1 = None
        if self.fusion_mechanism == 'two_phase_text_guided' and self.use_text and text_feats is not None:
            # 计算文本输出以获取全局上下文
            value_text = self.text_value_proj(text_feats)
            key_text = self.text_key_proj(text_feats)
            query_text = self.text_query_proj(query)
            attn_scores = torch.matmul(
                query_text, key_text.transpose(-1, -2)) / math.sqrt(self.embed_dims)
            if text_pad_mask is not None:
                mask = text_pad_mask.unsqueeze(1).expand(-1, num_query, -1)
                attn_scores = attn_scores.masked_fill(mask, float('-inf'))
            attn_weights = attn_scores.softmax(-1)
            text_context = torch.matmul(attn_weights, value_text)
            text_output_temp = self.text_output_proj(text_context)
            assert torch.isfinite(text_output_temp).all(), 'Text attention output contains NaN/Inf'

            text_global_for_p1 = self.p1_text_global_proj(text_output_temp.mean(dim=1))
            text_proj_lidar_for_p1 = self.p1_text_proj_lidar(text_global_for_p1) if self.p1_text_proj_lidar is not None else None
            text_proj_img_for_p1 = self.p1_text_proj_img(text_global_for_p1) if self.p1_text_proj_img is not None else None
            text_proj_radar_for_p1 = self.p1_text_proj_radar(text_global_for_p1) if self.p1_text_proj_radar is not None else None
        elif self.fusion_mechanism == 'two_phase_text_guided':
            text_global_for_p1 = torch.zeros(bs, self.embed_dims, device=query.device, dtype=query.dtype)
            text_proj_lidar_for_p1 = None
            text_proj_img_for_p1 = None
            text_proj_radar_for_p1 = None

        if self.use_lidar and pts_feats is not None:
            value = pts_feats
            bs, num_value, _ = value.shape

            assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

            value = self.value_proj(value)
            if key_padding_mask is not None:
                value = value.masked_fill(key_padding_mask[..., None], 0.0)
            value = value.view(bs, num_value, self.num_heads, -1)
            sampling_offsets = self.sampling_offsets(query).view(
                bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
            attention_weights = self.attention_weights(query).view(
                bs, num_query, self.num_heads, self.num_levels * self.num_points)
            
            # Phase 1: 在LiDAR采样权重计算中应用文本调制（采样过程中）
            if self.fusion_mechanism == 'two_phase_text_guided' and text_proj_lidar_for_p1 is not None:
                lidar_text_dot = torch.sum(query * text_proj_lidar_for_p1.unsqueeze(1), dim=-1)  # [B, num_query]
                lidar_text_scale = torch.sigmoid(lidar_text_dot * self.p1_temp_lidar)  # [B, num_query]
                if self._capture_fusion_weights:
                    self._fusion_weight_cache['text_scale_lidar'].append(lidar_text_scale.detach().cpu())
                # 正确扩展维度以匹配 attention_weights [B, Nq, H, L*P]
                lidar_text_scale_expanded = lidar_text_scale.view(bs, num_query, 1, 1)
                attention_weights = attention_weights * lidar_text_scale_expanded
            
            # attention_weights = attention_weights.softmax(-1)  # 原始逻辑（保留注释）
            # td+稀疏交叉注意力融合：若启用，则在 level*points 维度做 Top-K 稀疏化
            if self.fusion_mechanism == 'sparse_cross' and self.lidar_sparse_k > 0:
                # 先 softmax 得到概率，再做 Top-K 保留并重归一
                attn = attention_weights.softmax(-1)
                k = min(self.lidar_sparse_k, attn.size(-1))
                topk_vals, topk_idx = torch.topk(attn, k, dim=-1)
                mask = torch.zeros_like(attn)
                mask.scatter_(-1, topk_idx, 1.0)
                attn = attn * mask
                denom = attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                attention_weights = attn / denom
            else:
                attention_weights = attention_weights.softmax(-1)

            attention_weights = attention_weights.view(bs, num_query,
                                                    self.num_heads,
                                                    self.num_levels,
                                                    self.num_points)
            ref_points = reference_points.unsqueeze(2).expand(-1, -1, self.num_levels, -1)
            # ref_points = reference_points
            ref_points = ref_points[..., :2]
            if ref_points.shape[-1] == 2:
                offset_normalizer = torch.stack(
                    [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
                sampling_locations = ref_points[:, :, None, :, None, :] \
                    + sampling_offsets \
                    / offset_normalizer[None, None, None, :, None, :]
            else:
                raise ValueError(
                    f'Last dim of reference_points must be'
                    f' 2, but get {reference_points.shape[-1]} instead.')
            if ((IS_CUDA_AVAILABLE and value.is_cuda)
                    or (IS_MLU_AVAILABLE and value.is_mlu)):
                output = MultiScaleDeformableAttnFunction.apply(
                    value, spatial_shapes, level_start_index, sampling_locations,
                    attention_weights, self.im2col_step)
            else:
                output = multi_scale_deformable_attn_pytorch(
                    value, spatial_shapes, sampling_locations, attention_weights)

            pts_output = self.output_proj(output)
            assert torch.isfinite(pts_output).all(), 'LiDAR attention output contains NaN/Inf'  # final inspection

        if self.use_camera and img_feats is not None:
            # (B, 1, num_query, num_cams, num_points, num_levels)
            img_attention_weights = self.img_attention_weights(query).view(
                bs, 1, num_query, self.num_cams, 1, self.num_levels)

            # Phase 1: 在图像采样权重计算中应用文本调制（采样过程中）
            if self.fusion_mechanism == 'two_phase_text_guided' and text_proj_img_for_p1 is not None:
                img_text_dot = torch.sum(query * text_proj_img_for_p1.unsqueeze(1), dim=-1)  # [B, num_query]
                img_text_scale = torch.sigmoid(img_text_dot * self.p1_temp_img)  # [B, num_query]
                if self._capture_fusion_weights:
                    self._fusion_weight_cache['text_scale_img'].append(img_text_scale.detach().cpu())
                # 正确扩展维度以匹配 img_attention_weights [B, 1, Nq, Cams, 1, Levels]
                img_text_scale_expanded = img_text_scale.view(bs, 1, num_query, 1, 1, 1)
                img_attention_weights = img_attention_weights * img_text_scale_expanded
            
            # reference_points: (bs, num_query, 3)
            # output (B, C, num_query, num_cam, num_points, len(lvl_feats))
            reference_points_3d, img_output, mask = feature_sampling(
                img_feats, reference_points, self.pc_range, kwargs['img_metas'])
            img_output = torch.nan_to_num(img_output)
            mask = torch.nan_to_num(mask)

            # img_attention_weights = self.weight_dropout(img_attention_weights.sigmoid()) * mask  # 原始逻辑（保留注释）
            # td+稀疏交叉注意力融合：在 cam*level 维度做 Top-K 稀疏化
            img_attention_scores = self.weight_dropout(img_attention_weights.sigmoid()) * mask  # [B,1,Nq,Cam,1,Level]
            if self.fusion_mechanism == 'sparse_cross' and self.img_sparse_k > 0:
                B1, one, NQ, NC, one2, NL = img_attention_scores.shape
                scores_flat = img_attention_scores.view(B1, one, NQ, NC * NL)
                k = min(self.img_sparse_k, scores_flat.size(-1))
                topk_vals, topk_idx = torch.topk(scores_flat, k, dim=-1)
                sparse_mask = torch.zeros_like(scores_flat)
                sparse_mask.scatter_(-1, topk_idx, 1.0)
                scores_flat = scores_flat * sparse_mask
                denom = scores_flat.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                scores_flat = scores_flat / denom
                img_attention_scores = scores_flat.view(B1, one, NQ, NC, one2, NL)
            img_output = img_output * img_attention_scores
            # output (B, emb_dims, num_query)
            img_output = img_output.sum(-1).sum(-1).sum(-1)
            # output (num_query, B, emb_dims)
            img_output = img_output.permute(0, 2, 1)

            img_output = self.img_output_proj(img_output)
            assert torch.isfinite(img_output).all(), 'Image attention output contains NaN/Inf'  # final inspection

        if self.use_radar and rad_feats is not None:
            value = rad_feats
            bs, num_value, _ = value.shape

            assert (rad_spatial_shapes[:, 0] * rad_spatial_shapes[:, 1]).sum() == num_value

            value = self.rad_value_proj(value)
            if rad_key_padding_mask is not None:
                value = value.masked_fill(rad_key_padding_mask[..., None], 0.0)
            value = value.view(bs, num_value, self.num_heads, -1)

            sampling_offsets = self.rad_sampling_offsets(query).view(
                bs, num_query, self.num_heads, 1, self.num_points, 2)
            attention_weights = self.rad_attention_weights(query).view(
                bs, num_query, self.num_heads, self.num_points)
            
            # Phase 1: 在Radar采样权重计算中应用文本调制（采样过程中）
            if self.fusion_mechanism == 'two_phase_text_guided' and text_global_for_p1 is not None:
                text_proj_radar_for_p1 = self.p1_text_proj_radar(text_global_for_p1) if self.p1_text_proj_radar is not None else None
                if text_proj_radar_for_p1 is not None:
                    radar_text_dot = torch.sum(query * text_proj_radar_for_p1.unsqueeze(1), dim=-1)  # [B, num_query]
                    radar_text_scale = torch.sigmoid(radar_text_dot * self.p1_temp_radar)  # [B, num_query]
                    if self._capture_fusion_weights:
                        self._fusion_weight_cache['text_scale_radar'].append(radar_text_scale.detach().cpu())
                    # 正确扩展维度以匹配 attention_weights [B, Nq, H, P]
                    radar_text_scale_expanded = radar_text_scale.view(bs, num_query, 1, 1)
                    attention_weights = attention_weights * radar_text_scale_expanded

            # attention_weights = attention_weights.softmax(-1)  # 原始逻辑（保留注释）
            # td+稀疏交叉注意力融合：在 points 维度做 Top-K 稀疏化
            if self.fusion_mechanism == 'sparse_cross' and self.radar_sparse_k > 0:
                attn = attention_weights.softmax(-1)
                k = min(self.radar_sparse_k, attn.size(-1))
                topk_vals, topk_idx = torch.topk(attn, k, dim=-1)
                mask = torch.zeros_like(attn)
                mask.scatter_(-1, topk_idx, 1.0)
                attn = attn * mask
                denom = attn.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                attention_weights = attn / denom
            else:
                attention_weights = attention_weights.softmax(-1)

            attention_weights = attention_weights.view(bs, num_query,
                                                    self.num_heads,
                                                    1,
                                                    self.num_points)
            ref_points = reference_points.unsqueeze(2).expand(-1, -1, 1, -1)
            # ref_points = reference_points
            ref_points = ref_points[..., :2]
            if ref_points.shape[-1] == 2:
                offset_normalizer = torch.stack(
                    [rad_spatial_shapes[..., 1], rad_spatial_shapes[..., 0]], -1)
                sampling_locations = ref_points[:, :, None, :, None, :] \
                    + sampling_offsets \
                    / offset_normalizer[None, None, None, :, None, :]
            else:
                raise ValueError(
                    f'Last dim of reference_points must be'
                    f' 2, but get {reference_points.shape[-1]} instead.')
            if ((IS_CUDA_AVAILABLE and value.is_cuda)
                    or (IS_MLU_AVAILABLE and value.is_mlu)):
                output = MultiScaleDeformableAttnFunction.apply(
                    value, rad_spatial_shapes, rad_level_start_index, sampling_locations,
                    attention_weights, self.im2col_step)
            else:
                output = multi_scale_deformable_attn_pytorch(
                    value, rad_spatial_shapes, sampling_locations, attention_weights)

            radar_output = self.rad_output_proj(output)
            assert torch.isfinite(radar_output).all(), 'Radar attention output contains NaN/Inf'  # final inspection
        
        # 以下分支改为“仅在对应模态特征存在时才组合”，避免雷达-only 等场景引用未赋值变量
        if self.use_text and text_feats is not None:
            if self.fusion_mechanism != 'two_phase_text_guided':
                # 非two_phase模式下的文本处理
                value_text = self.text_value_proj(text_feats)
                key_text = self.text_key_proj(text_feats)
                query_text = self.text_query_proj(query)
                attn_scores = torch.matmul(
                    query_text, key_text.transpose(-1, -2)) / math.sqrt(self.embed_dims)
                if text_pad_mask is not None:
                    mask = text_pad_mask.unsqueeze(1).expand(-1, num_query, -1)
                    attn_scores = attn_scores.masked_fill(mask, float('-inf'))
                attn_weights = attn_scores.softmax(-1)
                text_context = torch.matmul(attn_weights, value_text)
                text_output = self.text_output_proj(text_context)
                assert torch.isfinite(text_output).all(), 'Text attention output contains NaN/Inf'  # final inspection
                # 语义融合监控：第一条 prompt 若存在，若文本输出近似为零则给出告警
                if bs > 0:
                    try:
                        if text_output[0].abs().sum() == 0:
                            import warnings
                            warnings.warn('Text contribution appears zero for the first prompt; continuing.')
                    except Exception:
                        pass
            else:
                # two_phase模式下，text_output已经在前面计算过了（text_output_temp）
                text_output = text_output_temp

        # 原始融合逻辑（保留注释，不删除）
        # outputs_to_fuse = [
        #     feat for feat in [img_output, pts_output, radar_output, text_output]
        #     if feat is not None
        # ]
        # required_count = int(self.use_camera) + int(self.use_lidar) + int(self.use_radar) + int(self.use_text)
        # assert len(outputs_to_fuse) == required_count, 'Some enabled modalities did not contribute to fusion'  # final inspection
        # if len(outputs_to_fuse) == 0:
        #     raise ValueError('No modality features available for FUTR3DAttention forward.')
        # if len(outputs_to_fuse) == 1:
        #     output = outputs_to_fuse[0]
        # else:
        #     output = torch.cat(outputs_to_fuse, dim=2)
        #     output = self.modality_fusion_layer(output)

        # td+融合策略选择：original / dynamic_gated / sparse_cross / adaptive
        feats_map = {}
        if self.use_camera and img_output is not None:
            feats_map['cam'] = img_output  # [B, Nq, C]
        if self.use_lidar and pts_output is not None:
            feats_map['lidar'] = pts_output  # [B, Nq, C]
        if self.use_radar and radar_output is not None:
            # 对齐到 embed_dims 以便后续统一操作（在所有融合机制中都需要，特别是two_phase_text_guided）
            if hasattr(self, 'rad2embed') and self.rad2embed is not None:
                radar_feat = self.rad2embed(radar_output)
            else:
                radar_feat = radar_output
            feats_map['radar'] = radar_feat  # [B, Nq, C]
        if self.use_text and text_output is not None:
            feats_map['text'] = text_output  # [B, Nq, C]

        # 基础检查
        required_count = int(self.use_camera) + int(self.use_lidar) + int(self.use_radar) + int(self.use_text)
        assert len(feats_map) == required_count, 'Some enabled modalities did not contribute to fusion'
        if len(feats_map) == 0:
            raise ValueError('No modality features available for FUTR3DAttention forward.')

        # 捕获 feats_map(各传感器采样特征)与 text_kv,用于文本敏感度(p2_final_cross_attn)诊断
        if self._capture_fusion_weights:
            self._fusion_weight_cache.setdefault('feats_map', []).append(
                {k: v.detach().cpu() for k, v in feats_map.items() if k != 'text'})
            if text_output is not None:
                self._fusion_weight_cache.setdefault('text_kv', []).append(text_output.detach().cpu())

        # 计算输出
        if self.fusion_mechanism == 'original':
            # 复刻原始逻辑：按顺序拼接 cam/lidar/radar/text → 过 MLP 融合
            outputs_to_fuse = []
            for key in ['cam', 'lidar', 'radar', 'text']:
                if key in feats_map:
                    outputs_to_fuse.append(feats_map[key])
            if len(outputs_to_fuse) == 1:
                output = outputs_to_fuse[0]
            else:
                output = torch.cat(outputs_to_fuse, dim=2)
                output = self.modality_fusion_layer(output)

        elif self.fusion_mechanism == 'dynamic_gated':
            # td+动态门控融合：全局门 × 局部门 → softmax → 按模态加权求和
            B, NQ, C = next(iter(feats_map.values())).shape
            # 全局门：基于文本输出（若不存在文本，则用零向量避免中断）
            if 'text' in feats_map:
                text_global = feats_map['text'].mean(dim=1)  # [B, C]
            else:
                text_global = torch.zeros(B, C, device=query.device, dtype=query.dtype)
            global_logits = self.dg_text_to_gate(text_global)  # [B, 3]
            global_gates = torch.softmax(global_logits, dim=-1)  # [B, 3]

            # 局部门：对每个 query 位置产生模态打分
            scores = []
            order = []
            if 'cam' in feats_map:
                scores.append(self.dg_gate_img(feats_map['cam']))  # [B,NQ,1]
                order.append('cam')
            if 'lidar' in feats_map:
                scores.append(self.dg_gate_lidar(feats_map['lidar']))
                order.append('lidar')
            if 'radar' in feats_map:
                scores.append(self.dg_gate_radar(feats_map['radar']))
                order.append('radar')
            spatial_scores = torch.cat(scores, dim=-1)  # [B,NQ,M]
            # 组合：乘性融合并归一到每个 query 的模态维上
            # 将 global_gates 对齐到已有模态顺序
            # global_gates 是按 [cam,lidar,radar] 假定顺序；若缺某模态需对齐截取
            idx_map = {'cam': 0, 'lidar': 1, 'radar': 2}
            select_idx = [idx_map[k] for k in order]
            global_sel = global_gates[:, select_idx]  # [B,M]
            combined = torch.softmax(spatial_scores, dim=-1) * global_sel.unsqueeze(1)  # [B,NQ,M]
            gates = combined / combined.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if self._capture_fusion_weights:
                self._fusion_weight_cache['gates'].append(gates.detach().cpu())
                self._fusion_weight_cache['global_gates'].append(global_sel.detach().cpu())
                self._fusion_weight_cache['order'] = order
            # 加权求和
            fused = 0
            for i, k in enumerate(order):
                fused = fused + gates[..., i:i+1] * feats_map[k]
            output = fused  # [B,NQ,C]

        elif self.fusion_mechanism == 'sparse_cross':
            # td+稀疏交叉注意力融合：前面各分支已进行 Top-K 稀疏化；此处沿用原始 concat+MLP 融合
            outputs_to_fuse = []
            for key in ['cam', 'lidar', 'radar', 'text']:
                if key in feats_map:
                    outputs_to_fuse.append(feats_map[key])
            if len(outputs_to_fuse) == 1:
                output = outputs_to_fuse[0]
            else:
                output = torch.cat(outputs_to_fuse, dim=2)
                output = self.modality_fusion_layer(output)

        elif self.fusion_mechanism == 'adaptive':
            # td+自适应融合：文本与（动态门控或原始）注意输出做可学习加权 + 残差 + FFN
            # 先得到 attended（默认用 dynamic_gated，如缺文本或门控层，则退回 original 融合）
            if 'text' in feats_map:
                text_feat = feats_map['text']
            else:
                text_feat = torch.zeros_like(next(iter(feats_map.values())))

            # 复用 dynamic_gated 产出 attended
            if ('cam' in feats_map) or ('lidar' in feats_map) or ('radar' in feats_map):
                # 使用上面 dynamic_gated 的一段（不重复写门控）
                B, NQ, C = next(iter(feats_map.values())).shape
                if 'text' in feats_map:
                    text_global = feats_map['text'].mean(dim=1)
                else:
                    text_global = torch.zeros(B, C, device=query.device, dtype=query.dtype)
                global_logits = self.dg_text_to_gate(text_global)
                global_gates = torch.softmax(global_logits, dim=-1)
                scores = []
                order = []
                if 'cam' in feats_map:
                    scores.append(self.dg_gate_img(feats_map['cam']))
                    order.append('cam')
                if 'lidar' in feats_map:
                    scores.append(self.dg_gate_lidar(feats_map['lidar']))
                    order.append('lidar')
                if 'radar' in feats_map:
                    scores.append(self.dg_gate_radar(feats_map['radar']))
                    order.append('radar')
                spatial_scores = torch.cat(scores, dim=-1)
                idx_map = {'cam': 0, 'lidar': 1, 'radar': 2}
                select_idx = [idx_map[k] for k in order]
                global_sel = global_gates[:, select_idx]
                combined = torch.softmax(spatial_scores, dim=-1) * global_sel.unsqueeze(1)
                gates = combined / combined.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                if self._capture_fusion_weights:
                    self._fusion_weight_cache['gates'].append(gates.detach().cpu())
                    self._fusion_weight_cache['global_gates'].append(global_sel.detach().cpu())
                    self._fusion_weight_cache['global_logits'].append(global_logits.detach().cpu())
                    self._fusion_weight_cache['spatial_scores'].append(spatial_scores.detach().cpu())
                    self._fusion_weight_cache['order'] = order
                attended = 0
                for i, k in enumerate(order):
                    attended = attended + gates[..., i:i+1] * feats_map[k]
            else:
                attended = torch.zeros_like(text_feat)

            # 自适应融合
            w = torch.softmax(self.af_fusion_weights, dim=0)  # [2]
            fused0 = w[0] * text_feat + w[1] * attended
            fused0 = self.af_norm1(fused0 + attended)
            ff = self.af_ffn(fused0)
            output = self.af_norm2(fused0 + ff)

        elif self.fusion_mechanism == 'two_phase_text_guided':
            # ========== Two-Phase Text-Guided Fusion ==========
            # Phase 1: 文本-传感器点积粗糙锚定（已在采样过程中完成）
            #          在各传感器采样权重计算时，将文本特征与query做点积，
            #          产生空间注意力调制，粗略锁定目标所在区域
            # Phase 2: 软门控交叉注意力融合
            #          文本特征与多传感器特征做跨模态交叉注意力，
            #          通过软门控动态选择不同模态的重要程度

            # ---- 获取文本全局上下文（用于Phase 2）----
            if self.fusion_mechanism == 'two_phase_text_guided' and self.use_text and text_feats is not None:
                # 使用之前计算的text_output_temp
                text_global_for_p2 = self.p1_text_global_proj(text_output_temp.mean(dim=1))
            elif self.fusion_mechanism == 'two_phase_text_guided':
                text_global_for_p2 = torch.zeros(bs, self.embed_dims, device=query.device, dtype=query.dtype)
            else:
                text_global_for_p2 = None

            # ---- Phase 2: 软门控交叉注意力融合 ----
            # Step 2a: 软门控 - 基于文本全局上下文生成模态权重
            modality_order = [k for k in ['cam', 'lidar', 'radar'] if k in feats_map]
            if modality_order and text_global_for_p2 is not None:
                gate_logits = self.p2_modality_gates(text_global_for_p2)
                if self.phase2_topk_modalities > 0 and self.phase2_topk_modalities < len(modality_order):
                    k = self.phase2_topk_modalities
                    topk_vals, topk_idx = torch.topk(gate_logits, k, dim=-1)
                    gate_mask = torch.zeros_like(gate_logits)
                    gate_mask.scatter_(-1, topk_idx, 1.0)
                    gate_logits = gate_logits * gate_mask
                modality_gates = torch.softmax(gate_logits, dim=-1)

                if self._capture_fusion_weights:
                    self._fusion_weight_cache['modality_gates'].append(modality_gates.detach().cpu())
                    self._fusion_weight_cache['gate_logits'].append(gate_logits.detach().cpu())
                    self._fusion_weight_cache['order'] = modality_order

                # Step 2b: 按门控权重融合各模态特征（这些特征已经在Phase 1中被调制过了）
                fused_sensors = 0
                for i, modality in enumerate(modality_order):
                    gate = modality_gates[:, i:i+1].unsqueeze(1)  # [B, 1, 1]
                    fused_sensors = fused_sensors + gate * feats_map[modality]
            else:
                # 如果没有传感器模态，直接使用文本或查询
                if text_global_for_p2 is not None:
                    fused_sensors = text_global_for_p2.unsqueeze(1)
                else:
                    fused_sensors = query

            # Step 2c: 将融合后的多传感器特征与文本特征做交叉注意力
            if self.use_text and text_feats is not None:
                if self.fusion_mechanism == 'two_phase_text_guided':
                    text_kv = text_output_temp
                else:
                    text_kv = text_output
                if text_kv.dim() == 2:
                    text_kv = text_kv.unsqueeze(1)

                # 使用融合后的传感器特征作为 query，文本特征作为 key/value
                if hasattr(self, 'p2_final_cross_attn') and self.p2_final_cross_attn is not None:
                    final_out, _ = self.p2_final_cross_attn(fused_sensors, text_kv, text_kv)
                else:
                    # 如果没有专门的最终交叉注意力层，直接使用融合结果
                    final_out = fused_sensors
            else:
                final_out = fused_sensors

            # Step 2d: 融合后 FFN + 残差
            fused = self.p2_fusion_norm1(final_out)
            ff_output = self.p2_fusion_ffn(fused)
            output = self.p2_fusion_norm2(fused + ff_output)

        else:
            raise ValueError(f'Unknown fusion_mechanism: {self.fusion_mechanism}')

        # 雷达-only 等场景可能导致 output 的通道数与 embed_dims 不一致，在残差之前对齐维度
        if output.size(-1) < self.embed_dims:
            pad = output.new_zeros(output.shape[:-1] + (self.embed_dims - output.size(-1),))
            output = torch.cat((output, pad), dim=-1)
        elif output.size(-1) > self.embed_dims:
            output = output[..., :self.embed_dims]

        if not self.batch_first:
            # (num_query, bs ,embed_dims)
            output = output.permute(1, 0, 2)

        return self.dropout(output) + identity

def feature_sampling(mlvl_feats, reference_points, pc_range, img_metas):
    lidar2img = []
    for img_meta in img_metas:
        lidar2img.append(img_meta['lidar2img'])
    lidar2img = np.asarray(lidar2img)
    lidar2img = reference_points.new_tensor(lidar2img) # (B, N, 4, 4)
    # print(type(lidar2img))
    # print(img_metas[0]['img_shape'])
    if lidar2img.dim() == 3:
        lidar2img = lidar2img.unsqueeze(1)                                                  #zrx for vod
    reference_points = reference_points.clone()
    reference_points_3d = reference_points.clone()
    reference_points[..., 0:1] = reference_points[..., 0:1]*(pc_range[3] - pc_range[0]) + pc_range[0]
    reference_points[..., 1:2] = reference_points[..., 1:2]*(pc_range[4] - pc_range[1]) + pc_range[1]
    reference_points[..., 2:3] = reference_points[..., 2:3]*(pc_range[5] - pc_range[2]) + pc_range[2]
    # reference_points (B, num_queries, 4)
    reference_points = torch.cat((reference_points, torch.ones_like(reference_points[..., :1])), -1)
    B, num_query = reference_points.size()[:2]
    num_cam = lidar2img.size(1) #zrx
    # num_cam = 1 #zrx
    reference_points = reference_points.view(B, 1, num_query, 4).repeat(1, num_cam, 1, 1).unsqueeze(-1)
    lidar2img = lidar2img.view(B, num_cam, 1, 4, 4).repeat(1, 1, num_query, 1, 1)
    reference_points_cam = torch.matmul(lidar2img, reference_points).squeeze(-1)
    eps = 1e-5
    mask = (reference_points_cam[..., 2:3] > eps)
    reference_points_cam = reference_points_cam[..., 0:2] / torch.maximum(
        reference_points_cam[..., 2:3], torch.ones_like(reference_points_cam[..., 2:3])*eps)
    # reference_points_cam[..., 0] /= img_metas[0]['img_shape'][0][1]
    # reference_points_cam[..., 1] /= img_metas[0]['img_shape'][0][0]
    reference_points_cam[..., 0] /= img_metas[0]['img_shape'][1] #zrx for vod - single img instead of multiview images
    reference_points_cam[..., 1] /= img_metas[0]['img_shape'][0]
    reference_points_cam = (reference_points_cam - 0.5) * 2
    mask = (mask & (reference_points_cam[..., 0:1] > -1.0) 
                 & (reference_points_cam[..., 0:1] < 1.0) 
                 & (reference_points_cam[..., 1:2] > -1.0) 
                 & (reference_points_cam[..., 1:2] < 1.0))
    mask = mask.view(B, num_cam, 1, num_query, 1, 1).permute(0, 2, 3, 1, 4, 5)
    mask = torch.nan_to_num(mask)
    sampled_feats = []
    for lvl, feat in enumerate(mlvl_feats):
        B, N, C, H, W = feat.size()
        feat = feat.view(B*N, C, H, W)
        reference_points_cam_lvl = reference_points_cam.view(B*N, num_query, 1, 2)
        sampled_feat = F.grid_sample(feat, reference_points_cam_lvl)
        sampled_feat = sampled_feat.view(B, N, C, num_query, 1).permute(0, 2, 3, 1, 4)
        sampled_feats.append(sampled_feat)
    sampled_feats = torch.stack(sampled_feats, -1)
    sampled_feats = sampled_feats.view(B, C, num_query, num_cam,  1, len(mlvl_feats))
    return reference_points_3d, sampled_feats, mask

