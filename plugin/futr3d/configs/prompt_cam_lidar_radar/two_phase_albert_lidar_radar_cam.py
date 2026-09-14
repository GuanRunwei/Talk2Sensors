_base_ = [
    '../../../../configs/_base_/schedules/cyclic_20e.py',
    '../../../../configs/_base_/default_runtime.py'
]

plugin = 'plugin/futr3d'
albert_tokenizer_path = 'albert-base-v2'

input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=True,
    use_map=False,
    use_external=False)

class_names = [
    'Pedestrian',
    'Cyclist',
    'Car',
]
point_cloud_range = [0, -25.6, -3, 51.2, 25.6, 2]
voxel_size = [0.05, 0.05, 0.1]
radar_voxel_size = [0.2, 0.2, 0.1]

img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)

runner = dict(type='EpochBasedRunner', max_epochs=80)

center_head = dict(
    type='CenterHead',
    in_channels=sum([256, 256]),
    tasks=[
            dict(num_class=1, class_names=['Car']),
            dict(num_class=1, class_names=['Cyclist']),
            dict(num_class=1, class_names=['Pedestrian']),
        ],
    common_heads=dict(
        reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2)),
    share_conv_channel=64,
    bbox_coder=dict(
        type='CenterPointBBoxCoder',
        pc_range=point_cloud_range[:2],
        post_center_range=[0, -25.6, -3, 51.2, 25.6, 2],
        max_num=500,
        score_threshold=0.1,
        out_size_factor=8,
        voxel_size=voxel_size[:2],
        code_size=7),
    separate_head=dict(
        type='SeparateHead', init_bias=-2.19, final_kernel=3),
    loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
    loss_bbox=dict(type='L1Loss', reduction='mean', loss_weight=0.25),
    norm_bbox=True)

model = dict(
    type='FUTR3D',
    use_lidar=True,
    use_camera=True,
    use_radar=True,
    use_text=True,
    use_grid_mask=True,
    freeze_backbone=True,
    img_backbone=dict(
        type='ResNet',
        depth=101,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='caffe',
        dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False),
        stage_with_dcn=(False, False, True, True)),
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_output',
        num_outs=4,
        relu_before_extra_convs=True),
    radar_voxel_layer=dict(
        max_num_points=10,
        voxel_size=radar_voxel_size,
        max_voxels=(90000, 120000),
        point_cloud_range=point_cloud_range),
    radar_voxel_encoder=dict(
        type='RadarFeatureNet',
        in_channels=7,
        feat_channels=[32, 64],
        with_distance=False,
        point_cloud_range=point_cloud_range,
        voxel_size=radar_voxel_size,
        norm_cfg=dict(
            type='BN1d',
            eps=1.0e-3,
            momentum=0.01)
    ),
    radar_middle_encoder=dict(
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[256, 256],
    ),
    text_backbone=dict(
        type='AlbertTextEncoder',
        pretrained_path=albert_tokenizer_path,
        freeze=True),
    pts_voxel_layer=dict(
        max_num_points=10,
        voxel_size=voxel_size,
        max_voxels=(120000, 160000),
        point_cloud_range=point_cloud_range),
    pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=5),
    pts_middle_encoder=dict(
        type='SparseEncoder',
        in_channels=4,
        sparse_shape=[51, 1024, 1024],
        output_channels=128,
        order=('conv', 'norm', 'act'),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128), (128,
                                                                      128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, [0, 1, 1]), (0, 0)),
        block_type='basicblock'),
    pts_backbone=dict(
        type='SECOND',
        in_channels=256,
        out_channels=[128, 256],
        layer_nums=[5, 5],
        layer_strides=[1, 2],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    pts_neck=dict(
        type='FPN',
        norm_cfg=dict(type='BN2d', eps=1e-3, momentum=0.01),
        act_cfg=dict(type='ReLU', inplace=False),
        in_channels=[128, 256],
        out_channels=256,
        start_level=0,
        add_extra_convs=True,
        num_outs=4,
        relu_before_extra_convs=True,
        ),
    pts_bbox_head=dict(
        type='FUTR3DHead',
        use_dab=True,
        anchor_size=3,
        num_query=900,
        num_classes=10,
        in_channels=256,
        pc_range=point_cloud_range,
        sync_cls_avg_factor=True,
        with_box_refine=True,
        as_two_stage=False,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        transformer=dict(
            type='FUTR3DTransformer',
            use_dab=True,
            decoder=dict(
                type='FUTR3DTransformerDecoder',
                num_layers=6,
                use_dab=True,
                anchor_size=3,
                return_intermediate=True,
                transformerlayers=dict(
                    type='DetrTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='FUTR3DAttention',
                            fusion_mechanism='two_phase_text_guided',
                            phase1_hidden_dim=128,
                            phase2_cross_heads=8,
                            phase2_topk_modalities=0,
                            use_lidar=True,
                            use_camera=True,
                            use_radar=True,
                            use_text=True,
                            pc_range=point_cloud_range,
                            embed_dims=256,
                            text_dim=768)
                    ],
                    feedforward_channels=1024,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')))),
        positional_encoding=dict(
            type='SinePositionalEncoding',
            num_feats=128,
            normalize=True,
            offset=-0.5),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0)),
    train_cfg=dict(pts=dict(
        point_cloud_range=point_cloud_range,
        pc_range=point_cloud_range,
        grid_size=[1024, 1024, 50],
        voxel_size=voxel_size,
        out_size_factor=8,
        dense_reg=1,
        gaussian_overlap=0.1,
        max_objs=500,
        min_radius=2,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            iou_cost=dict(type='IoUCost', weight=0)))),
    test_cfg=dict(pts=dict(
        pc_range=point_cloud_range[:2],
        post_center_limit_range=[0, -25.6, -3, 51.2, 25.6, 2],
        max_per_img=500,
        max_pool_nms=False,
        min_radius=[4, 0.85, 0.175],
        out_size_factor=8,
        voxel_size=voxel_size[:2],
        nms_type='circle',
        pre_max_size=1000,
        post_max_size=83,
        nms_thr=0.2,
        max_num=300,
        score_threshold=0.1,
        post_center_range=[0, -25.6, -3, 51.2, 25.6, 2],
    )))

data_root = 'data/vod/lidar/'
data_root_radar = 'data/vod/radar/'
dataset_type = 'Talk2SensorDataset'
file_client_args = dict(backend='disk')

train_pipeline = [
    dict(
        coord_type='LIDAR',
        load_dim=4,
        load_dim_radar=7,
        type='LoadLidarRadarPointsFromFile',
        use_dim=4,
        use_dim_radar=7),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='LoadImageFromFile'),
    dict(flip_ratio_bev_horizontal=0.5, type='RandomFlip3D'),
    dict(
        point_cloud_range=point_cloud_range,
        type='PointsRangeFilter'),
    dict(
        point_cloud_range=point_cloud_range,
        type='ObjectRangeFilter'),
    dict(type='PointShuffle'),
    dict(
        type='TokenizePrompt',
        tokenizer_path=albert_tokenizer_path,
        max_length=30),
    dict(
        type='DefaultFormatBundle3D',
        class_names=class_names,),
    dict(
        keys=['points', 'gt_labels_3d','gt_bboxes_3d', 'img', 'radar_points', 'prompt'],
        type='Collect3D'),
]

test_pipeline = [
    dict(
        coord_type='LIDAR',
        load_dim=4,
        load_dim_radar=7,
        type='LoadLidarRadarPointsFromFile',
        use_dim=4,
        use_dim_radar=7),
    dict(type='LoadImageFromFile'),
    dict(
        type='TokenizePrompt',
        tokenizer_path=albert_tokenizer_path,
        max_length=30),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1., 1.],
                translation_std=[0, 0, 0]),
            dict(type='RandomFlip3D'),
            dict(
                type='PointsRangeFilter', point_cloud_range=point_cloud_range),
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['points', 'img', 'radar_points', 'prompt'])
        ])
]

eval_pipeline = [
    dict(
        coord_type='LIDAR',
        load_dim_radar=7,
        load_dim=4,
        type='LoadLidarRadarPointsFromFile',
        use_dim=4,
        use_dim_radar=7),
    dict(type='LoadImageFromFile'),
    dict(
        type='DefaultFormatBundle3D',
        class_names=class_names,
        with_label=False),
    dict(
        type='TokenizePrompt',
        tokenizer_path=albert_tokenizer_path,
        max_length=30),
    dict(
        type='Collect3D', keys=['points', 'img', 'radar_points', 'prompt']),
]

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=8,
    train=dict(
        type='RepeatDataset',
        times=2,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            data_root_radar=data_root_radar,
            ann_file=data_root + 'kitti-prompt_infos_train.pkl',
            split='training',
            pipeline=train_pipeline,
            modality=input_modality,
            classes=class_names,
            test_mode=False,
            box_type_3d='LiDAR',
            file_client_args=file_client_args)),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        data_root_radar=data_root_radar,
        ann_file=data_root + 'kitti-prompt_infos_val.pkl',
        split='training',
        pipeline=test_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=True,
        box_type_3d='LiDAR',
        file_client_args=file_client_args),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        data_root_radar=data_root_radar,
        ann_file=data_root + 'kitti-prompt_infos_val.pkl',
        split='training',
        pipeline=test_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=True,
        box_type_3d='LiDAR',
        file_client_args=file_client_args))

evaluation = dict(interval=5)

find_unused_parameters=True

custom_hooks = [dict(type='FadeOjectSampleHook', num_last_epochs=5)]

checkpoint_config = dict(interval=5, max_keep_ckpts=16)

load_from = 'work_dirs/fused_checkpoints/fused_prompt_lidar_radar_cam.pth'
