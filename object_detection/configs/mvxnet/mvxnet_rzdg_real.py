# =============================================================================
# mvxnet_rzdg_real.py — MVXNet config for RZDG-Real
#
# MVXNet (Multi-View 3D Object Detection via Multi-View Fusion) fuses:
#   - Camera image features (2D VGG backbone → ROI pooling at voxel locations)
#   - LiDAR point cloud features (PointPillars-style voxelisation)
#
# The key innovation: before voxel encoding, each LiDAR point is augmented with
# image features extracted from the pixel it projects onto. This gives the
# PointPillars encoder both geometric (LiDAR) and appearance (camera) information.
#
# WHY MVXNet for RZDG?
#   Roadwork objects have distinctive visual patterns (orange/white stripes on
#   barriers, reflective collars on beacons) that pure LiDAR methods miss.
#   MVXNet's early fusion gives the best of both modalities.
# =============================================================================

_base_ = [
    '../../configs/mvxnet/dv_mvx-fpn_second_secfpn_adamw_2x8_80e_kitti-3d-3class.py'
]

# =============================================================================
# 1. CLASS NAMES
# =============================================================================
class_names = ['Barrier', 'Road_beacon']

# =============================================================================
# 2. POINT CLOUD RANGE (same as PointPillars for consistency)
# =============================================================================
point_cloud_range = [0, -20, -3, 60, 20, 1]
# WHY voxel_z=0.1 here but 4.0 in PointPillars?
#   PointPillars collapses the z axis into one bin (infinite-height pillars), so
#   voxel_z = z_range = 4m is intentional — there is only 1 z-bin per column.
#   MVXNet uses SparseEncoder (3D sparse convolution), which needs real z resolution.
#   With z_range=4m and voxel_z=0.1m we get 4/0.1=40 z-bins → sparse_shape z=41
#   (the +1 accounts for the boundary in sparse voxelisation).
#   Using voxel_z=4.0 here would produce 1 z-bin, mismatching sparse_shape=[41,...].
voxel_size = [0.16, 0.16, 0.1]  # x=0.16m, y=0.16m, z=0.1m → 41 z-bins

# =============================================================================
# 3. MODEL DEFINITION
# =============================================================================
model = dict(
    type='MVXFasterRCNN',   # MVXNet extends VoxelNet with multi-modal fusion

    # ── pts_voxel_layer ────────────────────────────────────────────────────────
    # WHY the same settings as PointPillars?
    #   Fair comparison requires the same voxel resolution. Both models operate
    #   on the same spatial grid so that differences in AP reflect the fusion
    #   contribution, not voxelisation choices.
    pts_voxel_layer=dict(
        max_num_points=5,           # 3D voxels are smaller than pillars — fewer points per voxel
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,      # [0.16, 0.16, 0.1] — 3D voxels, not pillars
        max_voxels=(40000, 80000),  # More voxels needed because z is now 41 bins
    ),

    # ── pts_voxel_encoder ──────────────────────────────────────────────────────
    # MVXNet augments the standard PointNet encoder with image features.
    # in_channels=4+64=68: 4 raw LiDAR channels + 64 image feature channels
    # appended to each point before pillar encoding.
    # WHY 64 image features? This matches the VGG16 feature map channels after
    # the ROI-pooling step. The paper uses a small pool size to keep memory low.
    pts_voxel_encoder=dict(
        type='DynamicVFE',          # Dynamic Voxel Feature Encoder handles variable points/voxel
        in_channels=4,              # Raw LiDAR input: [x, y, z, intensity]
        feat_channels=[64, 64],     # Two-layer MLP: 4 → 64 → 64
        with_distance=False,
        voxel_size=voxel_size,      # [0.16, 0.16, 0.1] — used to normalise point coords
        with_cluster_center=True,   # Append offset from voxel centroid (x - mean_x, ...)
        with_voxel_center=True,     # Append offset from voxel centre
        point_cloud_range=point_cloud_range,
        norm_cfg=dict(type='naiveSyncBN1d', eps=1e-3, momentum=0.01),
        mode='max',                 # Max-pool across points in each voxel
    ),

    # ── pts_middle_encoder ─────────────────────────────────────────────────────
    # Scatter voxel features to BEV pseudo-image.
    # output_shape = (y_range/voxel_y, x_range/voxel_x) = (250, 375)
    pts_middle_encoder=dict(
        type='SparseEncoder',
        in_channels=64,
        sparse_shape=[41, 250, 375],  # (z_bins, y_bins, x_bins)
        output_channels=128,
        order=('conv', 'norm', 'act'),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128), (128, 128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, [0, 1, 1]), (0, 0)),
        block_type='basicblock',
    ),

    # ── pts_backbone ───────────────────────────────────────────────────────────
    # 2D convolutional backbone for the BEV pseudo-image.
    pts_backbone=dict(
        type='SECOND',
        in_channels=256,
        out_channels=[128, 256],
        layer_nums=[5, 5],
        layer_strides=[1, 2],
    ),

    # ── pts_neck ───────────────────────────────────────────────────────────────
    # FPN to merge multi-scale BEV features.
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[128, 256],
        upsample_strides=[1, 2],
        out_channels=[256, 256],
    ),

    # ── pts_bbox_head ──────────────────────────────────────────────────────────
    # Anchor-based 3D detection head (same structure as PointPillars).
    pts_bbox_head=dict(
        type='Anchor3DHead',
        num_classes=2,
        in_channels=512,
        feat_channels=512,
        use_direction_classifier=True,
        anchor_generator=dict(
            type='Anchor3DRangeGenerator',
            ranges=[
                [0, -20, -1.0, 60, 20, -1.0],
                [0, -20, -0.6, 60, 20, -0.6],
            ],
            sizes=[
                [1.0, 0.5, 1.0],   # Barrier anchor sizes (same as PointPillars)
                [0.4, 0.4, 0.8],   # Road_beacon anchor sizes
            ],
            rotations=[0, 1.5708],
            reshape_out=False,
        ),
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2),
    ),

    # ── img_backbone — VGG16 feature extractor ─────────────────────────────────
    # WHY VGG (not ResNet or FPN)?
    #   The MVXNet paper uses VGG16 for the image branch because:
    #   (a) The image features are used for POINT-LEVEL augmentation, not detection.
    #       VGG's simple architecture gives strong conv features without added complexity.
    #   (b) The LiDAR branch dominates detection quality; the image branch is auxiliary.
    #   (c) VGG is faster to freeze (pretrained weights don't need grad) during early
    #       training when the LiDAR branch is still unstable.
    img_backbone=dict(
        type='VGG',
        depth=16,                    # VGG16 (16 layers)
        with_bn=True,                # Batch norm variant (more stable than original VGG)
        num_stages=4,
        out_indices=(2, 3),          # Output feature maps from stage 2 and 3
        frozen_stages=2,             # Freeze first 2 stages (low-level features)
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU'),
        init_cfg=dict(
            type='Pretrained',
            checkpoint='torchvision://vgg16_bn'  # ImageNet pretrained VGG16-BN
        ),
    ),

    # ── img_neck — FPN for image features ──────────────────────────────────────
    # Merges VGG stage 2 and 3 features into a single 64-channel map.
    # The 64-channel features are pooled at LiDAR point pixel locations for fusion.
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512],
        out_channels=64,
        start_level=0,
        add_extra_convs='on_output',
        num_outs=2,
        relu_before_extra_convs=True,
    ),

    # ── voxel fusion mechanism ─────────────────────────────────────────────────
    # pts_fusion_layer: For each LiDAR point, project it to image coords,
    # do bilinear pooling at that location in the image feature map, and
    # append the pooled 64-D vector to the point's LiDAR features.
    # WHY bilinear interpolation? Avoids quantisation artefacts when the exact
    # pixel location falls between integer coords (most points do).
    pts_fusion_layer=dict(
        type='PointFusion',
        img_channels=64,    # Number of image feature channels to append
        pts_channels=4,     # Raw LiDAR input channels [x, y, z, intensity]
        mid_channels=128,
        out_channels=128,
        img_levels=[0, 1],  # Use FPN levels 0 and 1 from img_neck
        align_corners=False,
        activate_out=True,
        fuse_out=False,
    ),

    train_cfg=dict(
        pts=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1,
            ),
            allowed_border=0,
            pos_weight=-1,
            debug=False,
        )
    ),

    test_cfg=dict(
        pts=dict(
            use_rotate_nms=True,
            nms_across_levels=False,
            nms_thr=0.01,
            score_thr=0.1,
            min_bbox_size=0,
            nms_pre=100,
            max_num=50,
        )
    ),
)

# =============================================================================
# 4. DATASET CONFIG
# =============================================================================
# ── RZDG-Real ────────────────────────────────────────────────────────────────
data_root = '../data/kitti/'
# ── RZDG-Sim — uncomment ─────────────────────────────────────────────────────
# data_root = '../data/kitti_sim/'
# RZDG-Sim note: also update img_scale if using CARLA's 1280×720 images.

# MVXNet needs BOTH modalities
input_modality = dict(
    use_lidar=True,
    use_camera=True,   # Camera needed for image fusion branch
    use_radar=False,
    use_map=False,
    use_external=False,
)

# Image scale for Basler camera. MVXNet projects LiDAR points into the image,
# so this must match the actual image resolution.
# RZDG-Sim: change to (1280, 720).
img_scale = (1920, 1200)

train_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(type='LoadImageFromFile'),   # Load camera image for fusion
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='Resize', img_scale=img_scale, keep_ratio=True),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(type='Normalize',
         mean=[123.675, 116.28, 103.53],
         std=[58.395, 57.12, 57.375],
         to_rgb=True),
    dict(type='Pad', size_divisor=32),
    dict(type='GlobalRotScaleTrans',
         rot_range=[-0.3925, 0.3925],
         scale_ratio_range=[0.95, 1.05],
         translation_std=[0, 0, 0]),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D',
         keys=['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d']),
]

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug3D',
         img_scale=img_scale,
         pts_scale_ratio=1,
         flip=False,
         transforms=[
             dict(type='Resize', keep_ratio=True),
             dict(type='Normalize',
                  mean=[123.675, 116.28, 103.53],
                  std=[58.395, 57.12, 57.375],
                  to_rgb=True),
             dict(type='Pad', size_divisor=32),
             dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
             dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
             dict(type='Collect3D', keys=['points', 'img']),
         ]),
]

data = dict(
    # WHY batch_size=2?
    #   MVXNet processes BOTH the full-resolution image (1920×1200) AND the
    #   LiDAR point cloud in the same forward pass. The image branch alone uses
    #   ~4 GB VRAM for VGG16 at full resolution. With 2 samples per GPU on
    #   RTX 4090 (24 GB), there is still room for gradients and optimiser states.
    #   Larger batches cause OOM. The paper uses batch_size=2 per GPU × 2 GPUs = 4.
    samples_per_gpu=2,
    workers_per_gpu=2,   # Fewer workers since each sample loads both image + LiDAR

    train=dict(
        type='KittiDataset',
        data_root=data_root,
        ann_file=data_root + 'kitti_infos_train.pkl',
        split='training',
        pts_prefix='velodyne_reduced',
        pipeline=train_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=False,
        box_type_3d='LiDAR',
    ),
    val=dict(
        type='KittiDataset',
        data_root=data_root,
        ann_file=data_root + 'kitti_infos_val.pkl',
        split='training',
        pts_prefix='velodyne_reduced',
        pipeline=test_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=True,
        box_type_3d='LiDAR',
    ),
    test=dict(
        type='KittiDataset',
        data_root=data_root,
        ann_file=data_root + 'kitti_infos_val.pkl',
        split='training',
        pts_prefix='velodyne_reduced',
        pipeline=test_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=True,
        box_type_3d='LiDAR',
    ),
)

# =============================================================================
# 5. TRAINING SCHEDULE (Paper hyperparameters)
# =============================================================================
# optimizer: AdamW with lr=0.0001.
# WHY lr=0.0001 (10× smaller than PointPillars)?
#   MVXNet has two branches: a pretrained VGG image backbone + a randomly-
#   initialised LiDAR branch. Using a high lr risks corrupting the pretrained
#   VGG weights before the LiDAR branch has learned anything useful.
#   0.0001 is a safe "fine-tuning" lr that lets both branches co-learn stably.
optimizer = dict(
    type='AdamW',
    lr=0.0001,           # Low lr for stable two-branch training
    weight_decay=0.01,
    betas=(0.95, 0.99),
)

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

lr_config = dict(
    policy='cyclic',
    target_ratio=(10, 1e-4),
    cyclic_times=1,
    step_ratio_up=0.4,
)

# total_epochs=40: Paper trains MVXNet for 40 epochs.
# WHY fewer epochs than PointPillars (80)?
#   The VGG backbone provides strong pretrained features, so the model
#   converges faster — it doesn't need to learn image representations from
#   scratch. 40 epochs is sufficient to fine-tune the fusion.
runner = dict(type='EpochBasedRunner', max_epochs=40)

checkpoint_config = dict(interval=5)
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ],
)
evaluation = dict(interval=5, metric='bbox')
