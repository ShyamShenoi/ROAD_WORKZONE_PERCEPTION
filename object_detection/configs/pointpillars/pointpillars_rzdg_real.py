# =============================================================================
# pointpillars_rzdg_real.py — PointPillars config for RZDG-Real
#
# PointPillars (Lang et al., CVPR 2019) is a LiDAR-only 3D detector that:
#   1. Voxelises the point cloud into vertical "pillars" (infinite height columns)
#   2. Encodes each pillar with a PointNet-like MLP
#   3. Scatters encoded features into a 2D pseudo-image
#   4. Runs a 2D SSD-style detector on the pseudo-image
#
# It is extremely fast (≈20 ms per frame) because step 3 collapses 3D to 2D.
# =============================================================================

_base_ = [
    '../../configs/pointpillars/hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d.py'
]
# WHY the nuScenes base (not KITTI)?
#   The nuScenes PointPillars base uses an FPN neck which improves multi-scale
#   detection — important for objects that vary widely in size (barriers can be
#   5 m long while beacons are 0.4 m wide). The KITTI base uses a simpler SECOND
#   neck without FPN, which under-performs on our mixed-size classes.

# =============================================================================
# 1. CLASS NAMES
# =============================================================================
class_names = ['Barrier', 'Road_beacon']

# =============================================================================
# 2. POINT CLOUD RANGE (in LIDAR coordinates)
# =============================================================================
# Format: [x_min, y_min, z_min, x_max, y_max, z_max]
# In LiDAR frame: X=forward, Y=left, Z=up.
#
# WHY these bounds?
#   x: 0 to 60 m — we only detect objects in front of the car (x>0).
#      60 m covers the typical roadwork zone detection range.
#   y: -20 to 20 m — covers two-lane road width (≈3.5 m each) plus shoulders.
#   z: -3 to 1 m — ground plane is near z=0; barriers and beacons extend ~1 m up.
#      -3 m accounts for the LiDAR being mounted on the car roof (≈2.5 m above ground)
#      so ground points appear around z ≈ -2.5 in LiDAR frame.
#
# RZDG-Sim note: Same range applies — CARLA roadwork zones use the same scale.
point_cloud_range = [0, -20, -3, 60, 20, 1]

# =============================================================================
# 3. VOXEL SIZE
# =============================================================================
# [voxel_x, voxel_y, voxel_z] in metres.
#
# WHY 0.16 m in X and Y?
#   0.16 m resolution gives a pillar grid of (60/0.16) × (40/0.16) = 375 × 250
#   pillars. This is fine enough to resolve a 0.4 m road beacon (≈2.5 pillars
#   across) while keeping the pseudo-image small enough for fast 2D convolution.
#   Using 0.05 m (like KITTI pedestrian configs) would give 750×500 — too slow.
#   Using 0.25 m would miss small beacons entirely.
#
# WHY voxel_z = 4.0?
#   PointPillars uses INFINITE-HEIGHT pillars — the z range is collapsed.
#   Setting z_size = (z_max - z_min) = 4 means there is exactly 1 bin in Z
#   per pillar column. This is the standard PointPillars setup.
voxel_size = [0.16, 0.16, 4]   # [x_res, y_res, z_collapsed_to_one_bin]

# =============================================================================
# 4. ANCHOR SIZES (custom for roadwork objects)
# =============================================================================
# Anchors are pre-defined 3D box candidates that the detector regresses from.
# Using wrong anchor sizes forces the regression to correct very large offsets,
# making training slow and final AP lower.
#
# WHY NOT use the default car anchors [3.9, 1.6, 1.56]?
#   A standard car is ~4 m long × 1.6 m wide × 1.5 m tall.
#   A Barrier is ~1.0 m long × 0.5 m wide × 1.0 m tall (concrete water-filled type).
#   A Road_beacon is ~0.4 m diameter × 0.8 m tall (cone-like with reflective collar).
#   Using car anchors would require the network to predict offsets of -3m in X,
#   which is outside the typical training range for box regression.
#
# Anchor size format: [length (l), width (w), height (h)] in metres.
# Rotations: we include 0° and 90° to handle both longitudinal and lateral barriers.
anchor_generator = dict(
    type='Anchor3DRangeGenerator',
    ranges=[
        # Barrier anchors — placed across the entire detection range
        [0, -20, -1.0, 60, 20, -1.0],
        # Road_beacon anchors — same spatial range
        [0, -20, -0.6, 60, 20, -0.6],
    ],
    sizes=[
        [1.0, 0.5, 1.0],   # Barrier:     l=1.0m, w=0.5m, h=1.0m
        [0.4, 0.4, 0.8],   # Road_beacon: l=0.4m, w=0.4m, h=0.8m
    ],
    rotations=[0, 1.5708],   # 0° and 90° rotations — handles barriers at any road angle
    reshape_out=False,
)

# =============================================================================
# 5. MODEL DEFINITION
# =============================================================================
model = dict(
    type='MVXFasterRCNN',   # PointPillars is a special case of this class

    # pts_voxel_layer: Converts raw point cloud into pillars.
    # max_num_points=32: At most 32 LiDAR points per pillar.
    #   WHY 32? Ouster OS1-128 is dense; pillars rarely have >32 points in
    #   our detection range. Capping at 32 reduces memory and speeds up PointNet.
    # max_voxels=(16000, 40000): Training vs. inference pillar budgets.
    #   WHY different? At training time fewer pillars are needed (shorter range
    #   due to augmentation cropping); at inference we use the full range.
    pts_voxel_layer=dict(
        max_num_points=32,
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        max_voxels=(16000, 40000),
    ),

    # pts_voxel_encoder: PointNet-lite MLP that encodes each pillar.
    # feat_channels=[64]: Single linear layer with 64 output channels.
    # WHY 64? Standard PointPillars value. Larger values improve accuracy but
    # slow inference; 64 is the best speed/accuracy tradeoff.
    pts_voxel_encoder=dict(
        type='PillarFeatureNet',
        in_channels=4,           # Input: [x, y, z, intensity]
        feat_channels=[64],
        with_distance=False,
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
    ),

    # pts_middle_encoder: Scatter pillars back to 2D BEV pseudo-image.
    pts_middle_encoder=dict(
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[250, 375],  # H × W of pseudo-image: (y_range/voxel_y, x_range/voxel_x)
        # = (40/0.16, 60/0.16) = (250, 375)
    ),

    # pts_backbone: 2D convolutional backbone applied to the pseudo-image.
    pts_backbone=dict(
        type='SECOND',
        in_channels=64,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256],
    ),

    # pts_neck: FPN to merge multi-scale backbone features.
    # WHY FPN? Barriers and beacons have very different scales. FPN's
    # multi-scale fusion helps detect both small beacons and long barriers.
    pts_neck=dict(
        type='FPN',
        norm_cfg=dict(type='BN2d', eps=1e-3, momentum=0.01),
        act_cfg=dict(type='ReLU'),
        in_channels=[64, 128, 256],
        out_channels=256,
        start_level=0,
        num_outs=3,
    ),

    # pts_bbox_head: SSD-style detection head.
    pts_bbox_head=dict(
        type='Anchor3DHead',
        num_classes=2,        # Barrier and Road_beacon
        in_channels=256,
        feat_channels=256,
        use_direction_classifier=True,  # Separate binary classifier for heading direction
        anchor_generator=anchor_generator,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,    # FocalLoss focuses on hard negatives
            alpha=0.25,
            loss_weight=1.0,
        ),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2),
    ),

    # No image backbone (LiDAR only for PointPillars)
    img_backbone=None,

    # train_cfg: NMS / anchor assignment settings
    train_cfg=dict(
        pts=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,    # Anchor is positive if IoU with GT > 0.5
                neg_iou_thr=0.35,   # Anchor is negative if IoU < 0.35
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
# 6. DATASET CONFIG
# =============================================================================
# ── RZDG-Real ────────────────────────────────────────────────────────────────
data_root = '../data/kitti/'
# ── RZDG-Sim — uncomment ─────────────────────────────────────────────────────
# data_root = '../data/kitti_sim/'

input_modality = dict(
    use_lidar=True,     # PointPillars uses ONLY LiDAR
    use_camera=False,   # No camera input for PointPillars
    use_radar=False,
    use_map=False,
    use_external=False,
)

db_sampler = dict(
    data_root=data_root,
    info_path=data_root + 'kitti_dbinfos_train.pkl',   # Per-object GT database
    rate=1.0,
    prepare=dict(
        filter_by_difficulty=[-1],         # Keep all difficulty levels in DB
        filter_by_min_points=dict(
            Barrier=5,       # Only sample barrier GT boxes with ≥5 LiDAR points
            Road_beacon=3,   # Beacons are smaller; allow fewer points
        ),
    ),
    # GT sampling augmentation: paste real GT boxes from other frames into current frame.
    # WHY? RZDG-Real has only 1085 training frames — GT sampling effectively
    # multiplies the number of objects per frame and trains on rare configurations.
    classes=class_names,
    sample_groups=dict(
        Barrier=4,       # Add up to 4 extra barrier boxes per frame
        Road_beacon=4,   # Add up to 4 extra beacon boxes per frame
    ),
)

train_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='ObjectSample', db_sampler=db_sampler),   # GT paste augmentation
    dict(
        type='ObjectNoise',
        num_try=100,
        translation_std=[0.25, 0.25, 0.25],  # Small random translations of GT boxes
        global_rot_range=[0.0, 0.0],         # No global rotation noise
        rot_range=[-0.15707963267, 0.15707963267],  # ±9° local rotation noise
    ),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(
        type='GlobalRotScaleTrans',
        rot_range=[-0.78539816, 0.78539816],    # ±45° global rotation
        scale_ratio_range=[0.95, 1.05],          # ±5% scale augmentation
        translation_std=[0, 0, 0],
    ),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),   # Shuffle points to remove order bias
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d']),
]

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
            dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
            dict(type='Collect3D', keys=['points']),
        ],
    ),
]

data = dict(
    # batch_size=48 split across 2 GPUs = 24 per GPU.
    # WHY 48? PointPillars is very fast and memory-light (LiDAR only, no image).
    # 24 per RTX 4090 GPU is well within 24 GB VRAM with 16K pillars per sample.
    # Large batches improve gradient estimates for the Focal Loss anchor assignment.
    samples_per_gpu=24,    # 24 per GPU × 2 GPUs = 48 total
    workers_per_gpu=4,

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
        box_type_3d='LiDAR',   # PointPillars works in LiDAR coords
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
# 7. TRAINING SCHEDULE (Paper hyperparameters)
# =============================================================================
# optimizer: Adam (not SGD) for PointPillars.
# WHY Adam? The pillar PointNet MLP and 2D detector have very different learning
# dynamics. Adam's per-parameter adaptive lr handles this automatically.
#
# lr=0.001: Standard PointPillars learning rate. Higher than SMOKE because the
# model is trained from scratch (no pretrained backbone) and the dataset is small.
optimizer = dict(
    type='AdamW',
    lr=0.001,            # Paper hyperparameter for PointPillars on RZDG-Real
    weight_decay=0.01,
    betas=(0.95, 0.99),  # Standard momentum values for PointPillars (from SECOND)
)

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

# lr_config: Cosine annealing — starts at lr and smoothly decays to ~0.
# WHY cosine? Better than step decay for small datasets: avoids abrupt lr drops
# that can destabilise a model that hasn't fully converged.
lr_config = dict(
    policy='cyclic',
    target_ratio=(10, 1e-4),
    cyclic_times=1,
    step_ratio_up=0.4,
)

# total_epochs=80: Paper trains PointPillars for 80 epochs.
# WHY 80? PointPillars converges slower than SMOKE (no pretrained weights)
# but training from scratch requires more iterations to learn pillar features.
runner = dict(type='EpochBasedRunner', max_epochs=80)

checkpoint_config = dict(interval=5)
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ],
)
evaluation = dict(interval=5, metric='bbox')
