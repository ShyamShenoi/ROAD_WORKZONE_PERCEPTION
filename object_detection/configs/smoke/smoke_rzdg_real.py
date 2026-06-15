# =============================================================================
# smoke_rzdg_real.py — SMOKE 3D Object Detection config for RZDG-Real dataset
#
# SMOKE (Single-Stage Monocular 3D Object Detection via Keypoint Estimation)
# Reference: Liu et al., CVPR 2020.
#
# This config inherits from mmdetection3d's built-in SMOKE base config and
# overrides only the parameters specific to RZDG-Real.
#
# ── HOW mmdetection3d INHERITANCE WORKS ──────────────────────────────────────
# _base_ is a list of parent config files. Values defined here OVERRIDE the
# parent; everything else is inherited. This is the "override" pattern — you
# only need to specify what changes, not the entire model definition.
# =============================================================================

# ── Base config path ──────────────────────────────────────────────────────────
# This path is relative to the mmdetection3d/ root (where train.py is run from).
# The base SMOKE config defines the DLA-34 backbone, GFL head, data pipelines,
# and all default hyperparameters for KITTI training.
_base_ = ['../../configs/smoke/smoke_dla34_pytorch_dlaneck_gfl_8x4_6x_kitti-mono3d.py']

# =============================================================================
# 1. CLASS NAMES
# =============================================================================
# WHY override class_names?
#   The base KITTI config uses ['Pedestrian', 'Cyclist', 'Car']. We replace
#   with our two roadwork classes. mmdetection3d uses this list to map integer
#   class IDs (0, 1, ...) to human-readable names in annotations and outputs.
#
# ORDER MATTERS: Barrier=0, Road_beacon=1. This must match the order used in
#   prepare_dataset.py and compute_ap.py (they both use ['Barrier', 'Road_beacon']).
#
# RZDG-Sim note: Same class names — both Real and Sim use Barrier/Road_beacon.
class_names = ['Barrier', 'Road_beacon']

# =============================================================================
# 2. MODEL OVERRIDES
# =============================================================================
model = dict(
    bbox_head=dict(
        # num_classes: Number of foreground classes (background is implicit).
        # WHY 2? We have Barrier and Road_beacon. The KITTI base uses 3.
        # Changing this resizes the classification head output from 3→2 channels.
        num_classes=2,

        # class_names in the head must match the global class_names list above.
        # The head uses this to index into the loss computation.
        class_names=class_names,
    )
)

# =============================================================================
# 3. DATASET CONFIG
# =============================================================================
# ── RZDG-Real paths ────────────────────────────────────────────────────────
# data_root is relative to where train.py is executed (object_detection/mmdetection3d/).
# Our dataset is at object_detection/data/kitti/ which is one level up → ../data/kitti/
data_root = '../data/kitti/'

# ── RZDG-Sim (CARLA) — uncomment to switch ─────────────────────────────────
# data_root = '../data/kitti_sim/'   # CARLA KITTI export — more frames (~6400)

# Input image size for RZDG-Real (Basler camera):
# WHY 1920×1200? The Basler camera records at this native resolution.
# SMOKE encodes 3D location via keypoint heatmaps; using the full resolution
# preserves small object keypoints (road beacons are only a few pixels tall).
# For training efficiency we could crop/resize — but the paper uses full res.
#
# RZDG-Sim note: Change to (1280, 720) for CARLA's default output resolution.
input_modality = dict(
    use_lidar=False,     # SMOKE is monocular — it uses only camera, no LiDAR
    use_camera=True,     # Single camera (image_2, left colour camera)
    use_radar=False,
    use_map=False,
    use_external=False,
)

# Image size tuple: (width, height) for RZDG-Real Basler camera
# This is used by the data pipeline for padding / resizing.
img_scale = (1920, 1200)   # Full Basler resolution

dataset_type = 'KittiMonoDataset'   # Built-in KITTI monocular dataset class in mmdet3d

# ── Pipeline definition ───────────────────────────────────────────────────────
# WHY define the full pipeline here (not just override data_root)?
# We need to set img_scale explicitly to 1920×1200. The base config hardcodes
# KITTI's standard 1242×375, so we override the entire pipeline to be safe.

train_pipeline = [
    dict(type='LoadImageFromFileMono3D'),            # Load .png from image_2/
    dict(
        type='LoadAnnotations3D',
        with_bbox=True,        # Load 2D bounding boxes from label_2/
        with_label=True,       # Load class labels (integer IDs)
        with_attr_label=False, # No attribute labels for our dataset
        with_bbox_3d=True,     # Load 3D bounding boxes (h,w,l,x,y,z,ry)
        with_label_3d=True,    # Load 3D class labels
        with_bbox_depth=True,  # Load depth annotations (z value)
    ),
    dict(type='Resize', img_scale=img_scale, keep_ratio=True),
    # RandomFlip: horizontally flip image + bounding boxes with 50% probability.
    # WHY? Data augmentation — doubles the effective dataset size.
    # The flip also correctly mirrors the 3D box rotation_y angle.
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(type='Normalize',
         mean=[123.675, 116.28, 103.53],  # ImageNet mean (BGR order)
         std=[58.395, 57.12, 57.375],     # ImageNet std
         to_rgb=True),                    # Convert BGR→RGB after normalisation
    dict(type='Pad', size_divisor=32),    # Pad to multiple of 32 for DLA's stride
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img', 'gt_bboxes', 'gt_labels',
                                  'gt_bboxes_3d', 'gt_labels_3d',
                                  'centers2d', 'depths']),
]

test_pipeline = [
    dict(type='LoadImageFromFileMono3D'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=img_scale,
        flip=False,   # No flip at test time (deterministic)
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='Normalize',
                 mean=[123.675, 116.28, 103.53],
                 std=[58.395, 57.12, 57.375],
                 to_rgb=True),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle3D', class_names=class_names,
                 with_label=False),
            dict(type='Collect3D', keys=['img']),
        ],
    ),
]

data = dict(
    # samples_per_gpu: Batch size PER GPU.
    # Paper trains with batch_size=8. With 2× RTX 4090 this means 4 per GPU.
    # WHY 8 total? SMOKE's DLA-34 backbone is relatively lightweight; 8 samples
    # fit comfortably in 24 GB VRAM at 1920×1200 with mixed precision.
    samples_per_gpu=4,    # Per GPU (2 GPUs × 4 = 8 total as in paper)

    # workers_per_gpu: CPU workers for DataLoader per GPU.
    # WHY 4? Image loading + augmentation is I/O heavy; 4 workers saturate
    # the data pipeline without using excessive CPU cores.
    workers_per_gpu=4,

    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'kitti_infos_train.pkl',  # Pre-generated by create_data.py
        info_prefix='kitti',
        img_prefix=data_root,
        classes=class_names,
        pipeline=train_pipeline,
        modality=input_modality,
        test_mode=False,
        box_type_3d='Camera',   # SMOKE boxes are in camera coords (not LiDAR)
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'kitti_infos_val.pkl',
        info_prefix='kitti',
        img_prefix=data_root,
        classes=class_names,
        pipeline=test_pipeline,
        modality=input_modality,
        test_mode=True,
        box_type_3d='Camera',
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'kitti_infos_val.pkl',
        info_prefix='kitti',
        img_prefix=data_root,
        classes=class_names,
        pipeline=test_pipeline,
        modality=input_modality,
        test_mode=True,
        box_type_3d='Camera',
    ),
)

# =============================================================================
# 4. TRAINING SCHEDULE (Paper hyperparameters)
# =============================================================================
# optimizer: Adam is chosen for SMOKE because:
#   - SMOKE uses a heatmap-based detection head (like CenterPoint) which trains
#     better with adaptive learning rates than plain SGD.
#   - The paper reports lr=0.00025 (= 1/4 of the original SMOKE paper's lr,
#     adjusted for the smaller RZDG-Real dataset).
# WHY lr=0.00025?
#   SMOKE's original training uses lr=0.001 on KITTI with 80K iterations.
#   With our smaller dataset (1085 vs 7481 KITTI train frames), we reduce lr
#   proportionally to avoid overshooting with noisy gradients.
optimizer = dict(
    type='Adam',
    lr=0.00025,      # Paper Table V hyperparameter
)

# optimizer_config: enables gradient clipping to prevent exploding gradients
# during early training when the heatmap predictions are very uncertain.
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

# lr_config: Step decay learning rate schedule.
# WHY step at epoch 60? At 72 total epochs, epoch 60 = 83% through training.
# Reducing lr by 10× at this point lets the model fine-tune the final weights.
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,       # Warmup for first 500 iterations (prevents instability)
    warmup_ratio=0.001,     # Start at 0.001 × lr, linearly increase to lr
    step=[54, 66],          # Decay lr×0.1 at epoch 54 and epoch 66
)

# total_epochs: Paper trains SMOKE for 72 epochs.
# WHY 72? Matches the SMOKE paper's default for KITTI (same training budget).
runner = dict(type='EpochBasedRunner', max_epochs=72)

# =============================================================================
# 5. LOGGING AND CHECKPOINT
# =============================================================================
# checkpoint_config: Save a .pth checkpoint every 5 epochs.
# This lets you resume training if interrupted without losing too much progress.
checkpoint_config = dict(interval=5)

# log_config: Log training metrics every 50 iterations to console + JSON file.
# The JSON file is read by monitor_training.py to plot loss curves.
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),     # Prints to console
        dict(type='TensorboardLoggerHook'),  # TensorBoard (optional)
    ],
)

# evaluation: Run evaluation on val set every 5 epochs.
# WHY 5? Frequent enough to catch overfitting early, not so often it slows training.
evaluation = dict(interval=5, metric='bbox')
