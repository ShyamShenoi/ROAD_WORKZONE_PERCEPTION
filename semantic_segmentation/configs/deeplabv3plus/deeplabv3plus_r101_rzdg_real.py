# =============================================================================
# deeplabv3plus_r101_rzdg_real.py — DeepLabv3+ with ResNet-101 on RZDG-Real
#
# DeepLabv3+ (Chen et al., ECCV 2018):
#   Backbone: ResNet-101 with dilated convolutions (no stride in last two blocks)
#   Neck:     ASPP (Atrous Spatial Pyramid Pooling) at multiple dilation rates
#   Head:     Decoder with 4× bilinear upsampling + 1×1 conv
#
# WHY DeepLabv3+ as a baseline?
#   It is the standard CNN-based segmentation baseline. Its ASPP module captures
#   multi-scale context (important for objects at different distances in driving
#   scenes). ResNet-101 is pretrained on ImageNet-1K, giving strong low-level
#   features without requiring massive compute.
# =============================================================================

_base_ = [
    '../../configs/deeplabv3plus/deeplabv3plus_r101-d8_512x512_40k_voc12aug.py'
]
# WHY VOC12aug base (not KITTI)?
#   VOC base uses crop_size=(512,512) and the full ASPP setup which matches our
#   paper setup. The KITTI base would need more overrides.

# =============================================================================
# 1. DATASET CONFIG
# =============================================================================
# ── RZDG-Real ────────────────────────────────────────────────────────────────
data_root = '../data/rzdg_seg/'
# ── RZDG-Sim (CARLA) — uncomment ─────────────────────────────────────────────
# data_root = '../data/rzdg_seg_sim/'
# RZDG-Sim note: CARLA provides ~6420 training images (vs 687 for Real).
# The larger dataset means you can train longer (increase max_iters to 80000)
# and may not need as aggressive class weighting.

dataset_type = 'CustomDataset'   # mmseg's generic dataset class (not city-specific)

# Class definitions for mmseg's CustomDataset.
# WHY 3 classes? Background (0) + Barrier (1) + Road_beacon (2).
# Note: mmseg counts background as a class in num_classes when using CustomDataset.
img_suffix  = '.png'   # Image files are PNG (Basler camera output)
seg_map_suffix = '.png'  # Mask files are single-channel PNG

# =============================================================================
# 2. IMAGE NORMALIZATION
# =============================================================================
# Use ImageNet mean/std because the ResNet-101 backbone was pretrained on ImageNet.
# Using different normalization at inference than pretraining degrades features.
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],   # ImageNet RGB mean × 255
    std=[58.395, 57.12, 57.375],      # ImageNet RGB std  × 255
    to_rgb=True,                       # Convert BGR→RGB (OpenCV loads BGR by default)
)

# =============================================================================
# 3. AUGMENTATION PIPELINES
# =============================================================================
# WHY crop to (512, 512)?
#   (a) GPU MEMORY: Full Basler images (1920×1200) with 4 ASPP heads require
#       ~14 GB VRAM per sample — far too much. Cropping to 512×512 allows
#       batch_size=8 comfortably on RTX 4080 (16 GB).
#   (b) TRAINING EFFICIENCY: Random crops provide implicit data augmentation —
#       the model sees different regions of the same image across epochs.
#   (c) MODEL INVARIANCE: The model learns to segment any 512×512 crop; at
#       inference we use a sliding window over the full image.
crop_size = (512, 512)

train_pipeline = [
    dict(type='LoadImageFromFile'),            # Load .png from img_dir/train/
    dict(type='LoadAnnotations'),              # Load mask .png from ann_dir/train/
    dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
    # Resize: randomly scale the image so that the shorter side is in [256, 1024] px.
    # WHY multi-scale? Objects appear at different sizes — scale augmentation helps
    # the model generalise to both close (large) and far (small) barriers.
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    # cat_max_ratio=0.75: ensure no single class covers more than 75% of the crop.
    # This prevents crops that are entirely background from dominating training.
    dict(type='RandomFlip', prob=0.5),         # Horizontal flip with 50% probability
    dict(type='PhotoMetricDistortion'),         # Random brightness/contrast/saturation
    # WHY PhotoMetricDistortion? Roadwork zones are shot in varied lighting
    # (overcast, sunny, tunnel). This augmentation simulates those conditions.
    dict(type='Normalize', **img_norm_cfg),    # Apply ImageNet normalisation
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    # Pad to exact crop_size in case RandomCrop gave a smaller result.
    # seg_pad_val=255: ignore_index in the loss (255 = don't compute loss here)
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1920, 1200),   # Full Basler resolution at inference
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img']),
        ],
    ),
]

data = dict(
    # batch_size=8 per GPU as reported in the paper (RTX 4080, 16 GB VRAM).
    # WHY 8? At 512×512 crops, each DeepLabv3+ sample uses ~2 GB VRAM for
    # features + gradients. 8 × 2 GB = 16 GB — just fits on RTX 4080.
    samples_per_gpu=8,
    workers_per_gpu=4,   # Data loading workers per GPU

    train=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='img_dir/train',     # Relative to data_root
        ann_dir='ann_dir/train',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        pipeline=train_pipeline,
        classes=['background', 'barrier', 'road_beacon'],  # MUST match class IDs in masks
        palette=[[64,64,64], [255,0,0], [255,165,0]],     # Display colours (visualisation)
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='img_dir/val',
        ann_dir='ann_dir/val',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        pipeline=test_pipeline,
        classes=['background', 'barrier', 'road_beacon'],
        palette=[[64,64,64], [255,0,0], [255,165,0]],
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='img_dir/val',
        ann_dir='ann_dir/val',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        pipeline=test_pipeline,
        classes=['background', 'barrier', 'road_beacon'],
        palette=[[64,64,64], [255,0,0], [255,165,0]],
    ),
)

# =============================================================================
# 4. MODEL OVERRIDES
# =============================================================================
model = dict(
    decode_head=dict(
        # num_classes=3: background + barrier + road_beacon.
        # WHY include background? mmseg's CrossEntropyLoss expects num_classes
        # to include all classes that appear in the mask, including background.
        num_classes=3,

        # ASPP dilation rates: [6, 12, 18]
        # ASPP (Atrous Spatial Pyramid Pooling) runs 3 parallel dilated convolutions.
        # What does dilation rate mean?
        #   A 3×3 conv with dilation=r has an effective receptive field of:
        #   (2r+1) × (2r+1) pixels on the INPUT, but only uses 9 weights.
        #   At 1/16 backbone scale, one pixel = 16 pixels in the original image.
        #   So dilation=6 at 1/16 scale → 6×16 = 96 pixel receptive field.
        #   dilation=12 → 192 px, dilation=18 → 288 px.
        # WHY multiple rates?
        #   Objects at different distances appear at different scales.
        #   A barrier 5m away is large; a beacon 40m away is small.
        #   Three rates cover a range of scales simultaneously.
        dilations=(6, 12, 18),

        # class_weight: Weight each class in the cross-entropy loss.
        # WHY different weights?
        #   Background pixels are ~95% of the image; loss would be dominated by
        #   background if all classes had equal weight.
        #   background=0.1: Reduce its gradient contribution by 10×.
        #   barrier=2.0: Moderately upweighted (medium-rare class).
        #   road_beacon=5.0: Heavily upweighted.
        # WHY beacon=5.0?
        #   Road beacons are tiny (few pixels). Without upweighting, the model
        #   ignores them entirely — it can get 98% pixel accuracy by predicting
        #   background everywhere, but IoU for beacons would be 0%.
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,   # Multi-class CE (not binary)
            loss_weight=1.0,
            class_weight=[0.1, 2.0, 5.0],   # [background, barrier, road_beacon]
        ),
    ),
    auxiliary_head=dict(
        # The auxiliary head provides an extra supervision signal at an intermediate
        # backbone feature map (after ResNet layer 3). Same class weight as main head.
        num_classes=3,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4,
            class_weight=[0.1, 2.0, 5.0],
        ),
    ),
)

# =============================================================================
# 5. TRAINING SCHEDULE
# =============================================================================
# optimizer: SGD with momentum — the standard for DeepLabv3+ (paper uses SGD).
# WHY SGD not Adam for DeepLabv3+?
#   The original DeepLabv3+ paper and all official models use SGD.
#   For CNNs with batch normalisation, SGD often generalises better than Adam
#   (see "Don't Decay the Learning Rate, Increase the Batch Size" — Smith 2018).
optimizer = dict(
    type='SGD',
    lr=0.01,            # Initial learning rate (paper value)
    momentum=0.9,       # Standard momentum — helps SGD traverse flat loss landscapes
    weight_decay=0.0005,  # L2 regularisation to prevent overfitting on small dataset
)

optimizer_config = dict()   # No gradient clipping needed for SGD + ResNet

# lr_config: Polynomial learning rate decay.
# WHY poly decay?
#   Poly decay: lr = lr_0 × (1 - iter/max_iter)^power
#   With power=0.9, lr decreases steeply at first, then slowly.
#   This mimics the effect of learning rate warmup → cosine annealing but is
#   simpler. It is the standard schedule for DeepLabv3+ across all benchmarks.
# WHY power=0.9?
#   Standard DeepLabv3+ value. Lower power (e.g. 0.5) decays too fast;
#   higher power (1.0, linear) doesn't reduce lr enough at the end.
lr_config = dict(
    policy='poly',
    power=0.9,        # Exponent in the decay formula
    min_lr=1e-4,      # Never reduce lr below 0.0001
    by_epoch=False,   # Decay per iteration (not per epoch)
)

# max_iters=40000: Paper trains DeepLabv3+ for 40K iterations.
# WHY iterations (not epochs)?
#   Iteration-based scheduling is independent of dataset size.
#   With 687 train images and batch=8: one epoch ≈ 86 iterations.
#   40,000 iterations ≈ 465 epochs of the small RZDG-Real train set.
runner = dict(type='IterBasedRunner', max_iters=40000)

# =============================================================================
# 6. LOGGING AND CHECKPOINT
# =============================================================================
checkpoint_config = dict(by_epoch=False, interval=4000)  # Save every 4000 iters
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook'),
    ],
)
evaluation = dict(interval=4000, metric='mIoU', pre_eval=True)
