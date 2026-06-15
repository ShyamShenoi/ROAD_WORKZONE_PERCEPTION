# =============================================================================
# swin_upernet_rzdg_real.py — Swin-B UperNet on RZDG-Real
#
# Swin Transformer (Liu et al., ICCV 2021) + UperNet decoder:
#   Backbone: Swin-B with shifted window self-attention, pretrained ImageNet-22K
#   Neck/Decoder: UperNet — uses FPN + PPM (Pooling Pyramid Module)
#
# Key Swin innovation — Shifted Windows:
#   Standard Vision Transformers compute self-attention over ALL image patches
#   → O(N²) complexity for N patches. Swin computes attention within LOCAL WINDOWS
#   of size 7×7 patches → O(N) complexity.
#   SHIFTED windows (alternating window positions each layer) allow cross-window
#   communication: information can flow across window boundaries, giving global
#   context despite local attention.
#
# WHY window_size=7?
#   Standard Swin-B setting. Window of 7×7 patches = (7×32)² = 224×224 pixels
#   at the first stage. Larger windows give more context but use more memory.
# =============================================================================

_base_ = [
    '../../configs/swin/upernet_swin_base_patch4_window7_512x512_160k_ade20k_pretrain_224x224_22K.py'
]

# =============================================================================
# 1. DATASET CONFIG
# =============================================================================
# ── RZDG-Real ────────────────────────────────────────────────────────────────
data_root = '../data/rzdg_seg/'
# ── RZDG-Sim — uncomment ─────────────────────────────────────────────────────
# data_root = '../data/rzdg_seg_sim/'

dataset_type   = 'CustomDataset'
img_suffix     = '.png'
seg_map_suffix = '.png'
crop_size      = (512, 512)

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],   # ImageNet mean (same as DeepLabv3+)
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1920, 1200),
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
    # batch_size=8 per GPU. Swin-B uses more memory per sample than ResNet-101
    # due to the attention maps, but 512×512 crops still fit 8 per RTX 4080.
    samples_per_gpu=8,
    workers_per_gpu=4,

    train=dict(
        type=dataset_type,
        data_root=data_root,
        img_dir='img_dir/train',
        ann_dir='ann_dir/train',
        img_suffix=img_suffix,
        seg_map_suffix=seg_map_suffix,
        pipeline=train_pipeline,
        classes=['background', 'barrier', 'road_beacon'],
        palette=[[64,64,64], [255,0,0], [255,165,0]],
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
# 2. MODEL OVERRIDES
# =============================================================================
model = dict(
    backbone=dict(
        # Swin-B architecture parameters:
        # embed_dims=128: patch embedding dimension (Swin-B is 128 vs Swin-T's 96)
        # depths=[2,2,18,2]: number of Swin Transformer blocks per stage
        # num_heads=[4,8,16,32]: attention heads per stage
        # window_size=7: local attention window size (7×7 patches)
        #
        # WHY window_size=7?
        #   Each "patch" is 4×4 pixels (patch_size=4). A 7×7 window of patches
        #   covers 28×28 pixels. At the 4th stage (stride 32), this covers 224×224px
        #   in the original image — enough to see full barriers.
        #   Increasing to window_size=12 improves quality but needs more VRAM.
        #
        # SHIFTED WINDOWS explanation:
        #   Layer i: windows at positions (0, 0), (7, 0), (0, 7), ...
        #   Layer i+1: windows SHIFTED by (3, 3) → (3, 3), (10, 3), (3, 10), ...
        #   This allows a patch at position (6, 6) — a window boundary in layer i —
        #   to attend with patches at (7, 7) in layer i+1 (now in the same window).
        #   Result: global context with O(N) not O(N²) complexity.
        type='SwinTransformer',
        embed_dims=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.3,        # Stochastic depth (drop full residual paths)
        ape=False,                  # No absolute position embedding
        patch_norm=True,
        out_indices=(0, 1, 2, 3),  # Output features from all 4 stages (for UperNet FPN)
        use_checkpoint=False,

        # Pretrained weights: ImageNet-22K Swin-B
        # WHY 22K? Explained in install.sh:
        #   Transformers have more parameters that benefit from larger pretraining.
        #   22K provides broader visual vocabulary (21841 categories vs 1000).
        init_cfg=dict(
            type='Pretrained',
            checkpoint='../pretrained_weights/swin_base_patch4_window7_224_22k.pth',
        ),
    ),

    decode_head=dict(
        # num_classes=3: must include background.
        num_classes=3,

        # UperNet decoder:
        #   - PPM (Pooling Pyramid Module): global average pooling at 4 scales
        #     to capture global context (similar to PSPNet)
        #   - FPN-style multi-scale feature fusion from all 4 Swin stages
        #   - Final 1×1 conv + bilinear upsample to original resolution

        # class_weight: same rationale as DeepLabv3+
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            class_weight=[0.1, 2.0, 5.0],
        ),
    ),

    auxiliary_head=dict(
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
# 3. TRAINING SCHEDULE
# =============================================================================
# optimizer: AdamW — NOT SGD.
# WHY AdamW for Swin (not SGD like DeepLabv3+)?
#   Transformers have attention weight matrices (Q, K, V projections) that respond
#   poorly to SGD's uniform learning rate. The Q and K matrices need very small
#   lr updates to maintain stable attention patterns, while MLP layers can tolerate
#   larger updates. AdamW's per-parameter adaptive lr handles this automatically.
#
# WHY AdamW over Adam?
#   AdamW applies weight decay CORRECTLY — as a true L2 penalty on weights
#   (decoupled from the adaptive gradient scaling). Standard Adam absorbs
#   weight decay into the gradient, which is mathematically wrong and causes
#   underfitting. AdamW is the recommended optimiser for all transformer models.
optimizer = dict(
    type='AdamW',
    lr=6e-5,              # WHY 6e-5? Lower than SGD lr because AdamW's adaptive lr
                           # effectively scales each parameter's update individually.
                           # Starting too high causes the attention weights to diverge.
    weight_decay=0.01,    # L2 penalty (applied correctly, not via gradient)
    betas=(0.9, 0.999),   # Standard Adam momentum parameters
    eps=1e-8,
)

# Gradient clipping: essential for transformers.
# Without clipping, large gradient spikes in attention layers can corrupt training.
optimizer_config = dict(
    grad_clip=dict(max_norm=1.0, norm_type=2)  # Clip gradient L2 norm to 1.0
)

# lr_config: Linear warmup then poly decay.
# WHY warmup for Swin?
#   The attention weights are randomly initialised (or pretrained). A sudden
#   large lr at the start would overwrite the pretrained weights too aggressively.
#   Linear warmup from lr=0 to lr=6e-5 over 1500 iters lets the model
#   adapt to the new dataset gradually.
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1500,    # 1500-iteration warmup period
    warmup_ratio=1e-6,    # Start lr = 6e-5 × 1e-6 = 6e-11 (essentially 0)
    power=1.0,            # Linear decay (power=1.0) after warmup
    min_lr=0.0,
    by_epoch=False,
)

# max_iters=160000: Paper trains Swin for 160K iterations.
# WHY MORE than DeepLabv3+ (40K)?
#   Transformers converge slower than CNNs because:
#   (a) They have more parameters (attention matrices + MLP layers)
#   (b) The shifted-window mechanism requires many iterations to learn
#       cross-window communication patterns
#   (c) ImageNet-22K pretraining shifts the features from classification
#       to segmentation — this domain adaptation takes more gradient steps.
runner = dict(type='IterBasedRunner', max_iters=160000)

checkpoint_config = dict(by_epoch=False, interval=16000)
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook'),
    ],
)
evaluation = dict(interval=16000, metric='mIoU', pre_eval=True)
