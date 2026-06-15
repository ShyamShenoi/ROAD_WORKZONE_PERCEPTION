# =============================================================================
# segformer_mit-b5_rzdg_real.py — SegFormer MiT-B5 on RZDG-Real
#
# SegFormer (Xie et al., NeurIPS 2021):
#   Backbone: MiT-B5 (Mix Transformer) — hierarchical vision transformer
#   Decoder:  SegFormerHead — simple all-MLP decoder (no CNN, no attention)
#
# Key differences from Swin Transformer:
#
# | Feature               | Swin                    | MiT (SegFormer)          |
# |-----------------------|-------------------------|--------------------------|
# | Attention type        | Shifted window (local)  | Overlapping patch (local)|
# | Position encoding     | None (relative PE)      | Conditional PE (conv-based)|
# | Decoder               | UperNet (CNN + PPM)     | SegFormerHead (MLP only) |
# | Window/patch size     | Fixed 7×7               | Overlapping 3×3 patches  |
# | Mix-up attention      | Via shifted windows     | Via depth-wise conv in FFN|
#
# WHY MLP-only decoder in SegFormer?
#   The MiT backbone produces features at 4 scales (1/4, 1/8, 1/16, 1/32).
#   SegFormerHead: (1) linearly projects each scale to embed_dim=768 channels,
#                  (2) bilinearly upsamples all to 1/4 scale,
#                  (3) concatenates all 4 scales,
#                  (4) one 1×1 conv → num_classes predictions.
#   WHY no CNN in decoder?
#     The MiT backbone already has local + global context from its attention.
#     A complex CNN decoder (like UperNet) would add parameters without benefit.
#     Simpler decoder = fewer params = faster inference.
#   WHY resolution-agnostic?
#     Since the decoder only uses linear projections and fixed upsample targets,
#     it works at any input resolution without retraining. Crucial for RZDG-Real
#     where inference uses full 1920×1200 while training uses 512×512 crops.
# =============================================================================

_base_ = [
    '../../configs/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes.py'
]
# WHY Cityscapes base?
#   SegFormer's mmseg implementation has different config structures per dataset.
#   The Cityscapes base uses MiT-B5 at 1024×1024 which we override to 512×512.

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
    mean=[123.675, 116.28, 103.53],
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
    samples_per_gpu=8,   # Same batch size as other models for fair comparison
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
        # MiT-B5 architecture:
        # embed_dims=[64, 128, 320, 512]: channel widths per stage (B5 is the largest)
        # num_heads=[1, 2, 5, 8]: attention heads per stage
        # num_layers=[3, 6, 40, 3]: transformer blocks per stage
        #
        # WHY B5 (not B2 or B3)?
        #   MiT-B5 has the most parameters (82M) and gives the best mIoU.
        #   For RZDG-Real with only 687 training images, B5 might overfit vs B2/B3.
        #   But the paper uses B5 for maximum capacity — we follow the paper.
        #   If you see overfitting (val mIoU drops while train mIoU rises),
        #   switch to MiT-B2 by changing the _base_ config.
        #
        # MiT vs Swin attention mechanism:
        #   MiT uses "Efficient Self-Attention": reduces the key/value sequence
        #   length by a factor R (reduction ratio), compressing K and V before attention.
        #   MiT stage i: K,V are pooled from H×W to H/R_i × W/R_i using depth-wise conv.
        #   This allows larger effective context (entire image) with O(HW × HW/R) cost.
        #   Swin restricts attention to local 7×7 windows but uses shifted windows
        #   for cross-window communication.
        #   In practice, both achieve similar mIoU; MiT is faster at inference.
        type='MixVisionTransformer',
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 6, 40, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],      # Sequence reduction ratios for Efficient Self-Attention
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.1,

        # Pretrained: MiT-B5 on ImageNet-1K
        init_cfg=dict(
            type='Pretrained',
            checkpoint='../pretrained_weights/mit_b5_20220624-658746d9.pth',
        ),
    ),

    decode_head=dict(
        # SegFormerHead: all-MLP decoder.
        # in_channels=[64, 128, 320, 512]: feature map channels from MiT-B5 stages
        # channels=768: intermediate dimension for MLP projections
        # Why 768? Same as BERT-Large — matches the capacity of MiT-B5 features.
        #
        # WHY MLP-only decoder (no convolutions)?
        #   The MiT backbone's Efficient Self-Attention already provides long-range
        #   context. Adding CNN layers in the decoder would only provide local context
        #   (already present in the backbone). MLP is simpler, faster, and just as good.
        type='SegFormerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=768,           # embed_dim for MLP projections
        dropout_ratio=0.1,
        num_classes=3,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0,
            class_weight=[0.1, 2.0, 5.0],   # Same class weighting as other models
        ),
    ),

    # SegFormer has NO auxiliary head — the MLP decoder is simple enough to
    # provide stable gradients without auxiliary supervision.
    auxiliary_head=None,
)

# =============================================================================
# 3. TRAINING SCHEDULE
# =============================================================================
# Same AdamW + poly schedule as Swin.
# WHY AdamW for MiT (same reason as Swin)?
#   MiT is a transformer → per-parameter adaptive lr via AdamW.
#   Same lr=6e-5 as Swin-UperNet matches the SegFormer paper recommendation.
optimizer = dict(
    type='AdamW',
    lr=6e-5,
    weight_decay=0.01,
    betas=(0.9, 0.999),
    eps=1e-8,
    # Separate lr for backbone vs decoder head:
    # The backbone uses lr × 0.1 (fine-tuning the pretrained MiT slowly)
    # while the decoder head uses the full lr (learning from scratch).
    # This is set by paramwise_cfg below.
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),   # Position encodings: no weight decay
            'norm':      dict(decay_mult=0.),   # Norm layers: no weight decay
            'head':      dict(lr_mult=10.),     # Decoder head: 10× higher lr
        }
    ),
)

optimizer_config = dict(grad_clip=dict(max_norm=1.0, norm_type=2))

lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=1e-6,
    power=1.0,
    min_lr=0.0,
    by_epoch=False,
)

# max_iters=160000: Same as Swin for fair comparison.
# Transformers need more iterations than CNNs to converge.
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
