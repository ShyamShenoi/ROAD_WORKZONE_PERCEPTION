#!/usr/bin/env bash
# =============================================================================
# install.sh — One-shot environment setup for RZDG Semantic Segmentation.
#
# Usage:  bash semantic_segmentation/setup/install.sh
# Run from the REPO ROOT (i.e. the RZDG/ folder).
#
# What this script does:
#   1. Creates conda env 'rzdg_seg' with Python 3.8
#   2. Installs PyTorch 1.13.1+cu117 (same as rzdg_det for driver compatibility)
#   3. Installs mmcv-full 1.7.2
#   4. Clones mmsegmentation v0.30.0 inside semantic_segmentation/
#   5. Installs mmsegmentation in editable mode
#   6. Downloads pretrained backbone weights from OpenMMLab model zoo
#   7. Installs utility packages
#
# WHY a separate env (rzdg_seg) from rzdg_det?
#   mmsegmentation and mmdetection3d share mmcv-full but may have conflicting
#   sub-package versions (e.g. mmdet). Separate envs guarantee clean isolation.
# =============================================================================

set -e   # Exit immediately on any error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEG_DIR="$(dirname "$SCRIPT_DIR")"   # semantic_segmentation/

echo "=== RZDG Semantic Segmentation Setup ==="
echo "Working directory: $SEG_DIR"

# ── Step 1: Create conda environment ─────────────────────────────────────────
# Python 3.8: same reasoning as rzdg_det — best pre-built wheel coverage.
conda create -n rzdg_seg python=3.8 -y
echo "[✓] Conda env 'rzdg_seg' created"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rzdg_seg
echo "[✓] Activated rzdg_seg"

# ── Step 2: Install PyTorch ───────────────────────────────────────────────────
# Same versions as rzdg_det — same CUDA driver required.
pip install torch==1.13.1+cu117 \
            torchvision==0.14.1+cu117 \
            torchaudio==0.13.1 \
            --extra-index-url https://download.pytorch.org/whl/cu117
echo "[✓] PyTorch 1.13.1+cu117 installed"

# ── Step 3: Install mmcv-full ─────────────────────────────────────────────────
# WHY mmcv-full for segmentation?
#   mmsegmentation uses mmcv-full's CUDA ops:
#     - DCN (deformable convolution) — used by Swin-UperNet's head
#     - Synchronized BN — needed for distributed training
#   Without mmcv-full, Swin and SegFormer will fail to import.
pip install mmcv-full==1.7.2 \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
echo "[✓] mmcv-full 1.7.2 installed"

# ── Step 4: Clone mmsegmentation v0.30.0 ─────────────────────────────────────
# v0.30.0 is the last version before mmseg migrated to mmsengine (v1.0+).
# The SegFormer, Swin-UperNet, and DeepLabv3+ configs we use were written for
# the v0.30.0 API. Later versions changed the config inheritance structure.
if [ ! -d "$SEG_DIR/mmsegmentation" ]; then
    git clone https://github.com/open-mmlab/mmsegmentation.git "$SEG_DIR/mmsegmentation"
    cd "$SEG_DIR/mmsegmentation"
    git checkout v0.30.0   # Pin to exactly this tag
    cd "$SEG_DIR"
    echo "[✓] mmsegmentation v0.30.0 cloned"
else
    echo "[!] mmsegmentation already exists — skipping clone"
fi

# ── Step 5: Install mmsegmentation ────────────────────────────────────────────
cd "$SEG_DIR/mmsegmentation"
pip install -e .   # Editable install — 'import mmseg' works from any directory
cd "$SEG_DIR"
echo "[✓] mmsegmentation installed in editable mode"

# ── Step 6: Download pretrained backbone weights ──────────────────────────────
WEIGHTS_DIR="$SEG_DIR/pretrained_weights"
mkdir -p "$WEIGHTS_DIR"

# ── 6a: ResNet-101 for DeepLabv3+ ────────────────────────────────────────────
# WHY ImageNet-1K (not 22K)?
#   ResNet-101 was originally designed for ImageNet-1K (1000 classes).
#   The model has a final FC layer trained on 1K classes which is discarded
#   by DeepLabv3+ (only the backbone features are used).
#   Using 22K weights would give marginally better features but the standard
#   benchmark uses 1K pretrained ResNet — so we match the paper exactly.
echo "[INFO] Downloading ResNet-101 (ImageNet-1K) pretrained weights ..."
wget -q -O "$WEIGHTS_DIR/resnet101_v1c-e67eebb6.pth" \
    "https://download.openmmlab.com/pretrain/third_party/resnet101_v1c-e67eebb6.pth"
echo "[✓] ResNet-101 weights downloaded"

# ── 6b: Swin-B for Swin-UperNet ───────────────────────────────────────────────
# WHY ImageNet-22K (not 1K) for Swin?
#   Swin Transformers benefit MORE from 22K pretraining than CNNs do, because:
#   (a) Transformers have more parameters (attention weights) that need rich
#       visual features to initialise well.
#   (b) 22K provides 10× more object categories, giving broader visual vocabulary.
#   (c) The original Swin paper uses 22K as standard for segmentation tasks.
#   Using 1K-pretrained Swin gives ~2-3% lower mIoU on standard benchmarks.
echo "[INFO] Downloading Swin-B (ImageNet-22K) pretrained weights ..."
wget -q -O "$WEIGHTS_DIR/swin_base_patch4_window7_224_22k.pth" \
    "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/swin/swin_base_patch4_window7_224_22k_20220606-d8d6f2ad.pth"
echo "[✓] Swin-B (22K) weights downloaded"

# ── 6c: MiT-B5 for SegFormer ─────────────────────────────────────────────────
# WHY ImageNet-1K for MiT-B5 (not 22K)?
#   SegFormer's MiT (Mix Transformer) encoders were pretrained on ImageNet-1K
#   in the original paper. The authors found 22K pretraining helped only for
#   very small datasets; for RZDG-Real (~1000 frames), 1K pretrained MiT-B5
#   already provides strong enough initialisation.
#   Using 22K is possible but not the standard SegFormer setup.
echo "[INFO] Downloading MiT-B5 (ImageNet-1K) pretrained weights ..."
wget -q -O "$WEIGHTS_DIR/mit_b5_20220624-658746d9.pth" \
    "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b5_20220624-658746d9.pth"
echo "[✓] MiT-B5 (1K) weights downloaded"

# ── Step 7: Install utility packages ─────────────────────────────────────────
# numpy, matplotlib: same as detection (analysis and plotting)
# pandas, tqdm:      same as detection
# Pillow:            image loading/saving for mask PNG files
# labelme:           to read LabelMe JSON annotation files in prepare_dataset.py
# scikit-image:      for polygon-to-mask rasterisation in prepare_dataset.py
pip install numpy matplotlib pandas tqdm Pillow labelme scikit-image
echo "[✓] Utility packages installed"

echo ""
echo "=========================================================="
echo " Segmentation setup complete."
echo " Activate with:  conda activate rzdg_seg"
echo " Pretrained weights: $WEIGHTS_DIR"
echo "=========================================================="
