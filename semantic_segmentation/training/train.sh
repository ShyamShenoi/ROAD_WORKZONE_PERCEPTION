#!/usr/bin/env bash
# =============================================================================
# train.sh — Train a semantic segmentation model on RZDG-Real.
#
# Usage:
#   ./semantic_segmentation/training/train.sh <model_name>
#
# where <model_name> is one of:
#   deeplabv3plus  — CNN baseline (ResNet-101 + ASPP)
#   swin           — Swin-B UperNet (transformer)
#   segformer      — SegFormer MiT-B5 (transformer + MLP decoder)
#
# Run from the REPO ROOT (RZDG/ folder).
# =============================================================================

set -e

MODEL_NAME="${1}"
if [[ "$MODEL_NAME" != "deeplabv3plus" && \
      "$MODEL_NAME" != "swin" && \
      "$MODEL_NAME" != "segformer" ]]; then
    echo "Usage: $0 <deeplabv3plus|swin|segformer>"
    echo ""
    echo "Examples:"
    echo "  $0 deeplabv3plus   # CNN baseline, fastest"
    echo "  $0 swin            # Swin transformer"
    echo "  $0 segformer       # SegFormer, best mIoU"
    exit 1
fi

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEG_DIR="$(dirname "$SCRIPT_DIR")"          # semantic_segmentation/
MMSEG="${SEG_DIR}/mmsegmentation"            # Cloned mmseg repo

echo "=== RZDG Semantic Segmentation Training ==="
echo "Model: $MODEL_NAME"
echo "mmsegmentation: $MMSEG"

# ── Activate environment ─────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rzdg_seg
echo "[✓] Activated rzdg_seg"

# ── Locate config ─────────────────────────────────────────────────────────────
case "$MODEL_NAME" in
    deeplabv3plus)
        CONFIG_SRC="${SEG_DIR}/configs/deeplabv3plus/deeplabv3plus_r101_rzdg_real.py"
        ;;
    swin)
        CONFIG_SRC="${SEG_DIR}/configs/swin/swin_upernet_rzdg_real.py"
        ;;
    segformer)
        CONFIG_SRC="${SEG_DIR}/configs/segformer/segformer_mit-b5_rzdg_real.py"
        ;;
esac

if [ ! -f "$CONFIG_SRC" ]; then
    echo "[ERROR] Config not found: $CONFIG_SRC"
    exit 1
fi

# ── Copy config into mmseg's configs/rzdg/ ───────────────────────────────────
# Same reason as detection: _base_ paths resolve relative to config location.
RZDG_CFG_DIR="${MMSEG}/configs/rzdg"
mkdir -p "$RZDG_CFG_DIR"

CONFIG_DST="${RZDG_CFG_DIR}/${MODEL_NAME}_rzdg_real.py"
cp "$CONFIG_SRC" "$CONFIG_DST"
echo "[✓] Copied config to: $CONFIG_DST"

# ── Work directory ────────────────────────────────────────────────────────────
WORK_DIR="${SEG_DIR}/checkpoints/${MODEL_NAME}"
mkdir -p "$WORK_DIR"
echo "[✓] Checkpoints will be saved to: $WORK_DIR"

# ── Launch training ───────────────────────────────────────────────────────────
# Arguments:
#   $CONFIG_DST   — model config (dataset paths, architecture, training schedule)
#   --work-dir    — saves checkpoints (.pth) and JSON log every 'interval' iters
#   --seed 0      — fixes random seeds for reproducibility
#                   This includes torch, numpy, and Python's random module.
#                   WHY seed matters: the train/val split and data augmentation
#                   order must be the same across runs for fair comparison.

python "${MMSEG}/tools/train.py" \
    "$CONFIG_DST" \
    --work-dir "$WORK_DIR" \
    --seed 0

# ── Multi-GPU alternative (if you have multiple GPUs) ─────────────────────────
# Uncomment the following lines to use 2 GPUs (replaces the python line above).
# dist_train.sh <config> <num_gpus>
# "${MMSEG}/tools/dist_train.sh" \
#     "$CONFIG_DST" \
#     2 \
#     --work-dir "$WORK_DIR" \
#     --seed 0

echo ""
echo "=========================================================="
echo " Training complete. Results in:"
echo "   $WORK_DIR"
echo ""
echo " Checkpoints: ${WORK_DIR}/iter_*.pth"
echo " Log (JSON) : ${WORK_DIR}/*.log.json"
echo " Next steps :"
echo "   1. bash semantic_segmentation/evaluation/evaluate.sh ${MODEL_NAME}"
echo "   2. python semantic_segmentation/evaluation/compute_metrics.py --model ${MODEL_NAME}"
echo "=========================================================="
