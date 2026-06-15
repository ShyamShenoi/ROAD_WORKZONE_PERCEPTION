#!/usr/bin/env bash
# =============================================================================
# evaluate.sh — Run mmsegmentation evaluation for a trained RZDG model.
#
# Usage:
#   bash semantic_segmentation/evaluation/evaluate.sh <model_name>
#
# where <model_name> is: deeplabv3plus | swin | segformer
#
# What this script does:
#   1. Finds the latest checkpoint in checkpoints/<model>/
#   2. Runs mmsegmentation tools/test.py with --eval mIoU
#   3. Saves per-pixel prediction maps to results/<model>_preds/
#   4. Prints mmseg's built-in mIoU table to terminal
#
# After this, run compute_metrics.py to get our from-scratch confusion matrix.
# =============================================================================

set -e

MODEL_NAME="${1}"
if [[ "$MODEL_NAME" != "deeplabv3plus" && \
      "$MODEL_NAME" != "swin" && \
      "$MODEL_NAME" != "segformer" ]]; then
    echo "Usage: $0 <deeplabv3plus|swin|segformer>"
    exit 1
fi

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEG_DIR="$(dirname "$SCRIPT_DIR")"
MMSEG="${SEG_DIR}/mmsegmentation"

# ── Activate environment ─────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rzdg_seg
echo "[✓] Activated rzdg_seg"

# ── Find config ───────────────────────────────────────────────────────────────
CONFIG="${MMSEG}/configs/rzdg/${MODEL_NAME}_rzdg_real.py"
if [ ! -f "$CONFIG" ]; then
    echo "[ERROR] Config not found: $CONFIG"
    echo "        Run training/train.sh ${MODEL_NAME} first."
    exit 1
fi

# ── Find latest checkpoint ────────────────────────────────────────────────────
CKPT_DIR="${SEG_DIR}/checkpoints/${MODEL_NAME}"
if [ ! -d "$CKPT_DIR" ]; then
    echo "[ERROR] Checkpoint directory not found: $CKPT_DIR"
    exit 1
fi

# mmseg saves iteration-based checkpoints as iter_N.pth.
# Pick the most recently modified one.
CHECKPOINT=$(ls -t "${CKPT_DIR}"/*.pth 2>/dev/null | head -n 1)
if [ -z "$CHECKPOINT" ]; then
    echo "[ERROR] No .pth checkpoint found in $CKPT_DIR"
    exit 1
fi
echo "[✓] Using checkpoint: $CHECKPOINT"

# ── Output directories ────────────────────────────────────────────────────────
RESULTS_DIR="${SEG_DIR}/results"
PRED_DIR="${RESULTS_DIR}/${MODEL_NAME}_preds"   # Per-image prediction masks
mkdir -p "$PRED_DIR"

# ── Run evaluation ────────────────────────────────────────────────────────────
# --eval mIoU:
#   Tells mmseg to compute mean Intersection-over-Union on the val set.
#   mmseg builds a confusion matrix internally and reports per-class IoU
#   and accuracy. This is a cross-check against our from-scratch compute_metrics.py.
#
# --show-dir $PRED_DIR:
#   Saves per-image visualisations (image + prediction overlay) to the directory.
#   WHY save visualisations? Lets you eyeball model quality without running
#   a separate visualisation script. Critical for debugging failure cases.
#
# --opacity 0.5:
#   Semi-transparent overlay in the visualisations (same as visualize_sample.py).

python "${MMSEG}/tools/test.py" \
    "$CONFIG" \
    "$CHECKPOINT" \
    --eval mIoU \
    --show-dir "$PRED_DIR" \
    --opacity 0.5

echo ""
echo "=========================================================="
echo " Evaluation complete."
echo " Prediction visualisations: $PRED_DIR"
echo ""
echo " Next: compute metrics from scratch:"
echo "   python semantic_segmentation/evaluation/compute_metrics.py \\"
echo "       --model ${MODEL_NAME} \\"
echo "       --pred_dir ${PRED_DIR} \\"
echo "       --gt_dir semantic_segmentation/data/rzdg_seg/ann_dir/val"
echo "=========================================================="
