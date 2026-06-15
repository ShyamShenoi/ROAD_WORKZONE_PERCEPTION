#!/usr/bin/env bash
# =============================================================================
# evaluate.sh — Run mmdetection3d evaluation for a trained RZDG model.
#
# Usage:
#   bash object_detection/evaluation/evaluate.sh <model_name>
#
# where <model_name> is: smoke | pointpillars | mvxnet
#
# What this script does:
#   1. Finds the latest checkpoint .pth file in checkpoints/<model>/
#   2. Runs mmdetection3d's tools/test.py with --eval bbox
#   3. Saves raw predictions to results/<model>_raw.pkl
#   4. Prints the mmdetection3d built-in metric summary to console
#
# After this, run:
#   python object_detection/evaluation/compute_ap.py --model <model_name>
# to compute AP3D and APBEV from scratch using our own implementation.
# =============================================================================

set -e   # Exit on any error

MODEL_NAME="${1}"
if [[ "$MODEL_NAME" != "smoke" && \
      "$MODEL_NAME" != "pointpillars" && \
      "$MODEL_NAME" != "mvxnet" ]]; then
    echo "Usage: $0 <smoke|pointpillars|mvxnet>"
    exit 1
fi

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OD_DIR="$(dirname "$SCRIPT_DIR")"          # object_detection/
MMDET3D="${OD_DIR}/mmdetection3d"           # cloned repo

# ── Activate environment ─────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rzdg_det
echo "[✓] Activated rzdg_det"

# ── Find config ───────────────────────────────────────────────────────────────
# We use the config we copied into mmdetection3d/configs/rzdg/ during training.
# If training hasn't run yet, train.sh must be executed first.
CONFIG="${MMDET3D}/configs/rzdg/${MODEL_NAME}_rzdg_real.py"
if [ ! -f "$CONFIG" ]; then
    echo "[ERROR] Config not found: $CONFIG"
    echo "        Run training/train.sh ${MODEL_NAME} first."
    exit 1
fi

# ── Find latest checkpoint ────────────────────────────────────────────────────
# mmdetection3d saves checkpoints as epoch_N.pth.
# We pick the one with the highest epoch number as the "final" checkpoint.
CKPT_DIR="${OD_DIR}/checkpoints/${MODEL_NAME}"
if [ ! -d "$CKPT_DIR" ]; then
    echo "[ERROR] Checkpoint directory not found: $CKPT_DIR"
    exit 1
fi

# Use 'ls -t' (sort by modification time, newest first) to find the last .pth
# WHY modification time not filename? epoch numbers might not sort lexicographically
# (e.g. epoch_9.pth comes after epoch_10.pth alphabetically but not by epoch).
CHECKPOINT=$(ls -t "${CKPT_DIR}"/*.pth 2>/dev/null | head -n 1)
if [ -z "$CHECKPOINT" ]; then
    echo "[ERROR] No .pth checkpoint found in $CKPT_DIR"
    exit 1
fi
echo "[✓] Using checkpoint: $CHECKPOINT"

# ── Output paths ──────────────────────────────────────────────────────────────
RESULTS_DIR="${OD_DIR}/results"
mkdir -p "$RESULTS_DIR"
RAW_PKL="${RESULTS_DIR}/${MODEL_NAME}_raw.pkl"   # Raw prediction output from test.py

# ── Run evaluation ────────────────────────────────────────────────────────────
# Arguments explained:
#   $CONFIG      — the model config (tells test.py the dataset path, pipeline, etc.)
#   $CHECKPOINT  — the trained weights to load
#   --eval bbox  — compute 3D bounding box metrics (AP3D and APBEV).
#                  Internally calls KITTI's official evaluation, which outputs
#                  AP Easy / Moderate / Hard for each class.
#                  WHY --eval bbox not --eval mAP? 'bbox' triggers the KITTI-style
#                  evaluation which includes BEV AP, while 'mAP' uses COCO-style
#                  2D IoU evaluation (not what we want for 3D detection).
#   --out        — save raw predictions as a .pkl file for offline analysis.
#                  The .pkl contains a list of dicts, one per val frame, each with:
#                  'pts_bbox': {'boxes_3d', 'scores_3d', 'labels_3d'}
#   --show-dir   — optionally save visualisation images (commented out — slow)

python "${MMDET3D}/tools/test.py" \
    "$CONFIG" \
    "$CHECKPOINT" \
    --eval bbox \
    --out "$RAW_PKL"

# ── Visualisation (optional, slow) ────────────────────────────────────────────
# Uncomment to save per-frame prediction visualisations.
# This renders the predicted boxes on the image/BEV view.
#
# VIS_DIR="${OD_DIR}/results/${MODEL_NAME}_vis"
# python "${MMDET3D}/tools/test.py" \
#     "$CONFIG" \
#     "$CHECKPOINT" \
#     --show-dir "$VIS_DIR"

echo ""
echo "=========================================================="
echo " Evaluation complete."
echo " Raw predictions : $RAW_PKL"
echo ""
echo " Next: compute AP3D/APBEV from scratch:"
echo "   python object_detection/evaluation/compute_ap.py \\"
echo "       --model ${MODEL_NAME} \\"
echo "       --pred_pkl ${RAW_PKL} \\"
echo "       --data_root object_detection/data/kitti"
echo "=========================================================="
