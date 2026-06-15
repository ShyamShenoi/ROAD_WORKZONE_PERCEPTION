#!/usr/bin/env bash
# =============================================================================
# train.sh — Train a 3D object detection model on RZDG-Real.
#
# Usage:
#   ./object_detection/training/train.sh <model_name>
#
# where <model_name> is one of:
#   smoke         — SMOKE monocular 3D detector (camera only)
#   pointpillars  — PointPillars LiDAR-only detector
#   mvxnet        — MVXNet camera+LiDAR fusion detector
#
# Run from the REPO ROOT (RZDG/ folder), NOT from inside training/.
#
# What this script does:
#   1. Activates the rzdg_det conda environment
#   2. Creates the rzdg config folder inside mmdetection3d/configs/rzdg/
#   3. Copies our custom config file into that folder
#   4. Launches single-GPU or multi-GPU training via mmdetection3d's tools
# =============================================================================

set -e   # Exit on first error so we don't silently continue with a wrong config

# ── Argument parsing ──────────────────────────────────────────────────────────
# $1 is the first argument passed to the script (model name)
MODEL_NAME="${1}"

# Validate: must be one of the three supported model names
if [[ "$MODEL_NAME" != "smoke" && \
      "$MODEL_NAME" != "pointpillars" && \
      "$MODEL_NAME" != "mvxnet" ]]; then
    echo "Usage: $0 <smoke|pointpillars|mvxnet>"
    echo ""
    echo "Example: $0 smoke"
    exit 1
fi

# ── Path setup ────────────────────────────────────────────────────────────────
# SCRIPT_DIR: absolute path to the training/ folder
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# OD_DIR: absolute path to object_detection/
OD_DIR="$(dirname "$SCRIPT_DIR")"
# MMDET3D: path to the cloned mmdetection3d repo
MMDET3D="${OD_DIR}/mmdetection3d"

echo "=== RZDG Object Detection Training ==="
echo "Model: $MODEL_NAME"
echo "mmdetection3d: $MMDET3D"

# ── Step 1: Activate conda environment ───────────────────────────────────────
# source conda.sh exposes the 'conda activate' command inside bash scripts.
# Without this, conda activate silently does nothing in a non-interactive shell.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rzdg_det
echo "[✓] Activated conda env: rzdg_det"

# ── Step 2: Locate the correct config file ────────────────────────────────────
# Our configs live at object_detection/configs/<model>/<model>_rzdg_real.py
# We map model name to config path:
case "$MODEL_NAME" in
    smoke)
        CONFIG_SRC="${OD_DIR}/configs/smoke/smoke_rzdg_real.py"
        ;;
    pointpillars)
        CONFIG_SRC="${OD_DIR}/configs/pointpillars/pointpillars_rzdg_real.py"
        ;;
    mvxnet)
        CONFIG_SRC="${OD_DIR}/configs/mvxnet/mvxnet_rzdg_real.py"
        ;;
esac

# Check the config file exists before proceeding
if [ ! -f "$CONFIG_SRC" ]; then
    echo "[ERROR] Config not found: $CONFIG_SRC"
    exit 1
fi
echo "[✓] Config: $CONFIG_SRC"

# ── Step 3: Copy config into mmdetection3d/configs/rzdg/ ─────────────────────
# WHY copy instead of using the original path?
#   mmdetection3d's _base_ inheritance resolves paths RELATIVE TO THE CONFIG FILE.
#   Our config uses:
#     _base_ = ['../../configs/smoke/...']
#   This only resolves correctly if our config is at:
#     mmdetection3d/configs/rzdg/<model>_rzdg_real.py
#   (two levels below mmdetection3d/configs/)
RZDG_CFG_DIR="${MMDET3D}/configs/rzdg"
mkdir -p "$RZDG_CFG_DIR"   # Create rzdg/ subfolder if it doesn't exist

CONFIG_DST="${RZDG_CFG_DIR}/${MODEL_NAME}_rzdg_real.py"
cp "$CONFIG_SRC" "$CONFIG_DST"
echo "[✓] Copied config to: $CONFIG_DST"

# ── Step 4: Work directory (where checkpoints and logs are saved) ─────────────
# We save to object_detection/checkpoints/<model_name>/ (outside mmdetection3d/)
# WHY outside? The mmdetection3d/ folder is in .gitignore, so checkpoints inside
# it would never be tracked. We want checkpoints in our own folder.
WORK_DIR="${OD_DIR}/checkpoints/${MODEL_NAME}"
mkdir -p "$WORK_DIR"
echo "[✓] Checkpoints will be saved to: $WORK_DIR"

# ── Step 5: Launch training ───────────────────────────────────────────────────
# We use the SINGLE-GPU launcher by default.
#
# Arguments:
#   $CONFIG_DST — path to the config file
#   --work-dir  — where to save checkpoints (.pth files) and log files (.json)
#   --seed 0    — fixes all random seeds (torch, numpy, python) for reproducibility.
#                 WHY seed 0? Ensures that two runs with the same data produce
#                 the same model, which is essential for fair comparison.

python "${MMDET3D}/tools/train.py" \
    "$CONFIG_DST" \
    --work-dir "$WORK_DIR" \
    --seed 0

# ── MULTI-GPU ALTERNATIVE (2× RTX 4090, as used in the paper) ─────────────────
# Uncomment these lines and comment the python line above to train with 2 GPUs.
# dist_train.sh takes: <config> <num_gpus>
#
# The --seed flag is NOT directly supported in dist_train.sh; instead, set it
# in the config file (seed=0 at the bottom of the config, or via --cfg-options).
#
# "${MMDET3D}/tools/dist_train.sh" \
#     "$CONFIG_DST" \
#     2 \
#     --work-dir "$WORK_DIR" \
#     --cfg-options 'seed=0'

echo ""
echo "=========================================================="
echo " Training complete. Results in:"
echo "   $WORK_DIR"
echo ""
echo " Checkpoints: ${WORK_DIR}/*.pth"
echo " Log (JSON) : ${WORK_DIR}/*.log.json  ← used by monitor_training.py"
echo " Next steps :"
echo "   1. bash object_detection/evaluation/evaluate.sh ${MODEL_NAME}"
echo "   2. python object_detection/evaluation/compute_ap.py --model ${MODEL_NAME}"
echo "=========================================================="
