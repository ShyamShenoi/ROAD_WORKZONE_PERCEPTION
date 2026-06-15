#!/usr/bin/env bash
# =============================================================================
# install.sh — One-shot environment setup for RZDG 3D Object Detection
#
# Usage:  bash object_detection/setup/install.sh
# Run from the REPO ROOT (i.e. the RZDG/ folder), NOT from inside setup/.
#
# What this script does:
#   1. Creates a conda environment called "rzdg_det" with Python 3.8
#   2. Installs PyTorch 1.13.1 with CUDA 11.7 support
#   3. Installs mmcv-full 1.7.2 (the "full" build includes CUDA ops like
#      deformable convolution that SMOKE and MVXNet need)
#   4. Clones mmdetection3d v1.0.0rc6 inside object_detection/
#   5. Installs mmdetection3d in editable mode (pip install -e .)
#   6. Installs utility packages used in our own scripts
#
# WHY these exact versions?
#   PyTorch 1.13.1 + CUDA 11.7 is the last stable pre-2.0 release that
#   mmdetection3d v1.0.0rc6 was tested against. Using PyTorch ≥2.0 with this
#   mmdetection3d version causes API breakage (e.g., removed deprecated
#   torch.cuda.amp APIs). mmcv-full 1.7.2 is pinned to match.
# =============================================================================

set -e   # Exit immediately if any command fails — prevents silent partial installs

# ── Step 0: Determine where this script lives so we can use absolute paths ───
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# SCRIPT_DIR is now the absolute path to object_detection/setup/
# We want to work relative to object_detection/, one level up.
OD_DIR="$(dirname "$SCRIPT_DIR")"
# OD_DIR = /path/to/RZDG/object_detection/

echo "=== RZDG Object Detection Setup ==="
echo "Working directory: $OD_DIR"

# ── Step 1: Create the conda environment ─────────────────────────────────────
# We use Python 3.8 because:
#   - mmdetection3d v1.0.0rc6 requires Python ≥3.7, ≤3.9
#   - Many scientific packages (spconv, open3d) have pre-built wheels for 3.8
#   - Python 3.10+ changed the 'collections' API, breaking older mmcv internals
conda create -n rzdg_det python=3.8 -y
echo "[✓] Conda env 'rzdg_det' created with Python 3.8"

# Activate the environment within this script.
# NOTE: 'conda activate' only works in interactive shells. In scripts we must
# source conda's shell functions first.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rzdg_det
echo "[✓] Activated conda env: rzdg_det"

# ── Step 2: Install PyTorch 1.13.1 with CUDA 11.7 ───────────────────────────
# WHY +cu117?  CUDA 11.7 matches RTX 40-series drivers (≥515.x).
# torchvision 0.14.1 is the companion package for PyTorch 1.13.1 — they must
# be installed together because torchvision links against PyTorch C++ libraries.
# torchaudio is included because some mmdet3d dependencies expect it even if we
# don't use audio features.
pip install torch==1.13.1+cu117 \
            torchvision==0.14.1+cu117 \
            torchaudio==0.13.1 \
            --extra-index-url https://download.pytorch.org/whl/cu117
echo "[✓] PyTorch 1.13.1+cu117 installed"

# ── Step 3: Install mmcv-full 1.7.2 ─────────────────────────────────────────
# WHY "full" (not "mmcv" plain)?
#   The plain 'mmcv' package contains only Python utilities (no CUDA ops).
#   'mmcv-full' compiles CUDA extensions: deformable convolution (used by SMOKE
#   and MVXNet feature extractors), rotated box NMS, sparse convolution wrappers.
#   Without these, importing mmdet3d models will raise ImportError at runtime.
#
# WHY this exact URL?
#   OpenMMLab hosts pre-compiled wheels per (torch version, CUDA version).
#   Building from source takes ~20 min and requires a CUDA compiler installed.
#   The URL format is: https://download.openmmlab.com/mmcv/dist/cu<CUDA>/<torch>/
pip install mmcv-full==1.7.2 \
    -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
echo "[✓] mmcv-full 1.7.2 installed"

# ── Step 4: Clone mmdetection3d v1.0.0rc6 ────────────────────────────────────
# We pin to tag v1.0.0rc6 because:
#   - It's the last version to use mmcv-full (later versions migrated to mmengine)
#   - The SMOKE, PointPillars, and MVXNet configs we use were written for this API
#   - git checkout on a tag gives a detached HEAD (read-only snapshot) — that's fine
#
# We clone INSIDE object_detection/ so the config paths (../configs/rzdg/) work.
# mmdetection3d/ is in .gitignore so it won't be committed to our repo.
if [ ! -d "$OD_DIR/mmdetection3d" ]; then
    git clone https://github.com/open-mmlab/mmdetection3d.git "$OD_DIR/mmdetection3d"
    cd "$OD_DIR/mmdetection3d"
    git checkout v1.0.0rc6     # Pin to exactly v1.0.0rc6 — any newer tag changes APIs
    cd "$OD_DIR"
    echo "[✓] mmdetection3d v1.0.0rc6 cloned"
else
    echo "[!] mmdetection3d already exists — skipping clone"
fi

# ── Step 5: Install mmdetection3d in editable mode ───────────────────────────
# 'pip install -e .' installs the package so Python can import 'mmdet3d'
# while the source files remain editable — useful if you want to inspect or
# patch mmdet3d internals without reinstalling.
# The setup.py also installs mmdet (2D detection base) and some C++ extensions.
cd "$OD_DIR/mmdetection3d"
pip install -e .
cd "$OD_DIR"
echo "[✓] mmdetection3d installed in editable mode"

# ── Step 6: Install our own utility packages ─────────────────────────────────
# open3d       — 3D point cloud visualisation (used in visualize_sample.py)
# numpy        — already pulled in by PyTorch, but pin here for safety
# matplotlib   — 2D plotting (loss curves, BEV plots)
# pandas       — reading/writing CSV result tables
# tqdm         — progress bars in long-running scripts
# scipy        — rotation matrix / quaternion utilities
# shapely      — 2D polygon intersection for BEV IoU computation (compute_ap.py)
pip install open3d numpy matplotlib pandas tqdm scipy shapely
echo "[✓] Utility packages installed"

# ── Done ─────────────────────────────────────────────────────────────────────
echo ""
echo "=========================================================="
echo " Installation complete."
echo " Activate the environment with:  conda activate rzdg_det"
echo " Then verify with:               bash object_detection/setup/verify.sh"
echo "=========================================================="
