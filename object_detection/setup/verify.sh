#!/usr/bin/env bash
# =============================================================================
# verify.sh — Checks that the rzdg_det environment is correctly installed.
#
# Usage:  conda activate rzdg_det && bash object_detection/setup/verify.sh
#
# Checks performed:
#   1. Confirms we are inside the 'rzdg_det' conda environment
#   2. Imports mmdet3d and prints its version
#   3. Imports torch and prints version + CUDA availability
#   4. Verifies mmcv-full is installed (not plain mmcv)
#   5. Verifies shapely is importable (needed for BEV IoU)
#   6. Checks that mmdetection3d/ directory exists at the expected path
# =============================================================================

set -e   # Exit on any failure

# ── Colour codes for readable output ─────────────────────────────────────────
GREEN='\033[0;32m'   # Green for PASS
RED='\033[0;31m'     # Red for FAIL
NC='\033[0m'         # No Colour — reset after each coloured line

PASS="${GREEN}[PASS]${NC}"
FAIL="${RED}[FAIL]${NC}"

# ── Check 1: Correct conda environment ───────────────────────────────────────
# $CONDA_DEFAULT_ENV is set by conda activate.
# If it's not 'rzdg_det' the user forgot to activate before running this script.
if [[ "$CONDA_DEFAULT_ENV" == "rzdg_det" ]]; then
    echo -e "$PASS Conda environment is 'rzdg_det'"
else
    echo -e "$FAIL Expected conda env 'rzdg_det', got '${CONDA_DEFAULT_ENV}'"
    echo "       Run: conda activate rzdg_det"
    exit 1
fi

# ── Check 2: mmdet3d importable + version ────────────────────────────────────
# We run Python in a subprocess with -c (command string).
# The 'python -c' approach exits with code 1 if the import fails,
# which causes 'set -e' to abort this script — so we catch it with || false.
MMDET3D_VER=$(python -c "import mmdet3d; print(mmdet3d.__version__)" 2>&1)
if [[ $? -eq 0 ]]; then
    echo -e "$PASS mmdet3d version: $MMDET3D_VER"
else
    echo -e "$FAIL Cannot import mmdet3d. Did 'pip install -e .' finish?"
    echo "       Error: $MMDET3D_VER"
    exit 1
fi

# ── Check 3: PyTorch version + CUDA availability ─────────────────────────────
# torch.cuda.is_available() returns True only if:
#   - A CUDA-capable GPU is present
#   - The NVIDIA driver is installed (≥515 for CUDA 11.7)
#   - PyTorch was built with CUDA (our +cu117 wheel guarantees this)
TORCH_INFO=$(python -c "
import torch
print(f'version={torch.__version__}')
print(f'cuda_available={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'gpu_name={torch.cuda.get_device_name(0)}')
    print(f'cuda_version={torch.version.cuda}')
" 2>&1)

if [[ $? -eq 0 ]]; then
    echo -e "$PASS PyTorch info:"
    echo "$TORCH_INFO" | while read line; do echo "         $line"; done
else
    echo -e "$FAIL Cannot import torch."
    exit 1
fi

# ── Check 4: mmcv-full (not plain mmcv) ──────────────────────────────────────
# mmcv-full exposes compiled ops under mmcv.ops.
# If only plain mmcv is installed, 'mmcv.ops' will raise ImportError.
MMCV_CHECK=$(python -c "
import mmcv
print(f'mmcv version: {mmcv.__version__}')
try:
    from mmcv.ops import DeformConv2d  # This op is only in mmcv-full
    print('mmcv-full ops: available')
except ImportError:
    print('mmcv-full ops: MISSING — plain mmcv installed, need mmcv-full')
    exit(1)
" 2>&1)

if [[ $? -eq 0 ]]; then
    echo -e "$PASS $MMCV_CHECK"
else
    echo -e "$FAIL $MMCV_CHECK"
    echo "       Run: pip install mmcv-full==1.7.2 -f <openmmlab url>"
    exit 1
fi

# ── Check 5: Shapely importable ───────────────────────────────────────────────
# Shapely is used in compute_ap.py for polygon intersection (BEV IoU).
SHAPELY_VER=$(python -c "import shapely; print(shapely.__version__)" 2>&1)
if [[ $? -eq 0 ]]; then
    echo -e "$PASS shapely version: $SHAPELY_VER"
else
    echo -e "$FAIL Cannot import shapely. Run: pip install shapely"
    exit 1
fi

# ── Check 6: mmdetection3d/ directory exists ─────────────────────────────────
# The training and evaluation scripts expect mmdetection3d/ to be present
# inside object_detection/.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OD_DIR="$(dirname "$SCRIPT_DIR")"
if [ -d "$OD_DIR/mmdetection3d" ]; then
    echo -e "$PASS mmdetection3d/ directory found at: $OD_DIR/mmdetection3d"
else
    echo -e "$FAIL mmdetection3d/ not found at $OD_DIR/mmdetection3d"
    echo "       Run install.sh first."
    exit 1
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "============================================"
echo " All checks PASSED. Ready for training."
echo " Next step:"
echo "   python object_detection/data/prepare_dataset.py \\"
echo "       --input_dir /path/to/RZDG-Real \\"
echo "       --output_dir object_detection/data/kitti"
echo "============================================"
