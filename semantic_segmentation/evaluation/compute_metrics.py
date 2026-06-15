#!/usr/bin/env python3
"""
compute_metrics.py — Compute segmentation metrics from scratch for RZDG-Real.

Usage:
    python semantic_segmentation/evaluation/compute_metrics.py \
        --model segformer \
        --pred_dir semantic_segmentation/results/segformer_preds \
        --gt_dir   semantic_segmentation/data/rzdg_seg/ann_dir/val

What this computes (all from scratch, no mmseg internals):
  - Per-class IoU  (Intersection over Union)
  - mIoU           (mean IoU over non-background classes)
  - Per-class Accuracy
  - mAcc           (mean Accuracy)
  - GPU inference time (with torch.cuda.synchronize)

Output:
    semantic_segmentation/results/<model>_metrics.json
    Formatted table printed to terminal (matches Table VII from the paper).

WHY re-implement metrics instead of using mmseg's output?
  Same reason as detection: transparency, debuggability, and full control over
  which classes are included in the mean (e.g. exclude background from mIoU).
"""

import argparse           # CLI parsing
import json               # Save results
import os                 # File operations
import sys                # sys.exit()
import time               # Timing
import numpy as np        # Array / matrix operations
from pathlib import Path  # Path handling
from PIL import Image     # Load prediction and GT masks
from tqdm import tqdm     # Progress bar

# ── Constants ─────────────────────────────────────────────────────────────────
NUM_CLASSES  = 3                                       # background, barrier, road_beacon
CLASS_NAMES  = ['background', 'barrier', 'road_beacon']
IGNORE_INDEX = 255   # Pixels with this value in GT are excluded from metrics
                     # (used for padded areas in mmseg's training pipeline)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Compute segmentation metrics for RZDG from scratch.'
    )
    parser.add_argument('--model', required=True,
                        choices=['deeplabv3plus', 'swin', 'segformer'],
                        help='Model name (for output file naming)')
    parser.add_argument('--pred_dir', required=True,
                        help='Directory of predicted mask PNGs from evaluate.sh')
    parser.add_argument('--gt_dir', required=True,
                        help='Directory of GT mask PNGs (ann_dir/val/)')
    parser.add_argument('--output_dir',
                        default='semantic_segmentation/results',
                        help='Directory to save JSON metrics')
    parser.add_argument('--ignore_background', action='store_true', default=True,
                        help='Exclude background (class 0) from mIoU and mAcc')
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def build_confusion_matrix(pred_mask: np.ndarray,
                            gt_mask:   np.ndarray,
                            num_classes: int) -> np.ndarray:
    """
    Build an N×N confusion matrix from a single prediction-GT pair.

    confusion[i, j] = number of pixels where:
        true class = i  AND  predicted class = j

    Diagonal (confusion[i, i]) = True Positives for class i.
    Off-diagonal (confusion[i, j], i≠j):
        confusion[i, j] = class i pixels predicted as j → False Negatives for i, False Positives for j.

    FAST IMPLEMENTATION using np.bincount:
      Instead of a Python loop over all pixels, we encode each pixel as a
      single integer:
          encoded = gt_flat * num_classes + pred_flat
      Then np.bincount counts how many times each integer appears.
      Reshaping the bincount output to (N, N) gives the confusion matrix.

    WHY bincount is fast:
      For a 1920×1200 image, there are 2.3M pixels. A Python loop would take
      ~2 seconds per image. bincount is a vectorised C operation — ~1 ms.

    Example (3 classes, 4 pixels):
      gt   = [0, 1, 1, 2]
      pred = [0, 1, 2, 2]
      encoded = [0*3+0, 1*3+1, 1*3+2, 2*3+2] = [0, 4, 5, 8]
      bincount([0,4,5,8], minlength=9) = [1,0,0, 0,1,1, 0,0,1]
      reshape(3,3):
          [[1, 0, 0],   ← 1 background pixel predicted correctly
           [0, 1, 1],   ← 1 barrier correct, 1 barrier predicted as beacon
           [0, 0, 1]]   ← 1 beacon predicted correctly

    Args:
        pred_mask:   (H, W) uint8 — predicted class IDs per pixel.
        gt_mask:     (H, W) uint8 — ground-truth class IDs per pixel.
        num_classes: Number of classes (N).

    Returns:
        confusion: ndarray (N, N) int64.
    """
    # Flatten 2D masks to 1D for vectorised operations
    pred_flat = pred_mask.flatten().astype(np.int64)   # (H*W,)
    gt_flat   = gt_mask.flatten().astype(np.int64)     # (H*W,)

    # Mask out ignore pixels (e.g. padding areas with value=255)
    valid = (gt_flat != IGNORE_INDEX) & \
            (gt_flat >= 0) & (gt_flat < num_classes) & \
            (pred_flat >= 0) & (pred_flat < num_classes)

    pred_flat = pred_flat[valid]   # Keep only valid pixels
    gt_flat   = gt_flat[valid]

    # Encode: each unique (gt, pred) pair maps to one integer in [0, N*N)
    encoded = gt_flat * num_classes + pred_flat   # (valid_pixels,)

    # Count how many times each encoded value appears
    confusion_flat = np.bincount(encoded, minlength=num_classes * num_classes)

    # Reshape to (N, N): confusion[i, j] = count of (gt=i, pred=j) pixels
    confusion = confusion_flat.reshape(num_classes, num_classes)
    return confusion.astype(np.int64)


def accumulate_confusion_matrix(pred_dir: Path,
                                 gt_dir:   Path,
                                 num_classes: int) -> np.ndarray:
    """
    Load all validation prediction-GT pairs and accumulate a global confusion matrix.

    WHY accumulate globally (not average per-image IoU)?
      Per-image IoU: compute IoU for each image, then take the mean.
      Global confusion matrix IoU: sum all pixels across all images, then compute IoU.

      These give DIFFERENT results when images have very different class distributions.
      Example: Image A has 1000 barrier pixels; Image B has 10.
        Per-image: IoU_A and IoU_B get equal weight → dominated by easy images.
        Global:    Image A contributes 100× more to the confusion matrix → reflects
                   actual pixel distribution in the real world.

      The paper uses the global approach (standard for mmseg and KITTI).

    Args:
        pred_dir:    Directory of prediction mask PNGs.
        gt_dir:      Directory of GT mask PNGs.
        num_classes: Number of classes.

    Returns:
        global_confusion: ndarray (N, N) int64 — accumulated over all val images.
    """
    global_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    # Match prediction files to GT files by stem (filename without extension)
    gt_files   = sorted(gt_dir.glob('*.png'))
    pred_stems = {p.stem: p for p in pred_dir.glob('*.png')}

    if len(gt_files) == 0:
        print(f"[ERROR] No GT masks found in {gt_dir}")
        sys.exit(1)

    missing_preds = 0

    print(f"[INFO] Accumulating confusion matrix over {len(gt_files)} images ...")
    for gt_path in tqdm(gt_files, desc='Confusion matrix'):
        stem = gt_path.stem

        # Find the matching prediction file
        pred_path = pred_stems.get(stem)
        if pred_path is None:
            # mmseg's show-dir saves predictions with suffixes like _pred.png
            # Try alternate naming conventions
            for suffix in ['_pred', '_seg', '']:
                alt_path = pred_dir / f"{stem}{suffix}.png"
                if alt_path.exists():
                    pred_path = alt_path
                    break

        if pred_path is None:
            print(f"  [WARN] No prediction found for GT: {gt_path.name}")
            missing_preds += 1
            continue

        # Load GT and prediction masks
        gt_mask   = np.array(Image.open(gt_path),   dtype=np.uint8)   # (H, W)
        pred_mask = np.array(Image.open(pred_path), dtype=np.uint8)   # (H, W)

        # Resize prediction to match GT if needed (mmseg may resize at inference)
        if gt_mask.shape != pred_mask.shape:
            pred_img  = Image.open(pred_path).resize(
                (gt_mask.shape[1], gt_mask.shape[0]),   # PIL uses (width, height)
                resample=Image.NEAREST   # NEAREST = no interpolation, preserves class IDs
            )
            pred_mask = np.array(pred_img, dtype=np.uint8)

        # Accumulate into the global confusion matrix
        frame_conf   = build_confusion_matrix(pred_mask, gt_mask, num_classes)
        global_confusion += frame_conf   # Element-wise addition

    if missing_preds > 0:
        print(f"[WARN] {missing_preds} GT images had no matching prediction")

    print(f"[INFO] Confusion matrix built. Total pixels: {global_confusion.sum():,}")
    return global_confusion


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: METRICS FROM CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def compute_iou_from_confusion(confusion_matrix: np.ndarray,
                                class_idx: int) -> float:
    """
    Compute IoU for a single class from the global confusion matrix.

    IoU (Intersection over Union) for class c:
        TP = confusion[c, c]      — pixels that ARE class c and PREDICTED as c
        FP = col_sum[c] - TP      — pixels predicted as c but actually another class
        FN = row_sum[c] - TP      — pixels that ARE class c but predicted as another class
        IoU = TP / (TP + FP + FN)

    Numerical example (from the docstring example above):
        confusion matrix (3 classes):
            [[1, 0, 0],
             [0, 1, 1],
             [0, 0, 1]]
        For class 1 (barrier):
            TP = confusion[1,1] = 1
            FP = col_sum[1] - TP = (0+1+0) - 1 = 0
            FN = row_sum[1] - TP = (0+1+1) - 1 = 1
            IoU = 1 / (1 + 0 + 1) = 0.5

    WHY TP / (TP + FP + FN)?
        The Jaccard Index (IoU) measures set overlap:
        IoU = |A ∩ B| / |A ∪ B|
        |A ∩ B| = TP  (pixels correctly predicted as class c)
        |A ∪ B| = TP + FP + FN  (all pixels related to class c)
        This is equivalent to the pixel-level Jaccard formula.

    Args:
        confusion_matrix: (N, N) global confusion matrix.
        class_idx:        Integer class index c.

    Returns:
        IoU ∈ [0, 1] for class c.
    """
    TP = confusion_matrix[class_idx, class_idx]          # True Positives (diagonal)
    FP = confusion_matrix[:, class_idx].sum() - TP       # Column sum minus TP
    FN = confusion_matrix[class_idx, :].sum() - TP       # Row sum minus TP

    denom = TP + FP + FN
    if denom == 0:
        return float('nan')   # Class not present in GT or predictions → undefined

    return float(TP) / float(denom)


def compute_accuracy_from_confusion(confusion_matrix: np.ndarray,
                                     class_idx: int) -> float:
    """
    Compute per-class accuracy (recall) from the confusion matrix.

    Per-class accuracy for class c:
        Accuracy = TP / (TP + FN) = TP / row_sum[c]
                 = "Of all GT pixels that ARE class c, what fraction did we predict correctly?"

    WHY accuracy ≠ IoU?
        Accuracy ignores False Positives.
        A model that predicts class c EVERYWHERE gets Accuracy=1.0 but IoU≈0
        (because FP = millions of background pixels predicted as c).
        IoU penalises both missed detections (FN) and hallucinations (FP).
        For rare classes like road_beacon, IoU is more informative than accuracy.

    Example:
        For class 1 (barrier) using the confusion above:
            TP = 1, FN = 1, row_sum = 2
            Accuracy = 1 / 2 = 0.50

    Args:
        confusion_matrix: (N, N) global confusion matrix.
        class_idx:        Integer class index.

    Returns:
        Accuracy ∈ [0, 1] for class c.
    """
    row_sum = confusion_matrix[class_idx, :].sum()   # All GT pixels of this class

    if row_sum == 0:
        return float('nan')   # Class absent from GT

    TP = confusion_matrix[class_idx, class_idx]
    return float(TP) / float(row_sum)


def compute_all_metrics(confusion_matrix: np.ndarray,
                         class_names: list,
                         ignore_background: bool = True) -> dict:
    """
    Compute per-class IoU, mIoU, per-class Accuracy, and mAcc.

    Args:
        confusion_matrix: (N, N) global confusion matrix.
        class_names:      List of class name strings.
        ignore_background: If True, exclude class 0 (background) from means.
                           WHY ignore? Background dominates the pixel count and
                           inflates mIoU/mAcc. The paper reports mIoU only over
                           foreground classes (barrier + road_beacon).

    Returns:
        Dict with keys:
            'per_class_iou':  {class_name: float}
            'per_class_acc':  {class_name: float}
            'mIoU':           float  (mean over non-background classes)
            'mAcc':           float  (mean over non-background classes)
    """
    n = len(class_names)

    per_class_iou = {}
    per_class_acc = {}

    for cls_idx, cls_name in enumerate(class_names):
        iou = compute_iou_from_confusion(confusion_matrix, cls_idx)
        acc = compute_accuracy_from_confusion(confusion_matrix, cls_idx)
        per_class_iou[cls_name] = round(iou * 100, 2) if not np.isnan(iou) else None
        per_class_acc[cls_name] = round(acc * 100, 2) if not np.isnan(acc) else None

    # mIoU: mean over non-background foreground classes
    start_idx = 1 if ignore_background else 0   # Skip index 0 (background)
    fg_ious = [
        compute_iou_from_confusion(confusion_matrix, i)
        for i in range(start_idx, n)
        if not np.isnan(compute_iou_from_confusion(confusion_matrix, i))
    ]
    fg_accs = [
        compute_accuracy_from_confusion(confusion_matrix, i)
        for i in range(start_idx, n)
        if not np.isnan(compute_accuracy_from_confusion(confusion_matrix, i))
    ]

    mIoU = float(np.mean(fg_ious)) if fg_ious else 0.0
    mAcc = float(np.mean(fg_accs)) if fg_accs else 0.0

    return {
        'per_class_iou': per_class_iou,
        'per_class_acc': per_class_acc,
        'mIoU':          round(mIoU * 100, 2),
        'mAcc':          round(mAcc * 100, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: INFERENCE TIMING
# ─────────────────────────────────────────────────────────────────────────────

def measure_inference_time(config_path: str,
                            checkpoint_path: str,
                            data_root: str,
                            num_runs: int = 100) -> tuple:
    """
    Load a segmentation model and measure GPU inference time.

    Uses torch.cuda.synchronize() before and after each forward pass for
    accurate GPU timing (same approach as detection measure_inference_time.py).

    WHY synchronize() is critical:
        GPU executes asynchronously. Without synchronize(), perf_counter()
        measures only the CPU kernel-launch time (~0.5 ms), not the actual
        GPU computation time (which could be 20-100 ms for large images).
        synchronize() blocks the CPU until the GPU finishes the current frame.

    Args:
        config_path:     Path to the mmseg config.
        checkpoint_path: Path to the trained .pth weights.
        data_root:       Root of the rzdg_seg dataset.
        num_runs:        Number of images to time.

    Returns:
        (mean_ms, std_ms)
    """
    try:
        import torch
        from mmseg.apis import init_segmentor, inference_segmentor
    except ImportError:
        print("[WARN] Cannot import mmseg/torch for timing. Skipping.")
        return None, None

    if not torch.cuda.is_available():
        print("[WARN] CUDA not available. Skipping GPU timing.")
        return None, None

    # Load model onto GPU
    model = init_segmentor(config_path, checkpoint_path, device='cuda:0')
    model.eval()

    # Collect validation image paths
    val_img_dir = Path(data_root) / 'img_dir' / 'val'
    img_paths   = sorted(val_img_dir.glob('*.png'))[:num_runs]

    if len(img_paths) == 0:
        print(f"[WARN] No images found in {val_img_dir}")
        return None, None

    # Warmup: run 10 passes to initialise CUDA kernels and memory allocators
    print(f"[INFO] Warming up GPU ({10} passes) ...")
    with torch.no_grad():
        for p in img_paths[:10]:
            _ = inference_segmentor(model, str(p))

    # Timed runs
    times_ms = []
    print(f"[INFO] Timing {len(img_paths)} inference passes ...")
    with torch.no_grad():
        for img_path in tqdm(img_paths, desc='Timing'):
            torch.cuda.synchronize()               # Wait for prior GPU work to finish
            t0 = time.perf_counter()               # Start clock

            _ = inference_segmentor(model, str(img_path))  # Queue GPU work

            torch.cuda.synchronize()               # Wait for THIS forward pass to finish
            t1 = time.perf_counter()               # Stop clock

            elapsed_ms = (t1 - t0) * 1000.0
            times_ms.append(elapsed_ms)

    mean_ms = float(np.mean(times_ms))
    std_ms  = float(np.std(times_ms))
    print(f"  Mean: {mean_ms:.2f} ms  Std: {std_ms:.2f} ms  FPS: {1000/mean_ms:.1f}")
    return mean_ms, std_ms


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics_table(metrics: dict, model_name: str):
    """
    Print a formatted metrics table matching Table VII from the paper.

    Format:
      Class        | IoU    | Accuracy
      barrier      | XX.XX% | XX.XX%
      road_beacon  | XX.XX% | XX.XX%
      ─────────────────────────────────
      mIoU         | XX.XX%
      mAcc         | XX.XX%
    """
    print(f"\n{'='*55}")
    print(f"  Table VII — {model_name.upper()} Segmentation Metrics (RZDG-Real)")
    print(f"{'='*55}")
    print(f"  {'Class':15s}  {'IoU':>8s}  {'Accuracy':>10s}")
    print(f"  {'-'*40}")

    for cls_name, iou_val in metrics['per_class_iou'].items():
        if cls_name == 'background':
            continue   # Background excluded from paper table
        acc_val = metrics['per_class_acc'].get(cls_name)
        iou_str = f"{iou_val:.2f}%" if iou_val is not None else "N/A"
        acc_str = f"{acc_val:.2f}%" if acc_val is not None else "N/A"
        print(f"  {cls_name:15s}  {iou_str:>8s}  {acc_str:>10s}")

    print(f"  {'-'*40}")
    print(f"  {'mIoU':15s}  {metrics['mIoU']:>7.2f}%")
    print(f"  {'mAcc':15s}  {metrics['mAcc']:>7.2f}%")
    print(f"{'='*55}\n")


def main():
    """Main entry point."""
    args = parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir   = Path(args.gt_dir)

    if not pred_dir.exists():
        print(f"[ERROR] Prediction directory not found: {pred_dir}")
        print(f"        Run evaluate.sh {args.model} first.")
        sys.exit(1)

    if not gt_dir.exists():
        print(f"[ERROR] GT directory not found: {gt_dir}")
        sys.exit(1)

    # ── Build global confusion matrix ─────────────────────────────────────────
    global_conf = accumulate_confusion_matrix(pred_dir, gt_dir, NUM_CLASSES)

    # ── Compute metrics ───────────────────────────────────────────────────────
    metrics = compute_all_metrics(
        global_conf,
        CLASS_NAMES,
        ignore_background=args.ignore_background
    )

    # ── Print table ───────────────────────────────────────────────────────────
    print_metrics_table(metrics, args.model)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.model}_metrics.json")

    output_data = {
        'model':      args.model,
        'class_names': CLASS_NAMES,
        'metrics':    metrics,
        'confusion_matrix': global_conf.tolist(),  # Save raw confusion for debugging
    }
    with open(out_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"[✓] Metrics saved: {out_path}")
    print(f"    Next: python semantic_segmentation/evaluation/generate_table.py")


if __name__ == '__main__':
    main()
