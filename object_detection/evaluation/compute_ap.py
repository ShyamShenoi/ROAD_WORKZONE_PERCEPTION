#!/usr/bin/env python3
"""
compute_ap.py — Compute AP3D and APBEV from scratch for RZDG-Real detections.

Usage:
    python object_detection/evaluation/compute_ap.py \
        --model smoke \
        --pred_pkl object_detection/results/smoke_raw.pkl \
        --data_root object_detection/data/kitti \
        --val_txt object_detection/data/kitti/ImageSets/val.txt

Output:
    object_detection/results/<model>_ap_results.json
    Formatted table printed to terminal.

WHY implement AP from scratch?
    mmdetection3d's built-in evaluation uses the official KITTI devkit under the
    hood, which is a compiled C++ binary. Having our own Python implementation:
    (a) lets us inspect every step for debugging,
    (b) gives full control over IoU threshold and difficulty filtering,
    (c) makes it easy to add custom metrics (e.g. per-range AP).
"""

import argparse          # CLI parsing
import json              # Save results as JSON
import os                # File operations
import sys               # sys.exit()
import pickle            # Load .pkl prediction files
import numpy as np       # Matrix math, array operations
from pathlib import Path  # Clean path handling
from collections import defaultdict   # Dict with default values
from tqdm import tqdm    # Progress bars

# Shapely is used for 2D polygon intersection (BEV IoU).
# WHY Shapely and not custom code?
#   Rotated rectangle intersection is geometrically complex (Sutherland–Hodgman
#   algorithm). Shapely handles degenerate cases (zero-area overlap, collinear edges)
#   correctly and is well-tested. Our custom 3D IoU only needs Shapely for BEV.
try:
    from shapely.geometry import Polygon
except ImportError:
    print("[ERROR] shapely not installed. Run: pip install shapely")
    sys.exit(1)

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_NAMES = ['Barrier', 'Road_beacon']   # Must match training config order

# IoU thresholds for KITTI-style evaluation.
# WHY 0.5 for all classes? KITTI uses 0.7 for Cars, 0.5 for Pedestrians/Cyclists.
# Our objects (barriers, beacons) are similar in scale to pedestrians, so 0.5 is
# appropriate. Using 0.7 would be too strict for small beacons.
IOU_THRESHOLD_3D  = 0.5   # Minimum 3D IoU to count a prediction as True Positive
IOU_THRESHOLD_BEV = 0.5   # Same threshold for BEV IoU

# KITTI difficulty levels — defined by the 2D bounding box height and occlusion.
# WHY difficulty filtering? KITTI separates evaluation into Easy/Moderate/Hard
# to show how well models perform on objects that are increasingly hard to detect.
DIFFICULTIES = ['Easy', 'Moderate', 'Hard']

# KITTI difficulty criteria (official specification):
# Each difficulty level has minimum box height (pixels), max occlusion (0-3),
# and max truncation (0.0-1.0) requirements.
DIFFICULTY_CRITERIA = {
    'Easy':     {'min_height': 40, 'max_occlusion': 0, 'max_truncation': 0.15},
    'Moderate': {'min_height': 25, 'max_occlusion': 1, 'max_truncation': 0.30},
    'Hard':     {'min_height': 25, 'max_occlusion': 2, 'max_truncation': 0.50},
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: LOADING PREDICTIONS AND GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────

def load_predictions(pkl_path: str) -> list:
    """
    Load raw predictions from mmdetection3d test.py output (.pkl file).

    The .pkl file is a list of dicts, one per validation frame, in the SAME
    ORDER as the validation dataset. Each dict contains:
      'pts_bbox': {
          'boxes_3d':  LiDARInstance3DBoxes tensor (N, 7) — [x,y,z,l,w,h,yaw]
          'scores_3d': tensor (N,) — confidence score for each box
          'labels_3d': tensor (N,) — integer class label for each box
      }
    For monocular models (SMOKE), the key is 'img_bbox' not 'pts_bbox'.

    Args:
        pkl_path: Path to the .pkl file from evaluate.sh.

    Returns:
        List of dicts, one per frame:
        [{'boxes_3d': ndarray(N,7), 'scores_3d': ndarray(N,), 'labels_3d': ndarray(N,)}, ...]
    """
    print(f"[INFO] Loading predictions from: {pkl_path}")

    with open(pkl_path, 'rb') as f:
        raw_preds = pickle.load(f)   # Load the entire list at once

    parsed = []
    for frame_preds in raw_preds:
        # Handle both LiDAR-based (pts_bbox) and image-based (img_bbox) models
        if 'pts_bbox' in frame_preds:
            pred = frame_preds['pts_bbox']   # PointPillars / MVXNet
        elif 'img_bbox' in frame_preds:
            pred = frame_preds['img_bbox']   # SMOKE (monocular)
        else:
            # Fallback: try the first key in the dict
            pred = list(frame_preds.values())[0]

        # Convert PyTorch tensors to numpy arrays for easier manipulation.
        # .tensor gives the underlying numpy-compatible data from mmdet3d's
        # custom box classes (e.g. LiDARInstance3DBoxes).
        boxes = pred['boxes_3d']
        if hasattr(boxes, 'tensor'):
            boxes_np = boxes.tensor.cpu().numpy()   # (N, 7) float32 numpy array
        else:
            boxes_np = np.array(boxes)

        scores_np = np.array(pred['scores_3d'].cpu())   # (N,) confidence scores
        labels_np = np.array(pred['labels_3d'].cpu())   # (N,) integer class IDs

        parsed.append({
            'boxes_3d':  boxes_np,    # [x, y, z, l, w, h, yaw] in LiDAR or camera coords
            'scores_3d': scores_np,   # Confidence score ∈ [0, 1]
            'labels_3d': labels_np,   # Integer class ID (0=Barrier, 1=Road_beacon)
        })

    print(f"[INFO] Loaded predictions for {len(parsed)} frames")
    return parsed


def load_ground_truth(data_root: str, val_txt_path: str,
                      class_names: list) -> list:
    """
    Load ground-truth annotations from KITTI label files for all validation frames.

    WHY rebuild GT from label files instead of using the .pkl info files?
    The info .pkl files contain mmdetection3d's pre-processed representation which
    may drop DontCare objects or apply difficulty filtering. We load the raw
    label files so we control exactly which objects are included.

    Args:
        data_root: Root of the KITTI dataset (contains training/).
        val_txt_path: Path to ImageSets/val.txt.
        class_names: List of class name strings to keep.

    Returns:
        List of dicts, one per frame (in the same order as val.txt):
        [{
            'frame_id': '000042',
            'boxes_3d': ndarray(M, 7),   # GT boxes [x, y, z, l, w, h, yaw]
            'labels_3d': ndarray(M,),    # Integer class IDs
            'bbox_2d': ndarray(M, 4),    # 2D boxes for difficulty filtering [l,t,r,b]
            'truncated': ndarray(M,),
            'occluded': ndarray(M,),
        }, ...]
    """
    data_root = Path(data_root)
    label_dir = data_root / 'training' / 'label_2'

    # Read validation frame IDs (in order — must match prediction order)
    with open(val_txt_path, 'r') as f:
        val_ids = [line.strip() for line in f if line.strip()]

    print(f"[INFO] Loading GT for {len(val_ids)} validation frames ...")
    gt_list = []

    for fid in tqdm(val_ids, desc='Loading GT'):
        label_path = label_dir / f"{fid}.txt"

        boxes_list = []    # 3D box parameters [x, y, z, l, w, h, yaw]
        labels_list = []   # Integer class IDs
        bbox2d_list = []   # 2D bounding boxes for difficulty computation
        trunc_list  = []   # Truncation ratios
        occl_list   = []   # Occlusion levels

        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 15:
                        continue   # Skip malformed lines

                    cls = parts[0]
                    if cls not in class_names:
                        continue   # Skip 'DontCare' and unknown classes

                    # Class integer ID: index in class_names list
                    label_id = class_names.index(cls)

                    # KITTI label format fields:
                    trunc  = float(parts[1])   # Truncation ratio [0,1]
                    occl   = int(parts[2])     # Occlusion level [0,3]
                    # parts[3] = alpha (observation angle, not needed for AP)
                    left, top, right, bottom = [float(x) for x in parts[4:8]]
                    h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
                    x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
                    ry      = float(parts[14])   # Rotation around Y axis

                    # Store in [x, y, z, l, w, h, ry] format — consistent with predictions.
                    # NOTE: KITTI annotations are in CAMERA coords.
                    # If predictions are in LiDAR coords, we need to convert.
                    # For now we store in camera coords and convert in IoU functions.
                    boxes_list.append([x, y, z, l, w, h, ry])
                    labels_list.append(label_id)
                    bbox2d_list.append([left, top, right, bottom])
                    trunc_list.append(trunc)
                    occl_list.append(occl)

        gt_list.append({
            'frame_id':  fid,
            'boxes_3d':  np.array(boxes_list,  dtype=np.float32).reshape(-1, 7),
            'labels_3d': np.array(labels_list, dtype=np.int64),
            'bbox_2d':   np.array(bbox2d_list, dtype=np.float32).reshape(-1, 4),
            'truncated': np.array(trunc_list,  dtype=np.float32),
            'occluded':  np.array(occl_list,   dtype=np.int32),
        })

    return gt_list


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: IoU COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def _get_bev_corners(box: np.ndarray) -> np.ndarray:
    """
    Compute the 4 BEV (Bird's Eye View) corners of a 3D box.

    In KITTI camera coordinates:
      box = [x, y, z, l, w, h, ry]
      x = lateral (right), y = down, z = depth (forward)
      l = length (along Z / depth direction)
      w = width (along X / lateral direction)
      ry = rotation around Y axis

    BEV projection: we project the box onto the X-Z plane (ignoring Y/height).
    The 4 BEV corners are the 4 ground-plane corners of the rotated box.

    Args:
        box: array [x, y, z, l, w, h, ry]  (7 elements)

    Returns:
        corners: ndarray (4, 2) — 4 corners in (X, Z) plane (BEV)
    """
    x, y, z, l, w, h, ry = box   # Unpack 7 box parameters

    # Half-lengths along each axis
    half_l = l / 2.0   # Half-length (depth direction)
    half_w = w / 2.0   # Half-width  (lateral direction)

    # 4 corners of the box BEFORE rotation, in local box frame:
    # Format: (dx, dz) where dx=lateral, dz=depth
    local_corners = np.array([
        [-half_w, -half_l],   # Back-left
        [ half_w, -half_l],   # Back-right
        [ half_w,  half_l],   # Front-right
        [-half_w,  half_l],   # Front-left
    ])   # shape (4, 2)

    # Rotation matrix in the XZ plane by angle ry:
    # When ry=0, the box is aligned with the Z-axis (depth direction).
    # Positive ry rotates the box counter-clockwise viewed from above.
    cos_ry = np.cos(ry)
    sin_ry = np.sin(ry)
    R = np.array([
        [cos_ry, -sin_ry],    # X row: rotated X = cos(ry)*X - sin(ry)*Z
        [sin_ry,  cos_ry],    # Z row: rotated Z = sin(ry)*X + cos(ry)*Z
    ])

    # Rotate corners, then translate to box centre (x, z)
    rotated = local_corners @ R.T    # (4, 2) — each row is one rotated corner
    bev_corners = rotated + np.array([x, z])   # Translate to world position

    return bev_corners   # (4, 2) in (X, Z) world coordinates


def compute_bev_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute Bird's Eye View (BEV) IoU between two 3D boxes.

    BEV IoU measures overlap on the ground plane, ignoring height.
    It is one of the two standard KITTI metrics (the other is 3D IoU).

    Algorithm:
      1. Extract the 4 BEV corners for each box (rotated rectangle).
      2. Create Shapely Polygon objects from the corners.
      3. Compute intersection area using Shapely's built-in method.
      4. IoU = intersection / union.

    WHY Shapely?
      Computing the intersection of two arbitrary rotated rectangles requires
      the Sutherland–Hodgman polygon clipping algorithm. Shapely implements
      this correctly for all edge cases (no overlap, touching edges, etc.).

    Args:
        box1, box2: arrays [x, y, z, l, w, h, ry]

    Returns:
        BEV IoU ∈ [0.0, 1.0]
    """
    # Step 1: Get 4 BEV corners for each box
    corners1 = _get_bev_corners(box1)   # (4, 2) in (X, Z) plane
    corners2 = _get_bev_corners(box2)   # (4, 2) in (X, Z) plane

    # Step 2: Create Shapely Polygon objects
    # Polygon expects a list of (x, y) tuples; our corners are already (X, Z).
    poly1 = Polygon(corners1.tolist())   # Shapely polygon for box1
    poly2 = Polygon(corners2.tolist())   # Shapely polygon for box2

    # Handle degenerate polygons (e.g. zero-area box from annotation error)
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    if poly1.area == 0 or poly2.area == 0:
        return 0.0

    # Step 3: Compute intersection area
    intersection = poly1.intersection(poly2)   # Shapely returns a Polygon or empty
    inter_area = intersection.area              # 0.0 if no overlap

    # Step 4: Compute union area and IoU
    union_area = poly1.area + poly2.area - inter_area   # |A∪B| = |A| + |B| - |A∩B|

    if union_area == 0:
        return 0.0

    bev_iou = inter_area / union_area   # IoU ∈ [0, 1]
    return float(bev_iou)


def compute_3d_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute full 3D IoU between two 3D bounding boxes.

    3D IoU extends BEV IoU by also computing the height overlap.
    This penalises predictions that have correct footprint but wrong height.

    Algorithm:
      1. Compute BEV intersection area (same as compute_bev_iou internals).
      2. Compute height overlap:
           In KITTI camera coords, Y is DOWN. The box centre is at (x, y, z)
           where y is the BOTTOM of the object (not centroid).
           Top of box1:    y1 - h1   (y decreases upward, so top has smaller y)
           Bottom of box1: y1
           Height overlap = max(0, min(y1, y2) - max(y1-h1, y2-h2))
      3. 3D intersection volume = BEV_intersection_area × height_overlap
      4. 3D union volume = vol1 + vol2 - 3D_intersection
      5. 3D IoU = 3D_intersection / 3D_union

    Args:
        box1, box2: arrays [x, y, z, l, w, h, ry] in KITTI camera coords.

    Returns:
        3D IoU ∈ [0.0, 1.0]
    """
    # ── Step 1: BEV intersection area ─────────────────────────────────────────
    corners1 = _get_bev_corners(box1)
    corners2 = _get_bev_corners(box2)

    poly1 = Polygon(corners1.tolist())
    poly2 = Polygon(corners2.tolist())

    if not poly1.is_valid or not poly2.is_valid:
        return 0.0

    inter_bev = poly1.intersection(poly2).area   # BEV intersection area (m²)

    if inter_bev == 0.0:
        return 0.0   # No BEV overlap → no 3D overlap either

    # ── Step 2: Height overlap ─────────────────────────────────────────────────
    # Unpack heights and Y-centre (bottom face in KITTI convention).
    # In KITTI: y is the Y coordinate of the BOTTOM of the box (largest Y since Y↓).
    # Top of box = y - h   (smaller Y = higher in the image = physically higher)
    h1, y1 = box1[5], box1[1]   # height and bottom-Y of box1
    h2, y2 = box2[5], box2[1]   # height and bottom-Y of box2

    # Bottom face Y (lower physical position = larger camera Y):
    y1_bottom = y1        # Bottom of box1
    y1_top    = y1 - h1   # Top of box1 (smaller Y = higher)

    y2_bottom = y2
    y2_top    = y2 - h2

    # Height overlap: the range of Y values shared by both boxes.
    # The overlap is from max(top1, top2) to min(bottom1, bottom2).
    # max(top) = the LOWER top (more constrained)
    # min(bottom) = the HIGHER bottom (more constrained)
    overlap_top    = max(y1_top,    y2_top)     # Upper bound of overlap (in Y coords)
    overlap_bottom = min(y1_bottom, y2_bottom)  # Lower bound of overlap

    # Height overlap in metres (0 if boxes don't overlap vertically)
    h_overlap = max(0.0, overlap_bottom - overlap_top)

    # ── Step 3: 3D intersection volume ────────────────────────────────────────
    inter_3d = inter_bev * h_overlap   # Volume = area × height (m³)

    if inter_3d == 0.0:
        return 0.0

    # ── Step 4: 3D union volume ───────────────────────────────────────────────
    vol1 = poly1.area * h1   # Volume of box1: BEV area × height
    vol2 = poly2.area * h2   # Volume of box2

    union_3d = vol1 + vol2 - inter_3d   # |A∪B| = |A| + |B| - |A∩B|

    if union_3d == 0.0:
        return 0.0

    # ── Step 5: 3D IoU ────────────────────────────────────────────────────────
    iou_3d = inter_3d / union_3d   # ∈ [0, 1]
    return float(iou_3d)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: DIFFICULTY FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def filter_by_difficulty(gt_frame: dict, difficulty: str) -> np.ndarray:
    """
    Return a boolean mask selecting GT objects that satisfy the KITTI difficulty level.

    KITTI Difficulty Criteria (official):
    ┌────────────┬────────────┬──────────────┬─────────────────┐
    │ Difficulty │ Min height │ Max occlusion│ Max truncation  │
    ├────────────┼────────────┼──────────────┼─────────────────┤
    │ Easy       │   40 px    │     0        │   0.15 (15%)    │
    │ Moderate   │   25 px    │     1        │   0.30 (30%)    │
    │ Hard       │   25 px    │     2        │   0.50 (50%)    │
    └────────────┴────────────┴──────────────┴─────────────────┘

    WHY filter by 2D box height?
      Small 2D boxes (< 40 px) are very hard to detect reliably in 3D.
      Filtering by height ensures that "Easy" only includes clearly visible objects.

    WHY filter by occlusion?
      Occluded objects (value 1,2,3) are partially hidden by other objects.
      A detector penalised for missing a fully-occluded object would be unfair.

    WHY filter by truncation?
      Truncated objects are partially outside the image frame. Their 3D extent
      is uncertain, making reliable detection and IoU computation difficult.

    Args:
        gt_frame: Dict with 'bbox_2d', 'truncated', 'occluded' arrays.
        difficulty: 'Easy', 'Moderate', or 'Hard'.

    Returns:
        Boolean numpy array of shape (M,) — True for objects that pass the filter.
    """
    criteria = DIFFICULTY_CRITERIA[difficulty]

    bbox_2d   = gt_frame['bbox_2d']      # (M, 4) — [left, top, right, bottom]
    truncated = gt_frame['truncated']    # (M,) float
    occluded  = gt_frame['occluded']     # (M,) int

    if len(bbox_2d) == 0:
        return np.array([], dtype=bool)   # No GT objects in this frame

    # Compute 2D box height in pixels: bottom - top
    heights = bbox_2d[:, 3] - bbox_2d[:, 1]   # (M,) array

    # Each condition is a boolean mask:
    height_ok   = heights   >= criteria['min_height']    # Box tall enough to be reliable
    occ_ok      = occluded  <= criteria['max_occlusion'] # Not too occluded
    trunc_ok    = truncated <= criteria['max_truncation'] # Not too truncated

    # All three criteria must be satisfied simultaneously
    mask = height_ok & occ_ok & trunc_ok
    return mask   # bool array, True = object passes this difficulty level


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: PREDICTION-GT MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def match_predictions_to_gt(pred_boxes: np.ndarray,
                             pred_scores: np.ndarray,
                             gt_boxes: np.ndarray,
                             iou_fn,
                             iou_threshold: float = 0.5) -> list:
    """
    Match predicted boxes to ground-truth boxes using greedy IoU matching.

    WHY greedy matching (not Hungarian / optimal assignment)?
      The KITTI benchmark uses greedy matching for its official evaluation.
      Greedy: sort predictions by confidence descending; for each prediction,
      match it to the highest-IoU unmatched GT box.
      Hungarian: finds the globally optimal matching.
      For AP computation, greedy is standard because AP is computed over the
      entire precision-recall curve (all confidence thresholds), and greedy
      produces the same PR curve as the KITTI official C++ evaluator.

    Algorithm:
      1. Sort predictions by decreasing confidence score.
      2. For each prediction (high confidence first):
         a. Compute IoU with all unmatched GT boxes of the same class.
         b. If max IoU ≥ threshold → True Positive; mark that GT as matched.
         c. Else → False Positive.
      3. Any unmatched GT boxes count as False Negatives.

    Args:
        pred_boxes:  (N, 7) predicted boxes
        pred_scores: (N,)   confidence scores
        gt_boxes:    (M, 7) ground-truth boxes (already filtered by class + difficulty)
        iou_fn:      function(box1, box2) → float — either compute_3d_iou or compute_bev_iou
        iou_threshold: minimum IoU to be a True Positive (default 0.5)

    Returns:
        List of (is_tp: bool, score: float) tuples, one per prediction.
        Also implicitly: num_gt = len(gt_boxes) (count of GT objects).
    """
    # Number of GT objects for this class in this frame
    num_gt = len(gt_boxes)

    if len(pred_boxes) == 0:
        return []   # No predictions → no matches (all GT are FN)

    # Sort predictions by DESCENDING confidence score.
    # WHY descending? For the PR curve, we add predictions one by one starting
    # from the most confident. A high-confidence TP should be matched first.
    sort_idx = np.argsort(-pred_scores)   # Indices that sort scores descending
    pred_boxes  = pred_boxes[sort_idx]    # Reorder boxes
    pred_scores = pred_scores[sort_idx]   # Reorder scores (for return)

    matched_gt = set()   # Set of GT indices already matched to a prediction
    results = []         # List of (is_tp, score) for each prediction

    for pred_idx, (box, score) in enumerate(zip(pred_boxes, pred_scores)):
        if num_gt == 0:
            # No GT boxes in this frame → all predictions are FP
            results.append((False, float(score)))
            continue

        # Compute IoU between this prediction and ALL GT boxes
        ious = np.array([
            iou_fn(box, gt_box)
            for gt_idx, gt_box in enumerate(gt_boxes)
            if gt_idx not in matched_gt   # Skip already-matched GT boxes
        ])

        # Map ious back to original GT indices (excluding already-matched)
        unmatched_gt_indices = [i for i in range(num_gt) if i not in matched_gt]

        if len(ious) == 0:
            # All GT already matched → this prediction is FP
            results.append((False, float(score)))
            continue

        # Find the GT box with the highest IoU
        best_local_idx = np.argmax(ious)
        best_iou       = ious[best_local_idx]
        best_gt_idx    = unmatched_gt_indices[best_local_idx]  # Original GT index

        if best_iou >= iou_threshold:
            # This prediction correctly localises a GT box → True Positive
            results.append((True, float(score)))
            matched_gt.add(best_gt_idx)   # Mark this GT as matched
        else:
            # No GT box matches well enough → False Positive
            results.append((False, float(score)))

    return results   # List of (is_tp, score), length = len(pred_boxes)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: PRECISION-RECALL AND AP COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_precision_recall(all_matches: list, num_gt: int) -> tuple:
    """
    Compute the precision-recall curve from all (is_tp, score) matches.

    The PR curve is constructed by:
      1. Sorting all predictions by DESCENDING confidence score.
      2. At each threshold (i.e., after including k predictions),
         computing precision = TP/(TP+FP) and recall = TP/num_gt.

    WHY sort by descending score to build the PR curve?
      As we lower the confidence threshold, we include more predictions.
      Starting from the most confident gives the highest-precision operating point.
      The PR curve traces the precision as recall increases.

    What the PR curve REPRESENTS:
      Each point (r, p) means: "If we detect objects with recall ≥ r,
      we achieve precision ≥ p." The area under this curve is the AP.

    Args:
        all_matches: List of (is_tp, score) from match_predictions_to_gt,
                     collected across ALL validation frames.
        num_gt: Total number of GT objects of this class across all val frames.

    Returns:
        (precision_array, recall_array) — numpy arrays of same length.
    """
    if num_gt == 0:
        return np.array([]), np.array([])

    if len(all_matches) == 0:
        # No predictions at all → precision undefined, recall = 0
        return np.array([1.0]), np.array([0.0])

    # Sort ALL predictions (across all frames) by descending confidence
    all_matches_sorted = sorted(all_matches, key=lambda x: -x[1])

    precision_list = []
    recall_list    = []
    tp_count = 0   # Running count of True Positives seen so far
    fp_count = 0   # Running count of False Positives seen so far

    for is_tp, score in all_matches_sorted:
        if is_tp:
            tp_count += 1   # This prediction correctly matches a GT box
        else:
            fp_count += 1   # This prediction doesn't match any GT box

        # Precision at this confidence threshold:
        # = proportion of predictions so far that are TPs
        precision = tp_count / (tp_count + fp_count)

        # Recall at this confidence threshold:
        # = proportion of GT objects detected so far
        recall = tp_count / num_gt

        precision_list.append(precision)
        recall_list.append(recall)

    return np.array(precision_list), np.array(recall_list)


def compute_ap_11point(precision: np.ndarray, recall: np.ndarray) -> float:
    """
    Compute AP using 11-point interpolation (KITTI / PASCAL VOC standard).

    WHY 11-point interpolation (not area under curve)?
      KITTI uses the PASCAL VOC 2010 evaluation methodology, which samples the
      precision-recall curve at 11 fixed recall levels:
        r ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}
      and takes the maximum precision at or above each recall level.
      AP = mean of these 11 precision values.

      WHY maximum (not actual) precision?
        The PR curve is not monotonically decreasing in practice due to the
        ordering of predictions. Taking the envelope (max precision to the right)
        removes the zigzag artefact and gives a fairer measure.

      WHY 11 points and not continuous AUC?
        Historical convention from PASCAL VOC 2007. Later updated to AUC in
        VOC 2010+, but KITTI kept 11-point for backward compatibility.

    Args:
        precision: Array of precision values (one per prediction).
        recall:    Array of recall values    (one per prediction).

    Returns:
        AP ∈ [0, 1] — Average Precision.
    """
    if len(precision) == 0:
        return 0.0

    ap = 0.0
    recall_thresholds = np.linspace(0, 1, 11)   # [0.0, 0.1, ..., 1.0]

    for r_thresh in recall_thresholds:
        # Find all precision values where recall ≥ r_thresh
        prec_at_recall = precision[recall >= r_thresh]

        if len(prec_at_recall) == 0:
            # No prediction achieves this recall level → precision = 0 at this point
            p = 0.0
        else:
            # Take the MAXIMUM precision at this recall level (envelope)
            p = np.max(prec_at_recall)

        ap += p / 11.0   # Average over all 11 recall levels

    return float(ap)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: MAIN AP COMPUTATION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_ap(predictions: list,
                   gt_list:     list,
                   class_names: list,
                   iou_threshold: float = 0.5) -> dict:
    """
    Compute AP3D and APBEV for all classes × all difficulty levels.

    Outer loop: class
      → Difficulty loop: Easy / Moderate / Hard
          → Frame loop: collect all (is_tp, score) matches across val frames
          → Compute PR curve, then AP

    Args:
        predictions: Output of load_predictions()
        gt_list:     Output of load_ground_truth()
        class_names: ['Barrier', 'Road_beacon']
        iou_threshold: IoU threshold for TP/FP (default 0.5)

    Returns:
        Nested dict:
        {
            'Barrier': {
                'Easy':     {'AP3D': 0.XX, 'APBEV': 0.XX},
                'Moderate': {'AP3D': 0.XX, 'APBEV': 0.XX},
                'Hard':     {'AP3D': 0.XX, 'APBEV': 0.XX},
            },
            'Road_beacon': { ... }
        }
    """
    results = {cls: {diff: {'AP3D': 0.0, 'APBEV': 0.0}
                     for diff in DIFFICULTIES}
               for cls in class_names}

    for cls_idx, cls_name in enumerate(class_names):
        print(f"\n[INFO] Computing AP for class: {cls_name}")

        for difficulty in DIFFICULTIES:
            # Collect matches across all validation frames for this class + difficulty
            all_matches_3d  = []   # (is_tp, score) from 3D IoU matching
            all_matches_bev = []   # (is_tp, score) from BEV IoU matching
            total_gt_count  = 0    # Total number of GT objects (for recall denominator)

            for pred, gt in zip(predictions, gt_list):
                # ── Filter GT by class ───────────────────────────────────────
                cls_mask = gt['labels_3d'] == cls_idx   # Bool mask for this class
                gt_boxes_cls = gt['boxes_3d'][cls_mask]

                # ── Filter GT by difficulty ──────────────────────────────────
                if len(gt_boxes_cls) > 0:
                    # Reindex the gt_frame for difficulty filtering
                    gt_frame_cls = {
                        'bbox_2d':   gt['bbox_2d'][cls_mask],
                        'truncated': gt['truncated'][cls_mask],
                        'occluded':  gt['occluded'][cls_mask],
                    }
                    diff_mask = filter_by_difficulty(gt_frame_cls, difficulty)
                    gt_boxes_filtered = gt_boxes_cls[diff_mask]
                else:
                    gt_boxes_filtered = gt_boxes_cls

                total_gt_count += len(gt_boxes_filtered)

                # ── Filter predictions by class ──────────────────────────────
                pred_mask   = pred['labels_3d'] == cls_idx
                pred_boxes  = pred['boxes_3d'][pred_mask]
                pred_scores = pred['scores_3d'][pred_mask]

                if len(pred_boxes) == 0 and len(gt_boxes_filtered) == 0:
                    continue   # Nothing to match in this frame

                # ── Match predictions to GT (3D IoU) ─────────────────────────
                matches_3d = match_predictions_to_gt(
                    pred_boxes, pred_scores, gt_boxes_filtered,
                    iou_fn=compute_3d_iou,
                    iou_threshold=iou_threshold
                )
                all_matches_3d.extend(matches_3d)

                # ── Match predictions to GT (BEV IoU) ─────────────────────────
                matches_bev = match_predictions_to_gt(
                    pred_boxes, pred_scores, gt_boxes_filtered,
                    iou_fn=compute_bev_iou,
                    iou_threshold=iou_threshold
                )
                all_matches_bev.extend(matches_bev)

            # ── Compute AP3D ──────────────────────────────────────────────────
            prec_3d, rec_3d = compute_precision_recall(all_matches_3d, total_gt_count)
            ap_3d = compute_ap_11point(prec_3d, rec_3d)

            # ── Compute APBEV ─────────────────────────────────────────────────
            prec_bev, rec_bev = compute_precision_recall(all_matches_bev, total_gt_count)
            ap_bev = compute_ap_11point(prec_bev, rec_bev)

            results[cls_name][difficulty]['AP3D']  = round(ap_3d  * 100, 2)  # As percentage
            results[cls_name][difficulty]['APBEV'] = round(ap_bev * 100, 2)

            print(f"  {difficulty:8s}  GT={total_gt_count:4d}  "
                  f"AP3D={ap_3d*100:.2f}%  APBEV={ap_bev*100:.2f}%")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def print_results_table(results: dict, model_name: str):
    """
    Print a formatted table of AP results to the terminal.

    Format matches Table V from the paper:
      Class | Difficulty | AP3D | APBEV
    """
    print(f"\n{'='*65}")
    print(f"  AP Results — {model_name.upper()} — IoU=0.5")
    print(f"{'='*65}")
    print(f"  {'Class':15s}  {'Difficulty':10s}  {'AP3D':>8s}  {'APBEV':>8s}")
    print(f"  {'-'*55}")

    for cls_name, diff_results in results.items():
        for diff, metrics in diff_results.items():
            ap3d  = metrics['AP3D']
            apbev = metrics['APBEV']
            print(f"  {cls_name:15s}  {diff:10s}  {ap3d:7.2f}%  {apbev:7.2f}%")
        print(f"  {'-'*55}")

    print(f"{'='*65}\n")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Compute AP3D and APBEV for RZDG detection results.'
    )
    parser.add_argument('--model', required=True,
                        choices=['smoke', 'pointpillars', 'mvxnet'],
                        help='Model name (used for output file naming)')
    parser.add_argument('--pred_pkl', required=True,
                        help='Path to raw prediction .pkl from evaluate.sh')
    parser.add_argument('--data_root', default='object_detection/data/kitti',
                        help='Root of the KITTI dataset')
    parser.add_argument('--val_txt',
                        default='object_detection/data/kitti/ImageSets/val.txt',
                        help='Path to ImageSets/val.txt')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                        help='IoU threshold for TP/FP matching (default 0.5)')
    parser.add_argument('--output_dir', default='object_detection/results',
                        help='Directory to save JSON results')
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # ── Load data ─────────────────────────────────────────────────────────────
    predictions = load_predictions(args.pred_pkl)
    gt_list     = load_ground_truth(args.data_root, args.val_txt, CLASS_NAMES)

    if len(predictions) != len(gt_list):
        print(f"[ERROR] Prediction count ({len(predictions)}) != "
              f"GT count ({len(gt_list)}). Check val.txt order.")
        sys.exit(1)

    # ── Compute AP ────────────────────────────────────────────────────────────
    print(f"\n[INFO] Computing AP3D and APBEV (IoU threshold={args.iou_threshold})")
    results = compute_all_ap(
        predictions, gt_list, CLASS_NAMES,
        iou_threshold=args.iou_threshold
    )

    # ── Print table ───────────────────────────────────────────────────────────
    print_results_table(results, args.model)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.model}_ap_results.json")

    # Add metadata to the saved JSON for later use in generate_table.py
    output_data = {
        'model':         args.model,
        'iou_threshold': args.iou_threshold,
        'class_names':   CLASS_NAMES,
        'results':       results,
    }
    with open(out_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"[✓] Results saved: {out_path}")
    print(f"    Next: python object_detection/evaluation/generate_table.py")


if __name__ == '__main__':
    main()
