#!/usr/bin/env python3
"""
generate_table.py — Assemble Table VII (segmentation) from the paper.

Usage:
    python semantic_segmentation/evaluation/generate_table.py

Reads:
    semantic_segmentation/results/deeplabv3plus_metrics.json
    semantic_segmentation/results/swin_metrics.json
    semantic_segmentation/results/segformer_metrics.json
    semantic_segmentation/results/seg_inference_times.json  (optional)

Outputs:
    semantic_segmentation/results/table_vii_segmentation.csv
    semantic_segmentation/results/table_vii_segmentation.txt
    (also prints to terminal)

Table VII format (from paper):
  Class       | DeepLabv3+        | Swin              | SegFormer
              | IoU    | Acc     | IoU    | Acc     | IoU    | Acc
  barrier     | XX.XX  | XX.XX   | ...
  road_beacon | ...
  ─────────────────────────────────────────────────────────────────
  mIoU        | XX.XX           | XX.XX           | XX.XX
  mAcc        | XX.XX           | XX.XX           | XX.XX
  Time (ms)   | XX.X            | XX.X            | XX.X
"""

import json         # Read metrics JSON files
import os           # File operations
import csv          # Write CSV
from pathlib import Path   # Path handling


# ── Model order and display names ─────────────────────────────────────────────
MODELS = [
    ('deeplabv3plus', 'DeepLabv3+'),
    ('swin',          'Swin-UperNet'),
    ('segformer',     'SegFormer'),
]

# ── Foreground classes (background excluded from Table VII) ───────────────────
FG_CLASSES = ['barrier', 'road_beacon']

RESULTS_DIR = Path('semantic_segmentation/results')


def load_metrics(model_name: str) -> dict | None:
    """
    Load saved metrics JSON for a model.

    Returns None if the file doesn't exist yet (model not evaluated).
    """
    path = RESULTS_DIR / f"{model_name}_metrics.json"
    if not path.exists():
        print(f"[WARN] Metrics not found: {path}")
        return None
    with open(path, 'r') as f:
        data = json.load(f)
    return data.get('metrics', {})


def load_inference_times() -> dict:
    """
    Load inference times from the seg-specific timing JSON.

    compute_metrics.py saves timing to seg_inference_times.json.
    Falls back to checking measure_inference_time.py output format.
    """
    # Primary: timing saved by compute_metrics.py
    times_path = RESULTS_DIR / 'seg_inference_times.json'
    if times_path.exists():
        with open(times_path, 'r') as f:
            data = json.load(f)
        return {m: v.get('mean_ms', float('nan')) for m, v in data.items()}

    return {}   # No timing data available


def fmt(val, suffix='%') -> str:
    """Format a numeric value as a string, or '—' if missing/None."""
    if val is None or (isinstance(val, float) and val != val):  # NaN check
        return '—'
    return f"{val:.2f}{suffix}"


def build_rows(metrics_by_model: dict, inference_times: dict) -> tuple:
    """
    Build the full table rows and headers.

    Table structure:
      Row per FG class (barrier, road_beacon) → IoU + Acc per model
      mIoU row
      mAcc row
      Inference time row

    Returns:
        (headers, rows)  — both are lists of strings for CSV/print output.
    """
    # ── Headers ───────────────────────────────────────────────────────────────
    # First column: class/metric name.
    # Then for each model: two columns (IoU, Acc).
    headers = ['Metric/Class']
    for _, display_name in MODELS:
        headers.append(f"{display_name} IoU(%)")
        headers.append(f"{display_name} Acc(%)")

    rows = []

    # ── Per-class rows ────────────────────────────────────────────────────────
    for cls_name in FG_CLASSES:
        row = [cls_name]
        for model_key, _ in MODELS:
            m = metrics_by_model.get(model_key)
            if m is None:
                row.extend(['—', '—'])
            else:
                iou_val = m.get('per_class_iou', {}).get(cls_name)
                acc_val = m.get('per_class_acc', {}).get(cls_name)
                row.append(fmt(iou_val, ''))   # No '%' suffix in CSV (easier to import)
                row.append(fmt(acc_val, ''))
        rows.append(row)

    # ── mIoU row ──────────────────────────────────────────────────────────────
    # mIoU = mean over foreground classes only (background excluded).
    # WHY exclude background from mIoU?
    #   Background dominates pixel count and inflates the metric.
    #   Reporting mIoU only over Barrier + Road_beacon gives a fair comparison.
    miou_row = ['mIoU']
    for model_key, _ in MODELS:
        m = metrics_by_model.get(model_key)
        miou_row.append(fmt(m.get('mIoU') if m else None, ''))
        miou_row.append('')   # Empty Acc column for summary rows
    rows.append(miou_row)

    # ── mAcc row ──────────────────────────────────────────────────────────────
    macc_row = ['mAcc']
    for model_key, _ in MODELS:
        m = metrics_by_model.get(model_key)
        macc_row.append('')   # Empty IoU column
        macc_row.append(fmt(m.get('mAcc') if m else None, ''))
    rows.append(macc_row)

    # ── Inference time row ────────────────────────────────────────────────────
    # How to read:
    #   Lower = faster = better for real-time deployment.
    #   DeepLabv3+ (CNN) is typically fastest.
    #   SegFormer is often faster than Swin despite better mIoU (MLP decoder is lightweight).
    time_row = ['Time (ms)']
    for model_key, _ in MODELS:
        t = inference_times.get(model_key, float('nan'))
        t_str = f"{t:.1f}" if t == t else '—'   # NaN check
        time_row.append(t_str)
        time_row.append('')
    rows.append(time_row)

    return headers, rows


def print_table(headers: list, rows: list):
    """Print a formatted ASCII table to the terminal."""
    # Compute column widths from headers and all row values
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    fmt_str   = '  '.join(f"{{:<{w}}}" for w in col_widths)
    separator = '-' * (sum(col_widths) + 2 * (len(col_widths) - 1))

    print(f"\n{'='*len(separator)}")
    print("  TABLE VII — Semantic Segmentation Results (RZDG-Real)")
    print(f"  mIoU and mAcc computed over foreground classes (barrier + road_beacon)")
    print(f"{'='*len(separator)}")
    print(fmt_str.format(*headers))
    print(separator)

    for i, row in enumerate(rows):
        print(fmt_str.format(*row))
        # Separator after the last class row (before mIoU/mAcc summary rows)
        if i == len(FG_CLASSES) - 1:
            print(separator)

    print()


def save_csv(headers: list, rows: list, path: Path):
    """Save the table as a CSV file."""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"[✓] CSV saved: {path}")


def save_txt(headers: list, rows: list, path: Path):
    """Save the same formatted table as a plain text file."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    fmt_str   = '  '.join(f"{{:<{w}}}" for w in col_widths)
    separator = '-' * (sum(col_widths) + 2 * (len(col_widths) - 1))

    lines = ['=' * len(separator),
             'TABLE VII — Semantic Segmentation Results (RZDG-Real)',
             '=' * len(separator),
             fmt_str.format(*headers),
             separator]

    for i, row in enumerate(rows):
        lines.append(fmt_str.format(*row))
        if i == len(FG_CLASSES) - 1:
            lines.append(separator)

    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"[✓] TXT saved: {path}")


def main():
    """Assemble and save Table VII."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load metrics for all models
    metrics_by_model = {}
    for model_key, _ in MODELS:
        metrics_by_model[model_key] = load_metrics(model_key)

    # Load timing
    inference_times = load_inference_times()

    # Build table
    headers, rows = build_rows(metrics_by_model, inference_times)

    # Print to terminal
    print_table(headers, rows)

    # Save files
    save_csv(headers, rows, RESULTS_DIR / 'table_vii_segmentation.csv')
    save_txt(headers, rows, RESULTS_DIR / 'table_vii_segmentation.txt')

    print("\nHow to interpret the columns:")
    print("  IoU(%) — Intersection over Union: TP/(TP+FP+FN). Main metric.")
    print("           Higher = model correctly identifies more object pixels.")
    print("  Acc(%) — Per-class accuracy: TP/(TP+FN). Ignores false positives.")
    print("           Acc can be high even if the model hallucinates the class everywhere.")
    print("  mIoU   — Mean IoU over barrier + road_beacon (background excluded).")
    print("  mAcc   — Mean Accuracy over barrier + road_beacon.")
    print("  Time   — GPU inference time in ms (measured with torch.cuda.synchronize).")
    print("           Lower = faster = better for deployment.")


if __name__ == '__main__':
    main()
