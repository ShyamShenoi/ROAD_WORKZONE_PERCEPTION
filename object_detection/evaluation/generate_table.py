#!/usr/bin/env python3
"""
generate_table.py — Assemble Table V (3D object detection) from the paper.

Usage:
    python object_detection/evaluation/generate_table.py

Reads:
    object_detection/results/smoke_ap_results.json
    object_detection/results/pointpillars_ap_results.json
    object_detection/results/mvxnet_ap_results.json
    object_detection/results/inference_times.json   (from measure_inference_time.py)

Outputs:
    object_detection/results/table_v_detection.csv
    object_detection/results/table_v_detection.txt
    (also prints the table to the terminal)

Table V format (from paper):
  Method       | Modality | Class        | AP3D E/M/H | APBEV E/M/H | Time(ms)
  SMOKE        | Camera   | Barrier      | XX/XX/XX   | XX/XX/XX    | XX
               |          | Road_beacon  | XX/XX/XX   | XX/XX/XX    |
  PointPillars | LiDAR    | Barrier      | ...
  MVXNet       | Cam+LiD  | Barrier      | ...
"""

import json          # Read result JSON files
import os            # File operations
import sys           # sys.exit()
import csv           # Write CSV file
from pathlib import Path   # Path handling


# ── Model metadata: modality, result file path, display name ─────────────────
# This dict defines what goes in the "Method" and "Modality" columns.
MODEL_META = {
    'smoke': {
        'display_name': 'SMOKE',
        'modality':     'Camera',            # SMOKE is monocular camera-only
    },
    'pointpillars': {
        'display_name': 'PointPillars',
        'modality':     'LiDAR',             # PointPillars uses only LiDAR
    },
    'mvxnet': {
        'display_name': 'MVXNet',
        'modality':     'Camera + LiDAR',    # MVXNet fuses both modalities
    },
}

# ── Class display names ───────────────────────────────────────────────────────
CLASS_NAMES   = ['Barrier', 'Road_beacon']
DIFFICULTIES  = ['Easy', 'Moderate', 'Hard']

# ── Output directory ──────────────────────────────────────────────────────────
RESULTS_DIR = Path('object_detection/results')


def load_ap_results(model_name: str) -> dict | None:
    """
    Load the AP results JSON for a given model.

    Returns None if the file doesn't exist (model not yet evaluated).

    Returns:
        {class_name: {difficulty: {'AP3D': float, 'APBEV': float}}}
    """
    json_path = RESULTS_DIR / f"{model_name}_ap_results.json"
    if not json_path.exists():
        print(f"[WARN] Results file not found: {json_path}")
        return None

    with open(json_path, 'r') as f:
        data = json.load(f)

    return data.get('results', {})


def load_inference_times() -> dict:
    """
    Load inference times from measure_inference_time.py output.

    Returns:
        {model_name: mean_ms}  e.g. {'smoke': 23.4, 'pointpillars': 18.7, 'mvxnet': 52.1}
    """
    times_path = RESULTS_DIR / 'inference_times.json'
    if not times_path.exists():
        print(f"[WARN] inference_times.json not found. Time column will be empty.")
        return {}

    with open(times_path, 'r') as f:
        data = json.load(f)

    # The JSON format from measure_inference_time.py:
    # {'smoke': {'mean_ms': 23.4, 'std_ms': 1.2}, 'pointpillars': {...}, ...}
    return {
        model: vals.get('mean_ms', float('nan'))
        for model, vals in data.items()
    }


def build_rows(model_name: str, ap_results: dict | None,
               inference_time: float) -> list:
    """
    Build the table rows for one model (one row per class).

    Each row is a list of strings representing the table columns:
      [Method, Modality, Class, AP3D_Easy, AP3D_Mod, AP3D_Hard,
       APBEV_Easy, APBEV_Mod, APBEV_Hard, Time_ms]

    For the second class row, Method and Modality are empty (merged cell style).

    Args:
        model_name:     Key into MODEL_META.
        ap_results:     Nested dict of AP values, or None if not evaluated.
        inference_time: Mean inference time in ms, or NaN.

    Returns:
        List of row lists (2 rows — one per class).
    """
    meta   = MODEL_META[model_name]
    rows   = []

    time_str = f"{inference_time:.1f}" if not (inference_time != inference_time) else "—"

    for class_idx, cls_name in enumerate(CLASS_NAMES):
        # Method and Modality only appear on the FIRST class row (visual grouping).
        # WHY? Matches the paper table formatting where rows are grouped by model.
        method_str   = meta['display_name'] if class_idx == 0 else ''
        modality_str = meta['modality']     if class_idx == 0 else ''
        time_col     = time_str             if class_idx == 0 else ''

        if ap_results is None or cls_name not in ap_results:
            # Model not yet evaluated — fill with placeholder dashes
            row = [method_str, modality_str, cls_name,
                   '—', '—', '—',    # AP3D Easy/Mod/Hard
                   '—', '—', '—',    # APBEV Easy/Mod/Hard
                   time_col]
        else:
            class_ap = ap_results[cls_name]

            # AP3D for Easy / Moderate / Hard
            ap3d_vals  = [f"{class_ap[d]['AP3D']:.2f}"  for d in DIFFICULTIES]
            # APBEV for Easy / Moderate / Hard
            apbev_vals = [f"{class_ap[d]['APBEV']:.2f}" for d in DIFFICULTIES]

            row = [method_str, modality_str, cls_name] + ap3d_vals + apbev_vals + [time_col]

        rows.append(row)

    return rows


def print_table(all_rows: list, headers: list):
    """
    Print a nicely formatted ASCII table to the terminal.

    Computes column widths dynamically so the table aligns correctly
    regardless of the number of decimal places or model name length.

    Args:
        all_rows: List of row lists (strings).
        headers:  List of column header strings.
    """
    # Compute the maximum width needed for each column
    col_widths = [len(h) for h in headers]   # Start with header widths
    for row in all_rows:
        for col_idx, cell in enumerate(row):
            col_widths[col_idx] = max(col_widths[col_idx], len(str(cell)))

    # Build format string: each column is left-aligned and padded to its width
    fmt = '  '.join(f"{{:<{w}}}" for w in col_widths)

    # Header
    separator = '-' * (sum(col_widths) + 2 * (len(col_widths) - 1))
    print(f"\n{'='*len(separator)}")
    print("  TABLE V — 3D Object Detection Results (RZDG-Real, IoU=0.5)")
    print(f"{'='*len(separator)}")
    print(fmt.format(*headers))
    print(separator)

    # Rows — add a separator after every 2 rows (one model group)
    for i, row in enumerate(all_rows):
        print(fmt.format(*row))
        if (i + 1) % 2 == 0:   # After each model's 2 class rows
            print(separator)

    print()


def save_csv(all_rows: list, headers: list, csv_path: Path):
    """
    Save the table as a CSV file for import into Excel or LaTeX.

    WHY CSV? The paper requires a table in the manuscript. CSV can be imported
    into Excel for manual LaTeX formatting, or processed by a pandas script to
    generate LaTeX tabular code directly.

    Args:
        all_rows:  List of row lists.
        headers:   Column header strings.
        csv_path:  Destination .csv file path.
    """
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)   # Header row
        writer.writerows(all_rows) # Data rows

    print(f"[✓] CSV saved: {csv_path}")


def save_txt(all_rows: list, headers: list, txt_path: Path):
    """
    Save the table as a plain-text formatted file (same as terminal output).

    Useful for including in reports or pasting into LaTeX verbatim blocks.
    """
    col_widths = [len(h) for h in headers]
    for row in all_rows:
        for col_idx, cell in enumerate(row):
            col_widths[col_idx] = max(col_widths[col_idx], len(str(cell)))

    fmt = '  '.join(f"{{:<{w}}}" for w in col_widths)
    separator = '-' * (sum(col_widths) + 2 * (len(col_widths) - 1))

    lines = []
    lines.append('=' * len(separator))
    lines.append('TABLE V — 3D Object Detection Results (RZDG-Real, IoU=0.5)')
    lines.append('=' * len(separator))
    lines.append(fmt.format(*headers))
    lines.append(separator)

    for i, row in enumerate(all_rows):
        lines.append(fmt.format(*row))
        if (i + 1) % 2 == 0:
            lines.append(separator)

    with open(txt_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"[✓] TXT saved: {txt_path}")


def main():
    """Assemble and save Table V."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Column headers matching the paper's Table V structure
    # AP3D and APBEV are each split into Easy / Moderate / Hard sub-columns.
    headers = [
        'Method', 'Modality', 'Class',
        'AP3D_Easy', 'AP3D_Mod', 'AP3D_Hard',
        'APBEV_Easy', 'APBEV_Mod', 'APBEV_Hard',
        'Time(ms)',
    ]

    # Load inference times (may be empty if not yet measured)
    inference_times = load_inference_times()

    # Build rows for all models
    all_rows = []
    for model_name in ['smoke', 'pointpillars', 'mvxnet']:
        ap_results = load_ap_results(model_name)
        inf_time   = inference_times.get(model_name, float('nan'))
        rows = build_rows(model_name, ap_results, inf_time)
        all_rows.extend(rows)

    # Print to terminal
    print_table(all_rows, headers)

    # Save to files
    save_csv(all_rows, headers, RESULTS_DIR / 'table_v_detection.csv')
    save_txt(all_rows, headers, RESULTS_DIR / 'table_v_detection.txt')

    print("\nHow to interpret this table:")
    print("  AP3D Easy/Mod/Hard : Average Precision at IoU=0.5 for 3D boxes")
    print("    Easy   = large, fully visible objects (box height ≥40px, occl=0)")
    print("    Mod    = medium visibility (height ≥25px, occl≤1, trunc≤30%)")
    print("    Hard   = small or partially occluded objects")
    print("  APBEV              : Same but evaluated on Bird's Eye View projection")
    print("  Higher AP3D = better 3D localisation; Higher APBEV = better BEV accuracy")
    print("  APBEV ≥ AP3D is normal (height estimation is harder than BEV footprint)")


if __name__ == '__main__':
    main()
