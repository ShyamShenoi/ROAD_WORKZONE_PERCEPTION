#!/usr/bin/env python3
"""
monitor_training.py — Plot training loss curves for all three detection models.

Usage:
    python object_detection/training/monitor_training.py --model smoke
    python object_detection/training/monitor_training.py --model all

What this does:
    Reads the JSON log files produced by mmdetection3d during training
    and plots loss components over training iterations.

Output:
    object_detection/results/training_curves.png

The JSON log file format (one JSON object per line):
    {"mode": "train", "epoch": 1, "iter": 50, "lr": 0.00025,
     "loss": 1.234, "loss_cls": 0.456, "loss_bbox": 0.789, ...}
"""

import argparse            # CLI parsing
import json                # Parse the .log.json files
import os                  # File-system operations
import sys                 # sys.exit()
import glob                # Find log files by wildcard pattern
import numpy as np         # For smoothing the curves
import matplotlib          # Backend management
matplotlib.use('Agg')     # Non-interactive — saves to file
import matplotlib.pyplot as plt   # Plotting
from pathlib import Path   # Clean path handling

# ── Model → checkpoint folder mapping ────────────────────────────────────────
# Each model's training puts log files in its own checkpoints/ subfolder.
# This maps the model name to the relative directory.
MODEL_DIRS = {
    'smoke':        'object_detection/checkpoints/smoke',
    'pointpillars': 'object_detection/checkpoints/pointpillars',
    'mvxnet':       'object_detection/checkpoints/mvxnet',
}

# ── Loss components per model type ────────────────────────────────────────────
# Different models log different loss components:
#
# SMOKE logs:
#   loss_cls   — Heatmap focal loss (classification at keypoint heatmap level)
#   loss_bbox  — L1 regression loss for 3D box offsets from keypoint
#
# PointPillars logs:
#   loss_cls   — Focal loss for anchor classification (object vs. background)
#   loss_bbox  — SmoothL1 loss for anchor box regression (x,y,z,l,w,h,θ offsets)
#   loss_dir   — Binary cross-entropy for yaw direction disambiguation
#   WHY direction loss? A box at 0° and 180° looks the same in 3D IoU, but the
#   direction matters for downstream tasks. A separate head predicts which half.
#
# MVXNet logs: same as PointPillars (it uses the same anchor head)
MODEL_LOSS_KEYS = {
    'smoke':        ['loss', 'loss_cls', 'loss_bbox'],
    'pointpillars': ['loss', 'loss_cls', 'loss_bbox', 'loss_dir'],
    'mvxnet':       ['loss', 'loss_cls', 'loss_bbox', 'loss_dir'],
}

# ── Colours for each loss component ───────────────────────────────────────────
LOSS_COLOURS = {
    'loss':     '#1f77b4',   # Blue    — total loss
    'loss_cls': '#ff7f0e',   # Orange  — classification loss
    'loss_bbox':'#2ca02c',   # Green   — bounding box regression loss
    'loss_dir': '#d62728',   # Red     — direction classification loss
}


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Plot training loss curves for RZDG detection models.'
    )
    parser.add_argument(
        '--model',
        default='all',
        choices=['smoke', 'pointpillars', 'mvxnet', 'all'],
        help="Which model's curves to plot. Use 'all' to plot all three side by side."
    )
    parser.add_argument(
        '--smooth',
        type=int,
        default=20,
        help='Smoothing window (number of iterations). Larger = smoother curve.'
    )
    parser.add_argument(
        '--output',
        default='object_detection/results/training_curves.png',
        help='Output path for the saved plot.'
    )
    return parser.parse_args()


def find_log_file(model_name: str) -> str | None:
    """
    Find the most recent JSON log file for a given model.

    mmdetection3d saves log files as:
        <work_dir>/<timestamp>.log.json

    We pick the most recently modified one in case training was restarted.

    Args:
        model_name: One of 'smoke', 'pointpillars', 'mvxnet'.

    Returns:
        Path to the log file, or None if not found.
    """
    log_dir = MODEL_DIRS.get(model_name, '')
    if not os.path.isdir(log_dir):
        # No checkpoint directory yet (training hasn't started)
        return None

    # Find all .log.json files — glob returns all matches
    pattern = os.path.join(log_dir, '**', '*.log.json')
    log_files = glob.glob(pattern, recursive=True)

    if not log_files:
        return None

    # Return the most recently modified log file
    return max(log_files, key=os.path.getmtime)


def parse_log_file(log_path: str, loss_keys: list) -> dict:
    """
    Parse a mmdetection3d JSON log file.

    The log format is ONE JSON dict per line (NDJSON / JSON Lines format).
    We only collect 'train' mode lines (not 'val' lines).

    Args:
        log_path: Path to the .log.json file.
        loss_keys: List of loss field names to extract.

    Returns:
        Dict: {loss_key: [values]} with one entry per training iteration,
        plus 'iters': [global iteration numbers].
    """
    records = {key: [] for key in loss_keys}   # Empty list for each loss component
    records['iters'] = []                        # Global iteration counter

    global_iter = 0   # We accumulate iterations across epochs

    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue   # Skip empty lines

            try:
                entry = json.loads(line)   # Parse one JSON object
            except json.JSONDecodeError:
                continue   # Skip malformed lines

            # Only training lines have loss values (validation lines have 'mAP', etc.)
            if entry.get('mode') != 'train':
                continue

            # Extract iteration number. mmdetection3d logs 'iter' within the epoch.
            # We construct a global iteration by accumulating.
            iter_in_epoch = entry.get('iter', 0)
            global_iter += 1   # Simple global counter (not epoch-relative)

            records['iters'].append(global_iter)

            # Extract each loss component. Use .get() with default 0.0 so missing
            # keys (e.g. SMOKE doesn't have loss_dir) don't cause KeyError.
            for key in loss_keys:
                records[key].append(entry.get(key, 0.0))

    return records


def smooth_curve(values: list, window: int) -> np.ndarray:
    """
    Apply a moving-average smoothing to a loss curve.

    WHY smooth? Raw loss curves are very noisy (each point is one mini-batch).
    Smoothing reveals the underlying trend — essential for comparing models.
    We use a simple uniform-weight moving average (same weight for all points
    in the window), centred so the smoothed curve stays aligned with the x-axis.

    Args:
        values: Raw loss values (one per iteration).
        window: Size of the moving-average window.

    Returns:
        Smoothed numpy array of the same length.
    """
    if len(values) < window:
        return np.array(values)   # Not enough points to smooth

    kernel = np.ones(window) / window   # Uniform weights
    # 'valid' mode: output has length (N - window + 1). We pad to match original.
    smoothed = np.convolve(values, kernel, mode='valid')

    # Pad the start with the raw values (before there are enough points to average)
    n_pad = len(values) - len(smoothed)   # Number of missing points at the start
    padded = np.concatenate([values[:n_pad], smoothed])
    return padded


def plot_model_curves(ax_row: list, model_name: str,
                      log_path: str | None, smooth_window: int):
    """
    Plot all loss components for one model in a row of subplot axes.

    Args:
        ax_row: List of matplotlib Axes (one per loss component).
        model_name: Display name for the model.
        log_path: Path to the JSON log file, or None if not available.
        smooth_window: Moving-average window size.
    """
    loss_keys = MODEL_LOSS_KEYS[model_name]

    if log_path is None:
        # Training hasn't started yet — show placeholder
        for ax, key in zip(ax_row, loss_keys):
            ax.text(0.5, 0.5, 'No log file\n(training not started)',
                    ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title(f"{model_name} — {key}")
        return

    # Parse the log file
    records = parse_log_file(log_path, loss_keys)
    iters = records['iters']

    if not iters:
        for ax in ax_row:
            ax.text(0.5, 0.5, 'Log file found but empty',
                    ha='center', va='center', transform=ax.transAxes)
        return

    # Plot each loss component in its own subplot
    for ax, key in zip(ax_row, loss_keys):
        raw_values = records[key]
        smoothed   = smooth_curve(raw_values, smooth_window)

        colour = LOSS_COLOURS.get(key, '#777777')

        # Raw curve (faint background line) — shows true noise level
        ax.plot(iters, raw_values, color=colour, alpha=0.2, linewidth=0.5)

        # Smoothed curve (solid foreground line) — shows trend
        ax.plot(iters, smoothed, color=colour, alpha=0.9, linewidth=1.5,
                label=f'{key} (smoothed)')

        ax.set_xlabel('Iteration', fontsize=8)
        ax.set_ylabel('Loss', fontsize=8)
        ax.set_title(f"{model_name.upper()} — {key}", fontsize=9)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

        # Annotate final loss value for quick reference
        final_loss = smoothed[-1] if len(smoothed) > 0 else 0.0
        ax.annotate(f'final={final_loss:.3f}',
                    xy=(iters[-1], smoothed[-1]),
                    xytext=(-40, 10), textcoords='offset points',
                    fontsize=7, color=colour,
                    arrowprops=dict(arrowstyle='->', color=colour, lw=0.8))


def main():
    """Main entry point — generate the training curve plot."""
    args = parse_args()

    # Determine which models to include
    if args.model == 'all':
        models_to_plot = ['smoke', 'pointpillars', 'mvxnet']
    else:
        models_to_plot = [args.model]

    # Calculate subplot layout:
    # Rows = number of models, Columns = max number of loss components
    n_rows = len(models_to_plot)
    n_cols = max(len(MODEL_LOSS_KEYS[m]) for m in models_to_plot)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 5, n_rows * 3.5),   # 5 inches wide, 3.5 inches tall per subplot
        squeeze=False,   # Always return 2D array of axes even if 1 row
    )

    fig.suptitle('RZDG-Real Training Loss Curves', fontsize=14, fontweight='bold')

    for row_idx, model_name in enumerate(models_to_plot):
        log_path = find_log_file(model_name)

        if log_path:
            print(f"[INFO] {model_name}: reading {log_path}")
        else:
            print(f"[WARN] {model_name}: no log file found in {MODEL_DIRS[model_name]}")

        # Get the Axes row for this model (padded with None for unused columns)
        loss_keys = MODEL_LOSS_KEYS[model_name]
        ax_row = list(axes[row_idx])

        # Hide any extra columns that this model doesn't use
        for extra_ax in ax_row[len(loss_keys):]:
            extra_ax.set_visible(False)

        plot_model_curves(ax_row[:len(loss_keys)], model_name, log_path, args.smooth)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0, 1, 0.95])   # Leave room for suptitle
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\n[✓] Saved: {output_path}")
    print("    Faint background lines = raw (per-iteration) loss")
    print("    Solid lines            = smoothed loss (window={args.smooth} iters)")


if __name__ == '__main__':
    main()
