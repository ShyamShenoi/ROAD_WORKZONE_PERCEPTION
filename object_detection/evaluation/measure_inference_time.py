#!/usr/bin/env python3
"""
measure_inference_time.py — Accurate GPU inference timing for RZDG models.

Usage:
    python object_detection/evaluation/measure_inference_time.py \
        --model smoke \
        --config object_detection/mmdetection3d/configs/rzdg/smoke_rzdg_real.py \
        --checkpoint object_detection/checkpoints/smoke/epoch_72.pth \
        --data_root object_detection/data/kitti

Output:
    Prints mean ± std inference time in milliseconds to terminal.
    Appends to object_detection/results/inference_times.json.

WHY torch.cuda.synchronize()?
    The GPU executes operations asynchronously — when you call a PyTorch forward
    pass, the CPU queues GPU work and returns immediately BEFORE the GPU finishes.
    Measuring time around the forward call without synchronize() gives the CPU
    queue time, not the GPU execution time. This can be 10–50× too fast.

    torch.cuda.synchronize() blocks the CPU until all pending GPU operations
    in the current stream are complete. Placing it BEFORE and AFTER the forward
    pass gives the true GPU execution time.

    CORRECT pattern:
        torch.cuda.synchronize()      # Wait for any prior GPU work to finish
        t_start = time.perf_counter()
        model(input)                  # Queue GPU work
        torch.cuda.synchronize()      # Wait for this forward pass to complete
        t_end = time.perf_counter()
        elapsed_ms = (t_end - t_start) * 1000
"""

import argparse           # CLI parsing
import json               # Save results
import os                 # File operations
import sys                # sys.exit()
import time               # High-resolution timing
import numpy as np        # Statistics
from pathlib import Path  # Path handling

# mmdetection3d imports (must be inside the rzdg_det conda env)
try:
    import torch
    from mmdet3d.apis import init_detector, inference_detector
    from mmdet3d.datasets import build_dataset
    from mmcv import Config
except ImportError as e:
    print(f"[ERROR] {e}")
    print("Make sure to run: conda activate rzdg_det")
    sys.exit(1)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Measure accurate GPU inference time for RZDG detection models.'
    )
    parser.add_argument('--model', required=True,
                        choices=['smoke', 'pointpillars', 'mvxnet'],
                        help='Model name (for output labelling)')
    parser.add_argument('--config', required=True,
                        help='Path to the mmdetection3d config file')
    parser.add_argument('--checkpoint', required=True,
                        help='Path to the trained .pth checkpoint')
    parser.add_argument('--data_root',
                        default='object_detection/data/kitti',
                        help='Root of the KITTI dataset')
    parser.add_argument('--val_txt',
                        default='object_detection/data/kitti/ImageSets/val.txt',
                        help='Path to val.txt')
    parser.add_argument('--num_runs', type=int, default=100,
                        help='Number of frames to time (default 100)')
    parser.add_argument('--warmup_runs', type=int, default=10,
                        help='Number of warmup forward passes before timing (default 10)')
    parser.add_argument('--output', default='object_detection/results/inference_times.json',
                        help='Path to save timing results JSON')
    return parser.parse_args()


def check_gpu():
    """
    Verify CUDA is available and print GPU information.
    GPU timing is meaningless on CPU.
    """
    if not torch.cuda.is_available():
        print("[ERROR] CUDA not available. Inference timing requires a GPU.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[INFO] GPU: {gpu_name}  ({gpu_mem:.1f} GB VRAM)")


def load_val_samples(data_root: str, val_txt: str, num_samples: int) -> list:
    """
    Load a sample of validation frame file paths for inference timing.

    We don't need ground-truth annotations for timing — just the input data.
    For LiDAR models: load .bin file paths.
    For camera models: load .png file paths.
    For fusion models: both.

    Args:
        data_root:   Root of the KITTI dataset.
        val_txt:     Path to ImageSets/val.txt.
        num_samples: Maximum number of frames to load.

    Returns:
        List of sample dicts, each containing paths to the input data.
    """
    data_root = Path(data_root)

    with open(val_txt, 'r') as f:
        frame_ids = [line.strip() for line in f if line.strip()]

    # Use the first num_samples frames (or all if fewer are available)
    frame_ids = frame_ids[:num_samples]

    samples = []
    for fid in frame_ids:
        sample = {
            'frame_id':   fid,
            'img_path':   str(data_root / 'training' / 'image_2'  / f"{fid}.png"),
            'lidar_path': str(data_root / 'training' / 'velodyne'  / f"{fid}.bin"),
            'calib_path': str(data_root / 'training' / 'calib'     / f"{fid}.txt"),
        }
        samples.append(sample)

    print(f"[INFO] Loaded {len(samples)} sample paths for timing")
    return samples


def time_inference(model, samples: list, model_type: str,
                   warmup_runs: int = 10) -> tuple:
    """
    Run inference on multiple frames and return timing statistics.

    CRITICAL: torch.cuda.synchronize() is called BEFORE and AFTER each
    inference call to get accurate GPU execution time.

    WHY WARMUP RUNS?
      The first few GPU kernel calls experience extra overhead:
      (a) CUDA kernel JIT compilation (first call to each unique kernel)
      (b) GPU memory allocation for intermediate feature maps (cached afterwards)
      (c) CPU-GPU data transfer pipeline warm-up
      After 10 warmup runs, all these one-time costs are paid and subsequent
      calls represent the true steady-state inference time.

    WHY perf_counter() not time.time()?
      time.perf_counter() uses the highest-resolution timer available on the OS
      (nanosecond resolution on Linux). time.time() may have lower resolution.

    Args:
        model:       Loaded mmdetection3d model (on GPU).
        samples:     List of sample dicts from load_val_samples().
        model_type:  'smoke' | 'pointpillars' | 'mvxnet'
        warmup_runs: Number of runs to discard before timing.

    Returns:
        (mean_ms, std_ms) — mean and standard deviation of inference time in ms.
    """
    # Determine which input file to use for inference.
    # inference_detector() can accept image paths or point cloud paths
    # depending on the model type.
    if model_type == 'smoke':
        # SMOKE is monocular — only needs the image
        input_key = 'img_path'
    else:
        # PointPillars and MVXNet use LiDAR (MVXNet also uses image internally
        # via the config, but inference_detector() handles both automatically)
        input_key = 'lidar_path'

    model.eval()   # Set model to evaluation mode (disables dropout, batchnorm momentum)

    # ── Warmup runs ───────────────────────────────────────────────────────────
    print(f"[INFO] Running {warmup_runs} warmup passes ...")
    with torch.no_grad():   # No gradient computation needed for inference
        for i in range(min(warmup_runs, len(samples))):
            input_path = samples[i][input_key]
            _ = inference_detector(model, input_path)
            # No synchronize needed here — warmup timing is discarded
    print("[INFO] Warmup complete.")

    # ── Timed runs ────────────────────────────────────────────────────────────
    elapsed_times_ms = []   # Will store one timing per frame

    with torch.no_grad():
        for i, sample in enumerate(samples):
            input_path = sample[input_key]

            # STEP A: Synchronize BEFORE timing starts.
            # This ensures that any GPU work queued by the warmup has finished
            # before we start the clock. Without this, we'd miss the tail of
            # the previous operation.
            torch.cuda.synchronize()

            t_start = time.perf_counter()   # Start the high-resolution clock

            # STEP B: Run one forward pass (inference).
            # This QUEUES GPU work but may return before the GPU finishes.
            _ = inference_detector(model, input_path)

            # STEP C: Synchronize AFTER the forward pass.
            # This BLOCKS the CPU until the GPU has finished processing the
            # frame completely. Without this, t_end would be measured too early.
            torch.cuda.synchronize()

            t_end = time.perf_counter()     # Stop the clock

            elapsed_ms = (t_end - t_start) * 1000.0   # Convert seconds → ms
            elapsed_times_ms.append(elapsed_ms)

            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{len(samples)}] current={elapsed_ms:.1f}ms  "
                      f"running_mean={np.mean(elapsed_times_ms):.1f}ms")

    mean_ms = float(np.mean(elapsed_times_ms))
    std_ms  = float(np.std(elapsed_times_ms))

    return mean_ms, std_ms


def save_results(model_name: str, mean_ms: float, std_ms: float,
                 num_runs: int, output_path: str):
    """
    Save timing results to JSON, updating (not overwriting) existing results.

    WHY update not overwrite?
    We run this script three times (once per model). Each run should ADD its
    results to the same JSON file, not erase the others.

    Args:
        model_name:  'smoke', 'pointpillars', or 'mvxnet'.
        mean_ms:     Mean inference time in milliseconds.
        std_ms:      Standard deviation in milliseconds.
        num_runs:    Number of timed runs (for reporting).
        output_path: Path to the JSON file.
    """
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    # Load existing data if the file already exists
    if os.path.exists(output_path):
        with open(output_path, 'r') as f:
            data = json.load(f)
    else:
        data = {}   # Start fresh

    # Add/update this model's entry
    data[model_name] = {
        'mean_ms':  round(mean_ms, 2),
        'std_ms':   round(std_ms,  2),
        'num_runs': num_runs,
        'note':     'Timed with torch.cuda.synchronize() for accurate GPU measurement',
    }

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"[✓] Timing saved to: {output_path}")


def main():
    """Main entry point."""
    args = parse_args()

    # ── Check GPU ─────────────────────────────────────────────────────────────
    check_gpu()

    # ── Load model ────────────────────────────────────────────────────────────
    # init_detector() loads the config, instantiates the model architecture,
    # loads the checkpoint weights, and moves the model to GPU automatically.
    print(f"[INFO] Loading model: {args.model}")
    print(f"[INFO] Config:     {args.config}")
    print(f"[INFO] Checkpoint: {args.checkpoint}")

    device = 'cuda:0'   # Use the first GPU
    model = init_detector(args.config, args.checkpoint, device=device)
    print("[✓] Model loaded on GPU")

    # ── Load sample data ─────────────────────────────────────────────────────
    samples = load_val_samples(args.data_root, args.val_txt, args.num_runs)

    # ── Time inference ────────────────────────────────────────────────────────
    print(f"\n[INFO] Timing {len(samples)} inference calls ...")
    print(f"[INFO] Warmup: {args.warmup_runs} passes (discarded)")
    print(f"[INFO] WHY synchronize(): GPU executes asynchronously; synchronize()")
    print(f"       blocks CPU until GPU finishes, giving true GPU latency.\n")

    mean_ms, std_ms = time_inference(
        model, samples, args.model, warmup_runs=args.warmup_runs
    )

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  {args.model.upper()} Inference Time")
    print(f"  Runs:  {len(samples)}")
    print(f"  Mean:  {mean_ms:.2f} ms")
    print(f"  Std:   {std_ms:.2f} ms")
    print(f"  FPS:   {1000/mean_ms:.1f}")
    print(f"{'='*50}\n")

    # ── Save ──────────────────────────────────────────────────────────────────
    save_results(args.model, mean_ms, std_ms, len(samples), args.output)


if __name__ == '__main__':
    main()
