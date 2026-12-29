# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Performance benchmark and Python/C++ disparity parity evaluator for DStereo.

This script measures end-to-end ``DStereoEstimator.predict()`` latency on a
rectified stereo pair (warmup followed by timed runs) and optionally compares
the predicted disparity map against a reference ``disparity.npy`` file (for
example, output produced by the C++ runtime).

Example:
    python3 samples/vision/dstereo/evaluator/benchmark.py \\
        --target s100 --variant v3.1 --warmup 3 --runs 11
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from samples.vision.dstereo.runtime.python.cli import select_model
from utils.py_utils.image import read_bgr_image

SAMPLE_ROOT = Path(__file__).resolve().parents[1]


def compute_latency_stats(timings_ms: Sequence[float]) -> dict[str, float]:
    """Summarize per-iteration latencies in milliseconds and throughput in FPS.

    Args:
        timings_ms: Non-empty sequence of positive iteration durations in ms.

    Returns:
        Dictionary containing ``runs``, ``median_ms``, ``mean_ms``, ``min_ms``,
        ``max_ms``, ``p95_ms``, and ``median_fps``.

    Raises:
        ValueError: If ``timings_ms`` is empty or contains non-positive values.
    """
    values = np.asarray(timings_ms, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("timings_ms must be a non-empty list of positive numbers")

    # Report median latency as the primary metric to reduce OS jitter noise.
    median_ms = float(np.median(values))
    return {
        "runs": int(values.size),
        "median_ms": round(median_ms, 3),
        "mean_ms": round(float(np.mean(values)), 3),
        "min_ms": round(float(np.min(values)), 3),
        "max_ms": round(float(np.max(values)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "median_fps": round(1000.0 / median_ms, 2),
    }


def compute_disparity_parity(
    actual: np.ndarray,
    reference: np.ndarray,
) -> dict[str, float]:
    """Compare two source-resolution disparity arrays pixel by pixel.

    Args:
        actual: Predicted float32 disparity array with shape ``(H, W)``.
        reference: Reference float32 disparity array with the same shape.

    Returns:
        Dictionary with ``max_abs_diff``, ``mean_abs_diff``, and ``rmse`` in
        source pixels.

    Raises:
        ValueError: If array shapes disagree or contain non-finite values.
    """
    actual_f32 = np.asarray(actual, dtype=np.float32)
    ref_f32 = np.asarray(reference, dtype=np.float32)
    if actual_f32.shape != ref_f32.shape:
        raise ValueError(
            f"Disparity shape mismatch: {actual_f32.shape} vs {ref_f32.shape}"
        )
    if not (np.isfinite(actual_f32).all() and np.isfinite(ref_f32).all()):
        raise ValueError("Disparity arrays must contain only finite values")

    # Compute pixel-wise error metrics in original rectified pixel units.
    diff = np.abs(actual_f32 - ref_f32)
    return {
        "max_abs_diff": float(np.max(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for DStereo performance evaluation."""
    parser = argparse.ArgumentParser(
        description="Benchmark DStereo latency and optional Python/C++ parity."
    )
    parser.add_argument(
        "--target",
        type=str,
        default="auto",
        choices=["auto", "x5", "s100", "s600"],
        help="Execution board target.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="auto",
        choices=["auto", "v2.4", "v2.7", "v3.1"],
        help="DStereo graph version.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional explicit path to compiled .bin or .hbm model.",
    )
    parser.add_argument(
        "--left",
        type=Path,
        default=SAMPLE_ROOT / "test_data/left.png",
        help="Rectified left input image.",
    )
    parser.add_argument(
        "--right",
        type=Path,
        default=SAMPLE_ROOT / "test_data/right.png",
        help="Rectified right input image.",
    )
    parser.add_argument(
        "--fx",
        type=float,
        default=None,
        help="Optional focal length in source pixels (must pair with --baseline).",
    )
    parser.add_argument(
        "--baseline",
        type=float,
        default=None,
        help="Optional stereo baseline in metres (must pair with --fx).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of untimed warmup predict() iterations.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=11,
        help="Number of timed predict() iterations.",
    )
    parser.add_argument(
        "--compare-npy",
        type=Path,
        default=None,
        help="Optional reference disparity.npy (e.g. from C++) for parity diff.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save the benchmark report JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Resolve target, variant, and model path without loading the SDK.",
    )
    return parser


def run_benchmark(args: argparse.Namespace) -> dict:
    """Execute the configured warmup, timed predict() loop, and parity check.

    Args:
        args: Parsed command-line namespace from :func:`build_parser`.

    Returns:
        Structured benchmark report dictionary.

    Raises:
        ValueError: If warmup/run counts or model selection are invalid.
    """
    if args.warmup < 0 or args.runs <= 0:
        raise ValueError("--warmup must be >= 0 and --runs must be > 0")

    variant_row = select_model(args.target, args.variant, args.model)
    model_path = args.model or (SAMPLE_ROOT / "model" / variant_row["filename"])
    plan = {
        "target": variant_row["target"],
        "variant": variant_row["variant"],
        "model": str(model_path),
        "left": str(args.left),
        "right": str(args.right),
        "warmup": args.warmup,
        "runs": args.runs,
    }
    if args.dry_run:
        return plan

    # Lazy-import DStereoEstimator so host --dry-run stays SDK-free.
    from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

    left_image = read_bgr_image(args.left)
    right_image = read_bgr_image(args.right)
    estimator = DStereoEstimator(
        model_path,
        target=variant_row["target"],
        variant=variant_row["variant"],
    )
    timings_ms: list[float] = []
    last_disparity: Optional[np.ndarray] = None
    try:
        # Step 1: Warm up BPU caches and runtime allocations.
        for _ in range(args.warmup):
            estimator.predict(left_image, right_image, args.fx, args.baseline)

        # Step 2: Time end-to-end predict() calls using a monotonic clock.
        for _ in range(args.runs):
            start = time.perf_counter()
            last_disparity, _ = estimator.predict(
                left_image, right_image, args.fx, args.baseline
            )
            timings_ms.append((time.perf_counter() - start) * 1000.0)
    finally:
        estimator.close()

    report = dict(plan)
    report["input_resolution"] = [int(left_image.shape[1]), int(left_image.shape[0])]
    report["latency"] = compute_latency_stats(timings_ms)

    # Step 3: Optionally compare predicted disparity against a reference .npy file.
    if args.compare_npy is not None and last_disparity is not None:
        reference = np.load(args.compare_npy)
        report["parity"] = compute_disparity_parity(last_disparity, reference)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse arguments, run the DStereo benchmark, and print/save JSON output."""
    args = build_parser().parse_args(argv)
    report = run_benchmark(args)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json is not None and not args.dry_run:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
