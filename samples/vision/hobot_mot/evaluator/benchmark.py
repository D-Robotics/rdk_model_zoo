# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""CPU latency benchmark and Python/C++ replay parity evaluator for HobotMot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

SAMPLE_ROOT = Path(__file__).resolve().parents[1]
PYTHON_RUNTIME_DIR = SAMPLE_ROOT / "runtime" / "python"
if str(PYTHON_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_RUNTIME_DIR))

from cli import DEFAULT_INPUT, load_frame_records  # noqa: E402
from track import DEFAULT_CONFIG, HobotMotTracker  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for HobotMot latency evaluation.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        prog="hobot_mot_benchmark",
        description="Measure HobotMot CPU tracking latency over a JSONL sequence.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Detection JSONL sequence (default: test_data/detections.jsonl)",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Tracker JSON configuration (default: model/configs/iou2.json)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=20,
        help="Number of full sequence passes to time (default: 20)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Untimed warmup sequence passes (default: 2)",
    )
    parser.add_argument(
        "--native-lib",
        default=None,
        help="Explicit path to libhobot_mot_capi.so",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON file path to save timing metrics",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print benchmark settings without loading the native library",
    )
    return parser


def run_benchmark(args: argparse.Namespace) -> dict:
    """Run timed replay passes through ``HobotMotTracker`` and summarize latency.

    Args:
        args: Parsed CLI namespace from :func:`build_parser`.

    Returns:
        Dictionary with sequence length, round count, mean/P95 per-frame latency
        in milliseconds, and aggregate throughput in FPS.

    Raises:
        ValueError: If warmup/rounds are invalid or the input JSONL fails validation.
    """
    if args.rounds < 1 or args.warmup < 0:
        raise ValueError("--rounds must be >= 1 and --warmup must be >= 0")

    # Validate the full JSONL sequence before constructing the native library.
    records = load_frame_records(args.input)
    if args.dry_run:
        return {
            "dry_run": True,
            "frames_per_round": len(records),
            "warmup": args.warmup,
            "rounds": args.rounds,
            "config": str(Path(args.config)),
        }

    frame_latencies_ms: list[float] = []
    with HobotMotTracker(args.config, native_lib=args.native_lib) as tracker:
        # Execute warmup rounds to stabilize caches before collecting timings.
        for _ in range(args.warmup):
            tracker.reset()
            for rec in records:
                w = rec.image_width or 960
                h = rec.image_height or 544
                tracker.predict(rec.detections, rec.timestamp_ms, w, h)

        # Measure per-frame tracking time across the requested number of rounds.
        for _ in range(args.rounds):
            tracker.reset()
            for rec in records:
                w = rec.image_width or 960
                h = rec.image_height or 544
                t0 = time.perf_counter()
                tracker.predict(rec.detections, rec.timestamp_ms, w, h)
                frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ordered = sorted(frame_latencies_ms)
    mean_ms = sum(ordered) / len(ordered)
    p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "frames_per_round": len(records),
        "rounds": args.rounds,
        "total_frames": len(ordered),
        "mean_ms": round(mean_ms, 4),
        "p95_ms": round(ordered[p95_idx], 4),
        "throughput_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI execution.

    Args:
        argv: Optional argument vector; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status ``0`` on success, ``2`` on invalid input or native errors.
    """
    args = build_parser().parse_args(argv)
    try:
        summary = run_benchmark(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(summary, indent=2)
    print(payload)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
