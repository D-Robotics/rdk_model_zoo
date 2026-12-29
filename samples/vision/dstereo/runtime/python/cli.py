# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""CLI argument parsing, variant selection, visualization, and result IO for DStereo.

This module stays free of board SDK imports so ``--help``, ``--list-models``,
and ``--dry-run`` execute cleanly on any development host.
"""

import argparse
import json
import math
import os
from pathlib import Path

from utils.py_utils import platforms
from utils.py_utils.assets import sha256_file

ROOT = Path(__file__).resolve().parents[2]
MODELS = json.loads((ROOT / "model/variants.json").read_text(encoding="utf-8"))[
    "variants"
]


def select_model(target, variant, model=None):
    """Resolve one supported target/variant row and validate its model suffix.

    Args:
        target: Requested board identifier (``auto``, ``x5``, ``s100``, ``s600``).
        variant: Requested graph version (``auto``, ``v2.4``, ``v2.7``, ``v3.1``).
        model: Optional explicit path to a compiled ``.bin`` or ``.hbm`` model.

    Returns:
        Matching variant dictionary from ``model/variants.json``.

    Raises:
        ValueError: If the target disagrees with the local board, the model
            extension mismatches the platform format, or the combination is
            unsupported.
    """
    # Resolve target identity and prevent running a mismatched board profile.
    resolved_target = platforms.resolve_target(target)
    detected_board = platforms.detect_target()
    if detected_board and detected_board != resolved_target:
        raise ValueError("Local board mismatch")

    # Map 'auto' to the default variant per hardware family.
    resolved_variant = variant
    if resolved_variant == "auto":
        resolved_variant = "v2.7" if resolved_target == "x5" else "v3.1"

    for row in MODELS:
        if (row["target"], row["variant"]) == (resolved_target, resolved_variant):
            if model is not None and Path(model).suffix != "." + row["format"]:
                raise ValueError("Wrong model extension")
            return row
    raise ValueError(
        f"Unsupported DStereo combination {resolved_target} {resolved_variant}"
    )


def build_parser():
    """Build the SDK-free CLI parser for DStereo Python inference.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--target",
        type=str,
        default="auto",
        choices=["auto", "x5", "s100", "s600"],
        help="Execution board",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="auto",
        choices=["auto", "v2.4", "v2.7", "v3.1"],
        help="Graph version",
    )
    parser.add_argument("--model", type=Path, default=None, help="Compiled BIN or HBM")
    parser.add_argument(
        "--left",
        type=Path,
        default=ROOT / "test_data/left.png",
        help="Rectified left frame",
    )
    parser.add_argument(
        "--right",
        type=Path,
        default=ROOT / "test_data/right.png",
        help="Rectified right frame",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dstereo-results"),
        help="Result directory",
    )
    parser.add_argument(
        "--fx", type=float, default=None, help="Source focal length in pixels"
    )
    parser.add_argument(
        "--baseline", type=float, default=None, help="Stereo baseline in metres"
    )
    parser.add_argument(
        "--vis-max-disp",
        type=float,
        default=None,
        help="Color scale maximum in pixels",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Show selection without inference",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        default=False,
        help="List all supported pairs",
    )
    return parser


def parse_args(argv=None):
    """Parse CLI options, validate calibration flags, and resolve model paths.

    Args:
        argv: Optional list of CLI tokens (defaults to ``sys.argv[1:]``).

    Returns:
        Resolved ``argparse.Namespace`` ready for inference, or ``None`` after
        handling ``--list-models`` or ``--dry-run``.

    Raises:
        ValueError: If ``--fx`` / ``--baseline`` are incomplete or non-positive,
            or if the requested target/variant pair is unsupported.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Metric depth requires both focal length and baseline to be finite positive values.
    if (args.fx is None) != (args.baseline is None) or (
        args.fx is not None
        and not all(math.isfinite(val) and val > 0 for val in (args.fx, args.baseline))
    ):
        raise ValueError("Provide finite positive fx and baseline together")

    if args.vis_max_disp is not None and not (
        math.isfinite(args.vis_max_disp) and args.vis_max_disp > 0
    ):
        parser.error("Invalid visualization range")

    # Allow listing all supported models on a host without board identity.
    if args.list_models and args.target == "auto":
        print(json.dumps(MODELS))
        return None

    variant_row = select_model(args.target, args.variant, args.model)
    args.variant = variant_row["variant"]
    args.target = variant_row["target"]
    args.model = args.model or (ROOT / "model" / variant_row["filename"])

    if args.list_models:
        print(json.dumps(MODELS))
        return None
    if args.dry_run:
        print(json.dumps(dict(variant_row, model=str(args.model))))
        return None
    return args


def colorize(disparity, maximum=None):
    """Render positive disparities with OpenCV Turbo colormap and black invalids.

    Args:
        disparity: Float32 disparity map with shape ``(H, W)`` in source pixels.
        maximum: Optional positive upper bound for normalization.

    Returns:
        BGR uint8 visualization image with shape ``(H, W, 3)``.
    """
    import cv2
    import numpy as np

    # Normalize disparity to [0, 255] and mask non-positive pixels to black.
    scale_max = maximum or float(disparity.max()) or 1.0
    indices = np.rint(np.clip(disparity / scale_max, 0.0, 1.0) * 255.0).astype(np.uint8)
    color_map = cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)
    color_map[disparity <= 0] = 0
    return color_map


def save_results(args, disparity, depth):
    """Persist disparity/depth arrays, preview PNGs, and provenance JSON.

    Args:
        args: Resolved CLI namespace containing ``output_dir``, ``model``, and
            optional calibration values.
        disparity: Float32 source-pixel disparity map with shape ``(H, W)``.
        depth: Optional float32 metric depth map (metres) with shape ``(H, W)``.

    Raises:
        OSError: If writing any PNG preview fails.
    """
    import cv2
    import numpy as np

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save raw float32 disparity and its Turbo color preview.
    np.save(output_dir / "disparity.npy", disparity)
    images = {"disparity_color.png": colorize(disparity, args.vis_max_disp)}

    # Save metric depth when calibrated; otherwise clear stale depth files.
    if depth is not None:
        np.save(output_dir / "depth_m.npy", depth)
        # Convert metres to uint16 millimetres, saturating at 65.535 m.
        images["depth_mm.png"] = np.rint(np.clip(depth * 1000.0, 0, 65535)).astype(
            np.uint16
        )
    else:
        for stale_name in ("depth_m.npy", "depth_mm.png"):
            (output_dir / stale_name).unlink(missing_ok=True)

    for filename, image in images.items():
        if not cv2.imwrite(str(output_dir / filename), image):
            raise OSError(filename)

    # Record run metadata and artifact SHA-256 for reproducibility.
    report = dict(
        target=args.target,
        variant=args.variant,
        fx=args.fx,
        baseline=args.baseline,
        sha256=sha256_file(args.model),
        HB_DNN_USER_DEFINED_L2M_SIZES=os.getenv("HB_DNN_USER_DEFINED_L2M_SIZES", ""),
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
