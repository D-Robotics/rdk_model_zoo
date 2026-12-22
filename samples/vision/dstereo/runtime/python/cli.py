# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Select DStereo artifacts and deliver source-resolution results."""

import argparse
import json
import os
from pathlib import Path
import math
from utils.py_utils import platforms
from utils.py_utils.assets import sha256_file

ROOT = Path(__file__).resolve().parents[2]
MODELS = json.loads((ROOT / "model/variants.json").read_text())["variants"]


def select_model(target, variant, model=None):
    """Resolve one supported board/version and check its artifact suffix.

    Args:
        target: Board name or auto.
        variant: Graph version.
        model: Optional compiled model path.

    Returns:
        Matching manifest row.
    """
    target = platforms.resolve_target(target)
    actual = platforms.detect_target()
    if actual and actual != target:
        raise ValueError("Local board mismatch")
    if variant == "auto":
        variant = "v2.7" if target == "x5" else "v3.1"
    for row in MODELS:
        if (row["target"], row["variant"]) == (target, variant):
            if model is not None and Path(model).suffix != "." + row["format"]:
                raise ValueError("Wrong model extension")
            return row
    raise ValueError(f"Unsupported DStereo combination {target} {variant}")


def build_parser():
    """Build the SDK-free command interface."""
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument(
        "--target",
        type=str,
        default="auto",
        choices=["auto", "x5", "s100", "s600"],
        help="Execution board",
    )
    p.add_argument(
        "--variant",
        type=str,
        default="auto",
        choices=["auto", "v2.4", "v2.7", "v3.1"],
        help="Graph version",
    )
    p.add_argument("--model", type=Path, default=None, help="Compiled BIN or HBM")
    p.add_argument(
        "--left",
        type=Path,
        default=ROOT / "test_data/left.png",
        help="Rectified left frame",
    )
    p.add_argument(
        "--right",
        type=Path,
        default=ROOT / "test_data/right.png",
        help="Rectified right frame",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dstereo-results"),
        help="Result directory",
    )
    p.add_argument(
        "--fx", type=float, default=None, help="Source focal length in pixels"
    )
    p.add_argument(
        "--baseline", type=float, default=None, help="Stereo baseline in metres"
    )
    p.add_argument(
        "--vis-max-disp", type=float, default=None, help="Color scale maximum in pixels"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Show selection without inference",
    )
    p.add_argument(
        "--list-models",
        action="store_true",
        default=False,
        help="List all supported pairs",
    )

    return p


def parse_args(argv=None):
    """Parse CLI arguments and resolve paths without opening the SDK.

    Args:
        argv: Optional argument sequence.

    Returns:
        Resolved options or None after listing or a dry run.
    """
    p = build_parser()
    a = p.parse_args(argv)
    if (a.fx is None) != (a.baseline is None) or (
        a.fx is not None
        and not all(math.isfinite(x) and x > 0 for x in (a.fx, a.baseline))
    ):
        raise ValueError("Provide finite positive fx and baseline together")
    if a.vis_max_disp is not None and not (
        math.isfinite(a.vis_max_disp) and a.vis_max_disp > 0
    ):
        p.error("Invalid visualization range")
    if a.list_models and a.target == "auto":
        print(json.dumps(MODELS))
        return
    row = select_model(a.target, a.variant, a.model)
    a.variant = row["variant"]
    a.target = row["target"]
    a.model = a.model or ROOT / "model" / row["filename"]
    if a.list_models:
        print(json.dumps(MODELS))
        return
    if a.dry_run:
        print(json.dumps(dict(row, model=str(a.model))))
        return
    return a


def colorize(d, maximum=None):
    """Render positive disparities using Turbo with invalid pixels black."""
    import cv2
    import numpy as np

    limit = maximum or float(d.max()) or 1
    indices = np.rint(np.clip(d / limit, 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)
    color[d <= 0] = 0
    return color


def save_results(a, d, depth):
    """Write numeric planes, preview images and model identity.

    Args:
        a: Resolved CLI options.
        d: Source-pixel disparity.
        depth: Optional depth in metres.
    """
    import cv2
    import numpy as np

    path = a.output_dir
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "disparity.npy", d)
    images = {"disparity_color.png": colorize(d, a.vis_max_disp)}
    if depth is not None:
        np.save(path / "depth_m.npy", depth)
        images["depth_mm.png"] = np.rint(np.clip(depth * 1000, 0, 65535)).astype(
            np.uint16
        )
    else:
        for name in ("depth_m.npy", "depth_mm.png"):
            (path / name).unlink(missing_ok=True)
    for name, image in images.items():
        if not cv2.imwrite(str(path / name), image):
            raise OSError(name)
    report = dict(
        target=a.target,
        variant=a.variant,
        fx=a.fx,
        baseline=a.baseline,
        sha256=sha256_file(a.model),
        HB_DNN_USER_DEFINED_L2M_SIZES=os.getenv("HB_DNN_USER_DEFINED_L2M_SIZES", ""),
    )
    (path / "report.json").write_text(json.dumps(report, indent=2) + "\n")
