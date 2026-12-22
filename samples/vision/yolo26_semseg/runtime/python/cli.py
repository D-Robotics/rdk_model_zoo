"""Local ADE20K artifact selection and command-line options."""

import argparse
from pathlib import Path
from utils.py_utils.platforms import resolve_target

ROOT = Path(__file__).resolve().parents[2]
MARCH = {"x5": "bayese", "s100": "nashe", "s100p": "nashm", "s600": "nashp"}


def model_path(target, variant):
    """Return the manual installation path for one concrete target."""
    target = resolve_target(target)
    if variant not in tuple("nsmlx"):
        raise ValueError("Unknown variant")
    ext = "bin" if target == "x5" else "hbm"
    return (
        ROOT
        / "model"
        / target
        / f"yolo26{variant}-sem-ade20k.bpu_{MARCH[target]}_640x640_nv12.{ext}"
    )


def build_parser():
    """Build an SDK-free parser for both artifact listing and board execution."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--target", type=str, choices=["auto", *MARCH], default="auto", help="RDK board"
    )
    p.add_argument(
        "--variant", type=str, choices=list("nsmlx"), default="n", help="Model size"
    )
    p.add_argument(
        "--model-path", type=Path, default=None, help="Manual artifact override"
    )
    p.add_argument(
        "--test-img", type=Path, default=ROOT / "test_data/bus.jpg", help="BGR image"
    )
    p.add_argument(
        "--output", type=Path, default=Path("result"), help="New output directory"
    )
    p.add_argument(
        "--list-models", action="store_true", default=False, help="List manual paths"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Resolve without loading SDK",
    )
    p.add_argument(
        "--no-save", action="store_true", default=False, help="Disable file output"
    )
    return p


def list_models(target):
    """Print all manual paths matching the target filter."""
    for board in MARCH if target == "auto" else [target]:
        for v in "nsmlx":
            print("manual sha256: null (unknown)", model_path(board, v))
