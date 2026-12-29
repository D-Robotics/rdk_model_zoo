"""Local ADE20K artifact selection and command-line options."""

import argparse
from typing import NamedTuple
from pathlib import Path
from samples.vision.yolo26_semseg.model.artifacts import show
from utils.py_utils.platforms import resolve_target

ROOT = Path(__file__).resolve().parents[2]


class Platform(NamedTuple):
    """Describe a board's artifact name and NV12 input format.

    Args:
        target: Board key used as the model subdirectory.
        march: Architecture token embedded in the filename.
        extension: File suffix without a leading dot.
        packed: True for one NV12 buffer, False for separate Y and UV.

    Returns:
        An immutable profile shared by model selection and tensor binding.

    Raises:
        TypeError: Required tuple fields are missing or unexpected.
    """

    target: str
    march: str
    extension: str
    packed: bool


# Keep the filename tokens and the physical input layout in one profile.
_PROFILES = {
    profile.target: profile for profile in (
        Platform("x5", "bayese", "bin", True),
        Platform("s100", "nashe", "hbm", False),
        Platform("s100p", "nashm", "hbm", False),
        Platform("s600", "nashp", "hbm", False),
    )
}
MARCH = {key: value.march for key, value in _PROFILES.items()}


def resolve_platform(target):
    """Resolve board identity before selecting the local artifact profile."""
    return _PROFILES[resolve_target(target)]


def model_path(target, variant):
    """Return the installation path for one concrete target."""
    profile = resolve_platform(target)
    if variant not in tuple("nsmlx"):
        raise ValueError("Unknown variant")
    # Resolve relative to the sample so a launcher can run from any directory.
    return (
        ROOT
        / "model"
        / profile.target
        / f"yolo26{variant}-sem-ade20k.bpu_{profile.march}_640x640_nv12.{profile.extension}"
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
        "--model-path", type=Path, default=None, help="Local artifact override"
    )
    p.add_argument(
        "--test-img", type=Path, default=ROOT / "test_data/bus.jpg", help="BGR image"
    )
    p.add_argument(
        "--output", type=Path, default=Path("result"), help="New output directory"
    )

    # Discovery flags must work before OpenCV or the board SDK is imported.
    p.add_argument(
        "--list-models", action="store_true", default=False, help="List published models"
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
    """Print all published models matching the target filter."""
    # For listing, auto means every published board, even on a host PC.
    for board in MARCH if target == "auto" else [target]:
        for v in "nsmlx":
            show(model_path(board, v))
