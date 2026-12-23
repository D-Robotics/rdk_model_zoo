"""Local ReID artifact selection and command-line options."""

import argparse
from typing import NamedTuple
from pathlib import Path
from samples.vision.yolo26_reid.model.artifacts import show
from utils.py_utils.platforms import resolve_target

VARIANTS = tuple(size + suffix for suffix in ("", "-market") for size in "nsmlx")
ROOT = Path(__file__).resolve().parents[2]


class Platform(NamedTuple):
    """Associate each artifact suffix with its board input protocol."""

    target: str
    march: str
    extension: str
    packed: bool


_PROFILES = {
    profile.target: profile
    for profile in (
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
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    return (
        ROOT
        / "model"
        / profile.target
        / f"yolo26{variant[0]}-reid{variant[1:]}.bpu_{profile.march}_448x448_nv12.{profile.extension}"
    )


def build_parser():
    """Build an SDK-free parser for both artifact listing and board execution."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--target", type=str, choices=["auto", *MARCH], default="auto", help="RDK board"
    )
    p.add_argument(
        "--variant", type=str, choices=VARIANTS, default="n", help="Model size"
    )
    p.add_argument(
        "--model-path", type=Path, default=None, help="Local artifact override"
    )
    p.add_argument(
        "--test-img", type=Path, default=ROOT / "test_data/person.jpg", help="BGR image"
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("result"),
        help="Write embedding.json in a new directory (default result)",
    )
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
    p.add_argument(
        "--resize-type", type=int, choices=(0,), default=0, help="Stretch to 448 square"
    )
    return p


def list_models(target):
    """Print all published models matching the target filter."""
    for board in MARCH if target == "auto" else [target]:
        for v in VARIANTS:
            show(model_path(board, v))
