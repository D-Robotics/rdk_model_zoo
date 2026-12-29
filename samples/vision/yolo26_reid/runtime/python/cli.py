"""Local ReID artifact selection and command-line options."""

import argparse
from pathlib import Path
from typing import NamedTuple

from samples.vision.yolo26_reid.model.artifacts import show
from utils.py_utils.platforms import resolve_target

# The suffix distinguishes the Market-1501 fine-tune from the MSMT17 weights.
VARIANTS = tuple(size + suffix for suffix in ("", "-market") for size in "nsmlx")
ROOT = Path(__file__).resolve().parents[2]


class Platform(NamedTuple):
    """Describe a board's model filename and NV12 input layout.

    Args:
        target: Board identifier used as the model directory.
        march: Architecture token in the filename.
        extension: Compiled format without the leading dot.
        packed: True for a single NV12 buffer, False for Y and UV tensors.

    Returns:
        An immutable board profile.

    Raises:
        TypeError: A required field is missing.
    """

    target: str
    march: str
    extension: str
    packed: bool


# X5 consumes packed NV12. S boards expose two named uint8 planes.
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
    # Insert "-reid" between the size and the optional "-market" suffix.
    stem = f"yolo26{variant[0]}-reid{variant[1:]}"
    return (
        ROOT
        / "model"
        / profile.target
        / f"{stem}.bpu_{profile.march}_448x448_nv12.{profile.extension}"
    )


def build_parser():
    """Build an SDK-free parser for both artifact listing and board execution."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--target", type=str, choices=["auto", *MARCH], default="auto", help="RDK board"
    )
    parser.add_argument(
        "--variant", type=str, choices=VARIANTS, default="n", help="Model size"
    )
    parser.add_argument(
        "--model-path", type=Path, default=None, help="Local artifact override"
    )
    parser.add_argument(
        "--test-img", type=Path, default=ROOT / "test_data/person.jpg", help="BGR image"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("result"),
        help="Write embedding.json in a new directory (default result)",
    )
    parser.add_argument(
        "--list-models", action="store_true", default=False, help="List published models"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Resolve without loading SDK",
    )
    parser.add_argument(
        "--no-save", action="store_true", default=False, help="Disable file output"
    )
    parser.add_argument(
        "--resize-type", type=int, choices=(0,), default=0, help="Stretch to 448 square"
    )
    return parser


def list_models(target):
    """Print all published models matching the target filter."""
    # Listing with auto includes every board, even on a development host.
    for board in MARCH if target == "auto" else [target]:
        for variant in VARIANTS:
            show(model_path(board, variant))


def print_embedding(result, output, no_save):
    """Print the single embedding and optionally save the same JSON array."""
    import json

    # Strip only the batch dimension so both CLIs emit a flat array.
    payload = json.dumps(result[0].tolist(), allow_nan=False)
    print(payload)
    if not no_save:
        output.mkdir(parents=True)
        (output / "embedding.json").write_text(payload + "\n")
