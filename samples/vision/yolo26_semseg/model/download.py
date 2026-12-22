"""Inspect manual assets without contacting an unpublished endpoint."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from samples.vision.yolo26_semseg.runtime.python.cli import (
    MARCH,
    list_models,
    model_path,
)


def main():
    """Report installation paths and check presence for the selected model."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=["auto", *MARCH], default="auto")
    p.add_argument("--variant", choices=list("nsmlx"), default="n")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.list_models:
        return list_models(a.target)
    path = model_path(a.target, a.variant)
    print("manual sha256: null (unknown)", path)
    if not a.dry_run and not path.is_file():
        p.error("Install a locally converted model at the path above")


if __name__ == "__main__":
    main()
