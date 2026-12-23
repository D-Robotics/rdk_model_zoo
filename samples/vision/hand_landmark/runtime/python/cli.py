"""Manual artifact selection and JSON delivery."""

import argparse
import json
from pathlib import Path

from utils.py_utils.platforms import resolve_target

TARGETS = ("x5", "s100", "s100p", "s600")


def build_parser():
    """Build a host-safe parser without SDK imports."""
    p = argparse.ArgumentParser(description="MediaPipe hand landmarks")
    p.add_argument("--target", choices=("auto", *TARGETS), default="auto")
    p.add_argument("--palm-model", type=Path)
    p.add_argument("--landmark-model", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--score-thres", type=float, default=0.5)
    p.add_argument("--nms-thres", type=float, default=0.3)
    p.add_argument("--hand-thres", type=float, default=0.5)
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--skip-palm", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def select(args):
    """Resolve a manual pair or finish a host-only command."""
    if args.list_models:
        for target in TARGETS:
            ext = ".bin" if target == "x5" else ".hbm"
            print(target, "palm" + ext, "landmark" + ext, "manual")
        return False
    args.target = resolve_target(args.target)
    if args.max_hands < 1 or not all(
        0 <= x <= 1 for x in (args.score_thres, args.nms_thres, args.hand_thres)
    ):
        raise ValueError("Invalid thresholds or max-hands")
    if args.skip_palm:
        args.palm_model = None
    for model in (args.palm_model, args.landmark_model):
        if model and model.suffix != (".bin" if args.target == "x5" else ".hbm"):
            raise ValueError("Model suffix does not match target")
    if args.dry_run:
        print(json.dumps(vars(args), default=str))
        return False
    if (
        not args.image
        or not args.landmark_model
        or not (args.skip_palm or args.palm_model)
    ):
        raise ValueError(
            "Supply --image, --landmark-model and either --palm-model or --skip-palm"
        )
    return True


def deliver(args, hands):
    """Write the same JSON array to stdout and optionally hands.json."""
    data = json.dumps(hands, allow_nan=False)
    print(data)
    if not args.no_save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "hands.json").write_text(data + "\n")
