# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run YOLO26 semantic segmentation on one image."""

import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.yolo26_semseg.runtime.python.cli import (
    build_parser,
    list_models,
    model_path,
    save_results,
)
from utils.py_utils.platforms import resolve_target


def main(argv=None):
    """Resolve the artifact before importing any board dependencies."""
    args = build_parser().parse_args(argv)
    try:
        # Hosts can list the catalog without detecting a board or loading the SDK.
        if args.list_models:
            list_models(args.target)
            return 0

        target = resolve_target(args.target)
        path = args.model_path or model_path(target, args.variant)
        print(target, path)
        if args.dry_run:
            return 0

        # Reject an existing destination before opening a board session.
        if not args.no_save and (args.output.exists() or args.output.is_symlink()):
            raise FileExistsError(f"Output already exists: {args.output}")

        from utils.py_utils.image import read_bgr_image
        from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg

        image = read_bgr_image(args.test_img)
        with closing(YOLO26SemSeg(path, target)) as model:
            result = model.predict(image)
        print("classes", len(set(result.canvas.ravel())))
        if not args.no_save:
            save_results(args.output, result)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
