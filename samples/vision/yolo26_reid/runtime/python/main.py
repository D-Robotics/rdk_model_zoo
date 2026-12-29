# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run YOLO26 person re-identification on one image."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.yolo26_reid.runtime.python.cli import (
    build_parser,
    list_models,
    model_path,
    print_embedding,
    resolve_target,
    show,
)


def main(argv=None):
    """Resolve the artifact before importing any board dependencies."""
    try:
        args = build_parser().parse_args(argv)
        if args.list_models:
            list_models(args.target)
            return 0

        # Keep catalog queries and previews independent of OpenCV and the SDK.
        target = resolve_target(args.target)
        path = args.model_path or model_path(target, args.variant)
        print(target, path)
        if args.dry_run:
            if args.model_path is None:
                show(path)
            return 0

        # Check the destination before allocating board resources.
        if not args.no_save and (args.output.exists() or args.output.is_symlink()):
            raise FileExistsError(f"Output directory already exists: {args.output}")

        from utils.py_utils.image import read_bgr_image
        from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID

        image = read_bgr_image(args.test_img)
        model = Yolo26ReID(path, target, args.resize_type)
        try:
            result = model.predict(image)
            print_embedding(result, args.output, args.no_save)
        finally:
            # Drop the session even if inference or writing the JSON fails.
            model.close()
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
