"""Run YOLO26 semantic segmentation on one image."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.yolo26_semseg.runtime.python.cli import (
    build_parser,
    list_models,
    model_path,
    resolve_target,
)


def main(argv=None):
    """Resolve the artifact before importing any board dependencies."""
    a = build_parser().parse_args(argv)
    # List the catalog before auto-detection so a host can inspect all boards.
    if a.list_models:
        list_models(a.target)
        return 0

    # An explicit path overrides the release filename for the selected board.
    target = resolve_target(a.target)
    path = a.model_path or model_path(target, a.variant)
    print(target, path)
    if a.dry_run:
        return 0

    # Check the destination before importing image libraries or loading the model.
    if not a.no_save and (a.output.exists() or a.output.is_symlink()):
        raise FileExistsError(a.output)
    import cv2
    from utils.py_utils.image import read_bgr_image
    from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg

    image = read_bgr_image(a.test_img)
    model = YOLO26SemSeg(path, target)
    try:
        result = model.predict(image)
        print("classes", len(set(result.canvas.ravel())))
        if not a.no_save:
            a.output.mkdir(parents=True)
            # Keep the two single-channel ID maps separate from the BGR preview.
            for key in ("canvas", "labels", "overlay"):
                if not cv2.imwrite(
                    str(a.output / (key + ".png")), getattr(result, key)
                ):
                    raise OSError(key)
    finally:
        # Release the session even if decoding or a PNG write fails.
        model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
