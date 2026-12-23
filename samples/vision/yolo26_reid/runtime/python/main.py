"""Run YOLO26 person re-identification on one image."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.yolo26_reid.runtime.python.cli import (
    build_parser,
    list_models,
    show,
    model_path,
    resolve_target,
)


def main(argv=None):
    """Resolve the artifact before importing any board dependencies."""
    a = build_parser().parse_args(argv)
    if a.list_models:
        list_models(a.target)
        return 0
    target = resolve_target(a.target)
    path = a.model_path or model_path(target, a.variant)
    print(target, path)
    if a.dry_run:
        if a.model_path is None:
            show(path)
        return 0
    if not a.no_save and (a.output.exists() or a.output.is_symlink()):
        raise FileExistsError(a.output)
    import json
    from utils.py_utils.image import read_bgr_image
    from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID

    image = read_bgr_image(a.test_img)
    model = Yolo26ReID(path, target, a.resize_type)
    try:
        result = model.predict(image)
        payload = json.dumps(result[0].tolist(), allow_nan=False)
        print(payload)
        if not a.no_save:
            a.output.mkdir(parents=True)
            (a.output / "embedding.json").write_text(payload + "\n")
    finally:
        model.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
