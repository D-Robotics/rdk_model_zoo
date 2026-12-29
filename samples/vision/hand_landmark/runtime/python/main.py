"""Run one image through the selected MediaPipe graphs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from samples.vision.hand_landmark.runtime.python.cli import (
    build_parser,
    select,
    deliver,
)
from utils.py_utils.image import read_bgr_image


def main(argv=None):
    """Run one CLI request and release both graphs even if saving fails.

    Args:
        argv: Option strings without the executable, or None for sys.argv.

    Raises:
        ValueError: Invalid target, inputs or graph metadata.
        RuntimeError: Board inference fails.
        OSError: A required file cannot be read or results cannot be saved.
    """
    args = build_parser().parse_args(argv)
    # Finish previews before importing the image and inference dependencies.
    if not select(args):
        return
    from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline

    image = read_bgr_image(args.image)
    model = HandPipeline(args.palm_model, args.landmark_model, args.target)
    try:
        hands = model.predict(
            image, args.score_thres, args.nms_thres, args.hand_thres, args.max_hands
        )
        deliver(args, hands)
    finally:
        # Free both sessions even when prediction or JSON delivery raises.
        model.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(str(error)) from error
