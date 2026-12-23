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
    """Parse a single request and deterministically release both graphs."""
    args = build_parser().parse_args(argv)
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
        model.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(str(error)) from error
