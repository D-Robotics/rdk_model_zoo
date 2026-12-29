"""Run a single SDDF image from the command line."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.vision.sddf.runtime.python.cli import build_parser, resolve, save
from samples.vision.sddf.runtime.python.detect import SDDFDetector


def main(argv=None):
    """Run the selected CLI mode and return its process exit code."""
    args = build_parser().parse_args(argv)
    try:
        selected = resolve(args)
        # Model listing exits before reading an image or creating a detector.
        if selected is None:
            return 0
        path, image, labels = selected
        detector = SDDFDetector(path, args.target, args.threshold)
        # Preprocessing works on a host because only infer loads the board SDK.
        if args.dry_run:
            packed, _ = detector.preprocess(image)
            print(f"{path.name} | NV12 640x640 | {packed.size} bytes | {len(labels)} classes")
            return 0

        results = detector.predict(image)
        save(results, image, labels, args.output, show_score=args.show_score)
        return 0
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        print(f"SDDF: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
