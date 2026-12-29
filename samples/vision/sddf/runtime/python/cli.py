"""SDDF asset selection, CLI and result presentation."""
import argparse
import json
from pathlib import Path

import cv2

from utils.py_utils.assets import sha256_file

SAMPLE = Path(__file__).resolve().parents[2]


def build_parser():
    """Create the host-safe parser without loading board libraries."""
    parser = argparse.ArgumentParser(description="SDDF camouflaged object detection on RDK X5")
    parser.add_argument("--target", choices=["x5"], default="x5")
    parser.add_argument("--variant", choices=["s", "m", "l"], default="s")
    parser.add_argument("--model", type=Path, help="Override the release BIN with a local build")
    parser.add_argument("--image", type=Path, help="BGR image file (default: bundled owl)")
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--show-score", action="store_true", help="Draw the raw sigmoid score as a percentage")
    parser.add_argument("--output", type=Path, default=Path("sddf-results"))
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def resolve(args):
    """Resolve a pinned release model or an explicit custom BIN, without downloads."""
    variants = json.loads((SAMPLE / "model/variants.json").read_text(encoding="utf-8"))
    # Listing needs only the release manifest, even on a host without BINs.
    if args.list_models:
        for row in variants:
            print(row["size"], row["precision"], row["bin"], row["sha256"])
        return None
    row = next(r for r in variants if r["size"] == args.variant)
    path = args.model or SAMPLE / "model" / row["bin"]
    # A dry run can skip the release BIN. Explicit paths must still exist.
    if not args.dry_run or args.model:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run model/download.sh or pass --model.")
        if args.model is None and sha256_file(path) != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")

    # The exported text features and label indices must stay in the same order.
    labels = json.loads((SAMPLE / "test_data/classes.json").read_text(encoding="utf-8"))
    if len(labels) != 87:
        raise ValueError("Expected 87 OVCOD-D labels")
    source = args.image or SAMPLE / "test_data/owl.jpg"
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {source}")
    return path, image, labels


def save(results, image, labels, directory, show_score=False):
    """Save all detections and render the top class per overlapping object."""
    directory.mkdir(parents=True, exist_ok=True)
    # Preserve every per-class detection in JSON before filtering the preview.
    enriched = [dict(r, label=labels[r["cls"]]) for r in results]
    (directory / "detections.json").write_text(
        json.dumps(enriched, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    canvas = image.copy()
    if results:
        boxes = [(x, y, u-x, v-y) for x, y, u, v in (r["xyxy"] for r in results)]
        # Collapse competing labels for the same region only in the rendered image.
        visible = cv2.dnn.NMSBoxes(boxes, [r["score"] for r in results], 0.0, 0.5)
        for i in list(visible)[:20]:
            row = enriched[int(i)]
            x, y, u, v = map(round, row["xyxy"])
            color = (90, 255, 206)
            cv2.rectangle(canvas, (x, y), (u, v), color, 3)
            text = row["label"]
            if show_score:
                text += f" {row['score']:.2%}"
            cv2.putText(canvas, text, (x, max(y-8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, 2, cv2.LINE_AA)
            print(text)
    if not cv2.imwrite(str(directory / "result.jpg"), canvas):
        raise OSError("Unable to write result.jpg")
    print(f"{len(results)} detections saved in {directory}")
