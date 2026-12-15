"""Run the complete OVCOD-D split on X5, then score its boxes on a host."""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from utils.py_utils.assets import sha256_file


def load_images(annotations):
    """Reject partial or reordered class definitions for this benchmark."""
    data = json.loads(annotations.read_text(encoding="utf-8"))
    if [c["id"] for c in data["categories"]] != list(range(87)):
        raise ValueError("Expected OVCOD-D categories 0-86")
    images = {r["id"]: r["file_name"] for r in data["images"]}
    if len(images) != 4354 or len(data["images"]) != 4354:
        raise ValueError("Expected 4354 unique images")
    return images


def predict(args, images):
    """Save one result per image, including empty predictions."""
    import cv2
    from samples.vision.sddf.runtime.python.detect import SDDFDetector

    detector = SDDFDetector(args.model, threshold=0.001)
    temporary = args.results.with_suffix(".part")
    with gzip.open(temporary, "wt", compresslevel=1) as out:
        for index, (key, filename) in enumerate(images.items(), 1):
            image = cv2.imread(str(args.images / filename))
            if image is None:
                raise ValueError(f"Cannot read {filename}")
            out.write(json.dumps({"id": key, "detections": detector.predict(image)},
                                 allow_nan=False) + "\n")
            if index % 100 == 0:
                print(index, "/", len(images), flush=True)
    temporary.replace(args.results)
    print("BIN SHA-256", sha256_file(args.model))


def read_boxes(path, images):
    """Convert xyxy to LVIS xywh and require one row per image ID."""
    unseen = set(images)
    rows = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            key = record["id"]
            if key not in unseen or len(record["detections"]) > 300:
                raise ValueError(f"Unexpected result for image {key}")
            unseen.remove(key)
            for box in record["detections"]:
                x, y, right, bottom = box["xyxy"]
                if not 0 <= box["cls"] < 87 or not 0 <= box["score"] <= 1:
                    raise ValueError(f"Invalid detection for {key}")
                rows.append(dict(image_id=key, category_id=box["cls"],
                                 bbox=[x, y, right-x, bottom-y], score=box["score"]))
    if unseen:
        raise ValueError(f"Missing {len(unseen)} predictions")
    return rows


def score(args, images):
    """Report LVIS bounding-box AP on the 0-100 scale."""
    import numpy as np
    from lvis import LVIS, LVISEval, LVISResults

    if "float" not in vars(np):  # Compatibility with LVIS 0.5.3.
        np.float = float
    gt = LVIS(str(args.annotations))
    rows = read_boxes(args.results, images)
    if not rows:
        print('{"AP": 0.0, "AP50": 0.0, "AP75": 0.0}')
        return
    evaluation = LVISEval(gt, LVISResults(gt, rows, max_dets=300), "bbox")
    evaluation.params.img_ids = sorted(images)
    evaluation.run()
    metrics = evaluation.get_results()
    print(json.dumps({key: 100 * float(metrics[key]) for key in ["AP", "AP50", "AP75"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "score"])
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--model", type=Path)
    options = parser.parse_args()
    if options.action == "predict" and (not options.model or not options.images):
        parser.error("predict requires --images and --model")
    run = predict if options.action == "predict" else score
    run(options, load_images(options.annotations))
