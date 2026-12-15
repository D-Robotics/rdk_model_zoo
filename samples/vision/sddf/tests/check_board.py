"""Compare X5 Python and C++ on a deterministic, evenly spaced OVCOD-D subset."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[2]))
from samples.vision.sddf.runtime.python.detect import SDDFDetector


def compare(a, b):
    """Match same-class boxes one to one at 0.99 IoU and 0.001 score tolerance."""
    pending = set(range(len(b)))
    pairs = 0
    for det in a:
        best = None
        x, y, u, v = det["xyxy"]
        for j in pending:
            other = b[j]
            if det["cls"] != other[0] or abs(det["score"] - other[1]) > .001:
                continue
            l, t, r, d = other[2:]
            inter = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
            union = (u - x)*(v - y) + (r - l)*(d - t) - inter
            iou = inter / union if union else float(np.allclose([x, y, u, v], other[2:], atol=.001))
            if iou >= .99 and (best is None or iou > best[0]):
                best = (iou, j)
        if best:
            pending.remove(best[1])
            pairs += 1
    return pairs


def run(args):
    annotations = json.loads(args.annotations.read_text())
    images = sorted(annotations["images"], key=lambda row: row["id"])
    if not 0 < args.count <= len(images):
        raise ValueError("Invalid subset size")
    detector = SDDFDetector(args.model, threshold=.001)
    cpp = ROOT / "runtime/cpp"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "check"
        flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "opencv4"], text=True)
        subprocess.run(["g++", "-std=c++17", "-O3", "-I", str(cpp/"inc"),
                        str(ROOT/"tests/reference.cpp"), str(cpp/"src/detect.cpp"),
                        *flags.split(), "-ldnn", "-o", str(binary)], check=True)
        selected = [images[i*len(images)//args.count] for i in range(args.count)]
        files = [args.images / r["file_name"] for r in selected]
        output = Path(tmp) / "output.jsonl"
        subprocess.run([str(binary), str(args.model), str(output)],
                       input="".join(f"{p}\n" for p in files), text=True, check=True)
        cpp_rows = output.read_text().splitlines()
        if len(cpp_rows) != len(files):
            raise RuntimeError("Incomplete native output")
        for i, path in enumerate(files):
            py = detector.predict(cv2.imread(str(path)))
            native = json.loads(cpp_rows[i])
            rows.append(dict(id=selected[i]["id"], python=len(py), cpp=len(native),
                             matched=compare(py, native)))
    result = dict(model=args.model.name, sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  threshold=.001, min_iou=.99, score_tolerance=.001, images=len(rows),
                  totals={k: sum(r[k] for r in rows) for k in ("python", "cpp", "matched")}, rows=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["totals"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["model", "annotations", "images", "output"]:
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--count", type=int, default=100)
    run(parser.parse_args())
