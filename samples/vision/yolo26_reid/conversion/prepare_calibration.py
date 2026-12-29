"""Prepare RGB NCHW calibration inputs after checking split independence."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from utils.py_utils.x5_calibration import convert


def prepare(source, validation, output, count):
    """Check source JPEG hashes and publish both toolchain inputs together."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    files = sorted(source.glob("*.jpg"))[:count]
    val = sorted((validation / "query").glob("*.jpg")) + sorted(
        (validation / "bounding_box_test").glob("*.jpg")
    )
    if (
        count <= 0
        or len(files) != count
        or sum(p.parent.name == "query" for p in val) != 3368
        or sum(
            p.parent.name == "bounding_box_test" and not p.name.startswith("-1_")
            for p in val
        )
        != 15913
    ):
        raise ValueError("Incomplete calibration or validation images")

    def digest(p):
        sha = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                sha.update(block)
        return sha.hexdigest()

    hashes = {p.name: digest(p) for p in files}
    if set(hashes.values()).intersection(map(digest, val)):
        raise ValueError("Calibration and validation SHA-256 overlap")
    if len(set(hashes.values())) != count:
        raise ValueError("Expected unique calibration files and full validation split")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "calibration"
        (stage / "s").mkdir(parents=True)
        raw = Path(tmp) / "raw"
        raw.mkdir()
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable image {path}")
            canvas = cv2.resize(image, (448, 448), interpolation=cv2.INTER_LINEAR)
            rgb = np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype="<f4"
            )
            np.save(raw / path.stem, rgb)
            np.save(stage / "s" / path.stem, rgb / 255)
        report = convert(raw, stage / "x5", (1, 3, 448, 448), count)
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    calibration=hashes, validation_count=len(val), overlap=0, x5=report
                ),
                indent=2,
            )
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    prepare(**vars(parser.parse_args()))
