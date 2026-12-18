# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Extract the pinned IIIT5K parquet split files without executing dataset code."""
import argparse
import hashlib
import json
from pathlib import Path

SPLITS = {
    "train": (2000, "6b7e7da9922fe3b3b3f8dcd3d2b05d14e1b83e1948f523c07d65475cf349a455"),
    "test": (3000, "e7cc35910b4327c7728240abe5b92b24cdf06aecaad4d464ca36fbe900b59d22"),
}


def extract(source, output):
    files = {key: source / f"{key}-00000-of-00001.parquet" for key in SPLITS}
    for key, file in files.items():
        if hashlib.sha256(file.read_bytes()).hexdigest() != SPLITS[key][1]:
            raise ValueError(f"Unverified IIIT5K split {key}")
    import duckdb
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with duckdb.connect(config={"threads": 1}) as db:
        for key, file in files.items():
            rows = db.execute("SELECT image.bytes, text FROM read_parquet(?)", [str(file)]).fetchall()
            if len(rows) != SPLITS[key][0]:
                raise ValueError("Missing test or training words")
            (output / key).mkdir()
            manifest = []
            for index, (raw, text) in enumerate(rows):
                digest = hashlib.sha256(raw).hexdigest()
                if not raw or not text or digest in seen:
                    raise ValueError("Invalid crop or train/test overlap")
                extension = "png" if raw.startswith(b"\x89PNG") else "jpg"
                name = f"{index:04d}.{extension}"
                (output / key / name).write_bytes(raw)
                manifest.append([name, text, digest])
            seen.update(row[2] for row in manifest)
            (output / f"{key}.json").write_text(
                json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    extract(**vars(parser.parse_args()))
