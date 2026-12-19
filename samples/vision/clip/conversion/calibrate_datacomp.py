# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prepare 200 distinct training images with the native CLIP preprocessing."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from samples.vision.clip.evaluator.retrieval import digest
from samples.vision.clip.runtime.python.retrieval_images import PROFILES, image_tensor


def calibrate(training, validation, output, profile="datacomp_b32"):
    excluded = {digest(path) for path in validation.glob("*.jpg")}
    if len(list(validation.glob("*.jpg"))) != 5000:
        raise ValueError("Expected COCO val2017 for the exclusion check")
    sources = sorted(training.glob("*.jpg"))
    if len(sources) < 200:
        raise ValueError("Provide at least 200 training photographs")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index in np.random.default_rng(42).permutation(len(sources)):
        path = sources[index]
        source_sha = digest(path)
        if source_sha in excluded:
            continue
        excluded.add(source_sha)
        prepared = image_tensor(cv2.imread(str(path)), profile)
        target = output / f"{len(records):04d}.npy"
        np.save(target, prepared, allow_pickle=False)
        records.append([path.name, source_sha, target.name, digest(target)])
        if len(records) == 200:
            break
    if len(records) != 200:
        raise ValueError("Fewer than 200 distinct images outside validation")
    with output.with_suffix(".json").open("x") as stream:
        json.dump(records, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "validation", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="datacomp_b32")
    calibrate(**vars(parser.parse_args()))
