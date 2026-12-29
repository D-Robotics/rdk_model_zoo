# SPDX-License-Identifier: Apache-2.0
"""Exercise both CLI modes against synthetic Pillow fixtures and a fake SDK."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def check(binary, folder):
    inputs = folder / "images.dat"
    reference = folder / "reference.f32"
    output = folder / "results.json"
    shapes = [(64, 128), (173, 311), (29, 55), (1, 1)]
    with inputs.open("wb") as stream:
        stream.write(struct.pack("<I", len(shapes)))
        for width, height in shapes:
            pixels = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
            resized = Image.fromarray(pixels).resize((128, 256), Image.Resampling.BILINEAR)
            stream.write(struct.pack("<II", width, height))
            stream.write(pixels.tobytes())
            stream.write((np.asarray(resized, dtype=np.int16) - 128).astype(np.int8).transpose(2, 0, 1).tobytes())
    np.tile(np.arange(512, dtype=np.float32), (len(shapes), 1)).tofile(reference)
    args = ["model", inputs, reference, output]
    subprocess.run([binary, *args, "2"], check=True)
    result = json.loads(output.read_text())
    assert result["preprocess_exact"] and result["feature_max_abs_error"] == 0
    subprocess.run([binary, "--benchmark", *args, "2", "1", "3", "2"], check=True)
    result = json.loads(output.read_text())
    assert result["timed_frames"] == len(result["raw_frame_ms"]) == 12
    assert result["functional"]["fixtures_per_worker"] == len(shapes)
    for pre, runtime, post, total in result["raw_frame_ms"]:
        assert abs(pre + runtime + post - total) < 1e-6
    for bad_runs in ("1x", "-1", "0"):
        assert subprocess.run([binary, *args, bad_runs]).returncode != 0
    reference.write_bytes(bytes(reference.stat().st_size))
    assert subprocess.run([binary, *args, "1"]).returncode != 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(sys.argv[1], Path(temp))
