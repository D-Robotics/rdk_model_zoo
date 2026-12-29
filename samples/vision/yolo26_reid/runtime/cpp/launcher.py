# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Resolve board identity before building the native executable."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from samples.vision.yolo26_reid.runtime.python.cli import (
    MARCH,
    VARIANTS,
    ROOT,
    model_path,
    list_models,
    show,
)
from utils.py_utils.platforms import resolve_target, require_execution_target


def main():
    """Forward benchmark flags unchanged after target selection."""
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__,
        epilog="Native options include --benchmark --pipeline-streams 1|2 --runs N --rounds N --warmup N --json FILE --output FILE.json --no-save",
    )
    p.add_argument("--target", choices=["auto", *MARCH], default="auto")
    p.add_argument("--variant", choices=VARIANTS, default="n")
    p.add_argument("--model-path", type=Path)
    p.add_argument("--test-img", type=Path, default=ROOT / "test_data/person.jpg")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--list-models", action="store_true")
    p.add_argument(
        "--build", action="store_true", help="Configure and compile before running"
    )
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--json", type=Path)
    p.add_argument("--runtime-source-sha256")
    p.add_argument("--executable-sha256")
    p.add_argument("--pipeline-streams", choices=("1", "2"))
    p.add_argument("--opencv-threads")
    for key in ("warmup", "runs", "rounds"):
        p.add_argument("--" + key)
    p.add_argument("--resize-type", choices=("0",), default=None, help="Stretch only")

    # Treat --key=value and --key value as the same option before parsing.
    seen = set()
    for token in sys.argv[1:]:
        key = token.split("=", 1)[0]
        if key.startswith("--"):
            if key in seen:
                p.error("Duplicate option " + key)
            seen.add(key)
    a = p.parse_args()

    # Forward only explicit overrides so the native parser owns its defaults.
    extra = [] if a.resize_type is None else ["--resize-type", a.resize_type]
    if a.benchmark:
        extra.append("--benchmark")
    if a.no_save:
        extra.append("--no-save")
    for key in (
        "output",
        "json",
        "runtime_source_sha256",
        "executable_sha256",
        "pipeline_streams",
        "opencv_threads",
        "warmup",
        "runs",
        "rounds",
    ):
        value = getattr(a, key)
        if value is None:
            continue
        if key not in ("output", "opencv_threads") and not a.benchmark:
            p.error("--" + key.replace("_", "-") + " requires --benchmark")
        if key.endswith("sha256") and not re.fullmatch("[0-9a-fA-F]{64}", value):
            p.error("Invalid digest for " + key)
        if key == "output" and a.benchmark:
            p.error("--benchmark uses --json, not --output")
        if key == "output" and value.suffix != ".json":
            p.error("--output requires a .json suffix in single-image mode")
        if key in ("warmup", "runs", "rounds", "opencv_threads") and not (
            key == "opencv_threads" and value == "all"
        ):
            if (
                not value.isascii()
                or not value.isdecimal()
                or not (int(key != "warmup") <= int(value) <= 2147483647)
            ):
                p.error("Invalid " + key)
        extra.extend(["--" + key.replace("_", "-"), str(value)])
    if a.list_models:
        return list_models(a.target)
    target = resolve_target(a.target)
    path = a.model_path or model_path(target, a.variant)
    # Separate build trees prevent reusing a binary linked to another SDK.
    build = HERE / "build" / target
    command = [
        str(build / "yolo26_reid"),
        "--model-path",
        str(path),
        "--test-img",
        str(a.test_img),
        *extra,
    ]
    if a.dry_run:
        if a.model_path is None:
            show(path)
        print(*command)
        return 0

    # Host previews stop above. Check the local board before building or running.
    require_execution_target(target)
    if not path.is_file() or not a.test_img.is_file():
        p.error("Missing model or image")
    if a.build:
        subprocess.run(
            [
                "cmake",
                "-S",
                HERE,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DRDK_TARGET={target}",
            ],
            check=True,
        )
        subprocess.run(["cmake", "--build", build, "-j2"], check=True)
    if not Path(command[0]).is_file():
        p.error("Native executable unavailable, use --build")
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
