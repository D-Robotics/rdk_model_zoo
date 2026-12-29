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
from samples.vision.yolo26_semseg.runtime.python.cli import (
    MARCH,
    ROOT,
    model_path,
    list_models,
)
from utils.py_utils.platforms import resolve_target, require_execution_target


def main():
    """Forward benchmark flags unchanged after target selection."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=__doc__,
        epilog="Native options include --benchmark --pipeline-streams 1|2 --runs N --rounds N --warmup N --json FILE --output FILE.png --no-save",
    )
    parser.add_argument("--target", choices=["auto", *MARCH], default="auto")
    parser.add_argument("--variant", choices=list("nsmlx"), default="n")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--test-img", type=Path, default=ROOT / "test_data/bus.jpg")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument(
        "--build", action="store_true", help="Configure and compile before running"
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--runtime-source-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--executable-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--pipeline-streams", choices=("1", "2"))
    parser.add_argument("--opencv-threads")
    for key in ("warmup", "runs", "rounds"):
        parser.add_argument("--" + key)
    # Catch duplicate keys in both --key=value and --key value forms.
    seen = set()
    for token in sys.argv[1:]:
        key = token.split("=", 1)[0]
        if key.startswith("--"):
            if key in seen:
                parser.error("Duplicate option " + key)
            seen.add(key)
    args = parser.parse_args()
    # Forward only native options, keeping CMake and board selection here.
    extra = []
    if args.benchmark:
        extra.append("--benchmark")
    if args.no_save:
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
        value = getattr(args, key)
        if value is None:
            continue
        if key not in ("output", "opencv_threads") and not args.benchmark:
            parser.error(key + " requires --benchmark")
        if key.endswith("sha256") and not re.fullmatch("[0-9a-fA-F]{64}", value):
            parser.error("Invalid digest for " + key)
        if key == "output" and (args.benchmark or value.suffix != ".png"):
            parser.error("--output requires PNG in single-image mode")
        if key in ("warmup", "runs", "rounds", "opencv_threads") and not (
            key == "opencv_threads" and value == "all"
        ):
            if (
                not value.isascii()
                or not value.isdecimal()
                or not (int(key != "warmup") <= int(value) <= 2147483647)
            ):
                parser.error("Invalid " + key)
        extra.extend(["--" + key.replace("_", "-"), str(value)])
    if args.list_models:
        return list_models(args.target)
    target = resolve_target(args.target)
    path = args.model_path or model_path(target, args.variant)
    # Separate builds by board so cached SDK paths match the chosen model.
    build = HERE / "build" / target
    command = [
        str(build / "yolo26_semseg"),
        "--model-path",
        str(path),
        "--test-img",
        str(args.test_img),
        *extra,
    ]
    if args.dry_run:
        print(*command)
        return 0
    # Listing and previews work on a host. Only execution needs a board.
    require_execution_target(target)
    if not path.is_file() or not args.test_img.is_file():
        parser.error("Missing model artifact or image")
    if args.build:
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
        parser.error("Native executable unavailable, use --build")
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
