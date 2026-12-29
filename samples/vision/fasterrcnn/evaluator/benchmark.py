# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Measure ordered person tracking using the Python or C++ runtime's own timers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[1]
TARGETS = ("x5", "s100", "s100p", "s600")


def main(argv=None) -> int:
    """Preview or run one tracking benchmark.

    Args:
        argv: Optional argument list without the script name.

    Returns:
        Runtime exit status, or zero for a successful preview.

    Raises:
        SystemExit: Required arguments, video or runtime executable are missing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, help="board to measure (preview defaults to all)")
    parser.add_argument("--runtime", choices=("python", "cpp"), default="python")
    parser.add_argument("--video", type=Path, default=SAMPLE / "test_data" / "people.mp4")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--dry-run", action="store_true", help="print commands without executing them")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.target:
        parser.error("select the board with --target")

    # Both runtimes measure predict and CPU association over the entire clip.
    commands = []
    for target in ([args.target] if args.target else TARGETS):
        if args.runtime == "python":
            entry = [sys.executable, str(SAMPLE / "runtime/python/main.py")]
        else:
            entry = [str(SAMPLE / "runtime/cpp/build" / target / "fasterrcnn")]
        commands.append(entry + ["--target", target, "--video", str(args.video.expanduser()),
                                 "--threads", str(args.threads), "--no-encode"])

    # Preview stays usable on a host without the SDK, models, video or binary.
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return 0
    if not args.video.expanduser().is_file():
        parser.error(f"video not found: {args.video}")
    try:
        # Pass through the runtime's JSON, diagnostics and exit status.
        return subprocess.run(commands[0], check=False).returncode
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
