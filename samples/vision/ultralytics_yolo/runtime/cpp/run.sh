#!/usr/bin/env bash
# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
# Build (out-of-tree) and run the consolidated ultralytics_yolo C++ runtime.
# Set RDK_TARGET to x5, s100, s100p or s600. Run from the sample root
# so the default test_data/ paths resolve.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TARGET=${RDK_TARGET:-${YOLO_TARGET:-}}
case "$TARGET" in
  x5|s100|s100p|s600) ;;
  *) echo "Set RDK_TARGET to x5, s100, s100p or s600." >&2; exit 2 ;;
esac
BUILD_DIR="$SCRIPT_DIR/build/$TARGET"

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" -DRDK_TARGET="$TARGET"
cmake --build "$BUILD_DIR" --parallel

exec "$BUILD_DIR/ultralytics_yolo_cpp" "$@"
