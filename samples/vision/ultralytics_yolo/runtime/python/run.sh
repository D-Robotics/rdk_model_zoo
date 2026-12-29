#!/usr/bin/env bash
# Run one Ultralytics YOLO task on the detected board.
#
# Usage:
#   bash run.sh [task] [extra main.py options]
#
# Examples:
#   bash run.sh
#   bash run.sh detect
#   bash run.sh seg --family yolov8 --platform s100
#   bash run.sh cls --family yolo11 --platform s100
#
# The platform is detected from /sys/class/boardinfo unless --platform is given.
# No Python package is installed by this script: the required packages are part
# of the RDK system image. Install missing packages yourself if the board image
# does not provide them.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN_SCRIPT="${SCRIPT_DIR}/main.py"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[Error] python3 is required." >&2
  exit 1
fi

# Prepare the selected model explicitly before inference; main.py owns options.
# Only translate a leading positional task name (e.g. `bash run.sh seg ...`).
# Forwarding flags directly preserves omitted `--task` so RDK bundles can infer
# the task from metadata.yaml while non-bundle runs still default to `detect`.
if [ $# -eq 0 ]; then
  exec python3 "${MAIN_SCRIPT}"
fi
case "$1" in
  -*) exec python3 "${MAIN_SCRIPT}" "$@" ;;
  *)
    TASK="$1"
    shift
    exec python3 "${MAIN_SCRIPT}" --task "${TASK}" "$@"
    ;;
esac
