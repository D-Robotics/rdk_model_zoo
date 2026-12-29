#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 3 )); then
  echo "Usage: $0 MODEL.bin [IMAGE] [RESULTS_DIR]" >&2
  exit 2
fi
sample=$(cd "$(dirname "$0")/.." && pwd)
exec python3 "$sample/evaluator/perf.py" "$1" --image "${2:-$sample/test_data/owl.jpg}" --output "${3:-sddf-perf}"
