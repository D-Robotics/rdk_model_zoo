#!/usr/bin/env bash
# Vision encoder -> BPU .bin, start to finish (about an hour on a 32-core server).
#   usage: build_vit.sh [H W [STEP]]
#     H W   input size the encoder is compiled for (default 448 448)
#     STEP  calibrate on every STEP-th prepared image (default 1 = all 78). The published 448x448 file used STEP=5 (16 images).
#   W  work directory prepared by setup_server.sh (default ~/qwen35-x5)
set -euo pipefail
H=${1:-448}; WD=${2:-448}; STEP=${3:-1}; P=$(cd "$(dirname "$0")" && pwd); W=${W:-$HOME/qwen35-x5}; cd "$W"; PY=venv-torch/bin/python; N=qwen35_vit_x5_${WD}x$H
"$PY" "$P/prepare_data.py" --dir data --size "$H" "$WD"
CAL=data/calib_${H}x$WD
if [ "$STEP" != 1 ]; then # a subset: every STEP-th file in name order
  SUB=data/calib_${H}x${WD}_step$STEP; rm -rf "$SUB"; mkdir -p "$SUB"
  ls "$CAL" | sort | awk -v s="$STEP" 'NR % s == 1' | while read -r f; do cp "$CAL/$f" "$SUB/"; done; CAL=$SUB; echo "calibration images: $(ls "$CAL" | wc -l)"
fi
IMG=$(ls data/images/coco_*.jpg | head -1)
"$PY" "$P/export_onnx.py" --hf models/hf --out "bpu/$N.onnx" --size "$H" "$WD" --image "$IMG"
# O2: 0.91 s on the board. O1 compiles in 5 minutes but runs at 3.5 s; O3 takes many hours.
"$PY" "$P/make_config.py" --onnx "bpu/$N.onnx" --calib "$CAL" --name "$N" --out "bpu/$N" --opt O2 --jobs 32
mkdir -p "bpu/run_$N"; cd "bpu/run_$N"; PATH=$W/venv-mapper/bin:$PATH hb_mapper makertbin --model-type onnx --config "../$N/config.yaml"
ls -la "$W/bpu/$N/$N.bin"
