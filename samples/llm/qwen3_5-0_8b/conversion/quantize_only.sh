#!/usr/bin/env bash
# Calibrate + quantise without the long BPU compile, to iterate on accuracy.
#   usage: quantize_only.sh <out_dir with config.yaml> <log>
set -u
out=$(cd "$1" && pwd); log=$2; run=$(mktemp -d)
(cd "$run" && exec setsid hb_mapper makertbin --model-type onnx --config "$out/config.yaml") > "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  if grep -q "Start to compile the model" "$log"; then kill -- -$pid 2>/dev/null || kill $pid; break; fi
  sleep 2
done
rm -rf "$run"; ls "$out"/*_quantized_model.onnx
