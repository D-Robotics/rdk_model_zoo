#!/usr/bin/env bash
# Quantise the Qwen3.5-0.8B text model for the RDK X5. Runs on the x86 server.
#   usage: quantize_text.sh [s8|s8d8|e4] [output.gguf]
#     s8    ssm_out Q8_0, the rest Q4_0   (chosen: faster, small quality loss)
#     s8d8  ssm_out and ffn_down Q8_0     (quality on par with the public Q4_0 file)
#     e4    everything Q4_0               (smallest, clear quality loss)
#   GATE=q4_0|q8_0  type of ssm_beta_alpha, the gates of the linear attention layers. q8_0 (default) costs
#                   0.3 MB; measured perplexity change is under 0.5 %. The first published s8 file used q4_0.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=${W:-$HOME/qwen35-x5}
V=${1:-s8}
GATE=${GATE:-q8_0}
G=$W/models/gguf
OUT=${2:-$G/qwen3.5-0.8b-x5-$V.gguf}
PY=$W/venv-torch/bin/python

case $V in
  s8)   SSM=q8_0; DOWN=q4_0 ;;
  s8d8) SSM=q8_0; DOWN=q8_0 ;;
  e4)   SSM=q4_0; DOWN=q4_0 ;;
  *) echo "unknown variant: $V" >&2; exit 1 ;;
esac

# 1. official weights -> 16-bit GGUF
[ -f "$G/bf16.gguf" ] ||
  "$PY" "$W/src/llama.cpp/convert_hf_to_gguf.py" "$W/models/hf" --outtype bf16 --outfile "$G/bf16.gguf"

# 2. importance matrix, then map its old tensor names onto the fused ones
[ -f "$G/imatrix.gguf" ] ||
  curl -fL -o "$G/imatrix.gguf" https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/imatrix_unsloth.gguf_file
[ -f "$G/imatrix-fixed.gguf" ] ||
  "$PY" "$HERE/fix_imatrix.py" "$G/imatrix.gguf" "$G/bf16.gguf" "$G/imatrix-fixed.gguf"

# 3. quantise
"$W/build/host/bin/llama-quantize" --imatrix "$G/imatrix-fixed.gguf" \
  --token-embedding-type q4_0 --tensor-type "ssm_out=$SSM" --tensor-type "ffn_down=$DOWN" \
  --tensor-type "ssm_beta_alpha=$GATE" \
  "$G/bf16.gguf" "$OUT" Q4_0 32
echo "wrote $OUT"
