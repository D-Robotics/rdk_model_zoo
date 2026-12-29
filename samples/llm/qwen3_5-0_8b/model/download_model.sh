#!/usr/bin/env bash
# Download the Qwen3.5-0.8B files for RDK X5 and check every SHA-256.
#   usage: download_model.sh [all|text]      all (default): text model + vision models; text: text model only
#   MODEL_DIR  where to put the files (default: this directory)
#   HF_ENDPOINT  Hugging Face mirror; hf-mirror.com is tried automatically when huggingface.co fails
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL_DIR=${MODEL_DIR:-$HERE}
REPO=ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF
# file  sha256  role
FILES="qwen3.5-0.8b-x5-s8.gguf 3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd text
mmproj-F16.gguf 56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453 vision
qwen35_vit_x5_448x448.bin c345535cc71e8bb93caca0a3177a726e51407cb8a7ad112daa59bece6ccbe850 vision
qwen35_vit_x5_576x352.bin 7a9decb68deb37d0220b8046b542e017694c47030a4b06b52f534721a6ae6fc6 vision
qwen35_vit_x5_352x576.bin c9e72dc756c3ebc9f380209444074e4b53cf0e4621273642de206c28f8a3aa68 vision"

what=${1:-all}
case $what in all|text) ;; *) echo "usage: $0 [all|text]" >&2; exit 2 ;; esac
mkdir -p "$MODEL_DIR"
ok() { [ -f "$2" ] && printf '%s  %s\n' "$1" "$2" | sha256sum -c --status; }
get() { # file sha256
  local out=$MODEL_DIR/$1 base
  if ok "$2" "$out"; then echo "verified $1"; return; fi
  for base in ${HF_ENDPOINT:-https://huggingface.co} https://hf-mirror.com; do
    curl -fL --retry 5 --retry-delay 3 -C - -o "$out.part" "$base/$REPO/resolve/main/$1" || continue
    if ok "$2" "$out.part"; then mv "$out.part" "$out"; echo "downloaded and verified $1"; return; fi
    echo "SHA-256 mismatch for $1 from $base; deleting it and trying the next server" >&2; rm -f "$out.part"
  done
  echo "ERROR: could not download $1" >&2; exit 1
}
while read -r f sha role; do
  [ "$what" = text ] && [ "$role" != text ] && continue
  get "$f" "$sha"
done <<< "$FILES"
echo "model files in $MODEL_DIR"
