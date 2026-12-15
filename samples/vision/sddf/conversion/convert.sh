#!/usr/bin/env bash
# Reuse the SDDF authors' export graph and OE configuration at one revision.
set -euo pipefail
case ${1:-s} in s|m|l|all) scale=${1:-s} ;; *) echo "Usage: $0 {s|m|l|all} [checkpoint.pth]" >&2; exit 2 ;; esac
if (( $# > 2 )) || [[ $scale == all && $# == 2 ]]; then
  echo "Choose one size when passing a checkpoint" >&2
  exit 2
fi
checkpoint=()
if (( $# == 2 )); then
  test -s "$2" || { echo "Missing checkpoint: $2" >&2; exit 2; }
  checkpoint=("$(realpath "$2")")
fi
revision=27d85049bc79679d46d895c7b38c4cc9c9c0e7ba
dir=${SDDF_WORKSPACE:-"$HOME/.cache/rdk-sddf/$revision"}
if [[ ! -e $dir ]]; then
  mkdir -p "$(dirname "$dir")"
  git clone --no-checkout https://github.com/Zh1fen/SDDF-RDKX5.git "$dir"
  git -C "$dir" checkout --detach "$revision"
fi
if [[ $(git -C "$dir" rev-parse HEAD) != "$revision" ||
      -n $(git -C "$dir" status --short --untracked-files=no) ]]; then
  echo "Use a clean SDDF_WORKSPACE at $revision" >&2
  exit 1
fi
cd "$dir"
bash recipes/prepare.sh
bash recipes/sddf/build.sh "$scale" "${checkpoint[@]}"
