#!/usr/bin/env bash
# Cross-build llama.cpp for RDK X5 on the x86 server, plus an x86 build for reference checks.
# usage: conversion/build_llama.sh [a55|a55-kleidi|host|all]
#   a55         the one to deploy: CPU text model + optional BPU vision encoder (MTMD_BPU_VIT)
#   a55-kleidi  comparison only; measured slightly slower than the default kernels on the X5
# Needs $W/dnn_include/dnn/*.h, copied from /usr/include/dnn on the board.
set -euo pipefail
W=${W:-$HOME/qwen35-x5}
HERE=$(cd "$(dirname "$0")" && pwd); RT=$HERE/../runtime/cpp
SRC=$W/src/llama.cpp
export X5_CROSS_ROOT=$W/cross
NINJA=$W/cross/usr/bin/ninja
TARGETS="llama-cli llama-server llama-bench llama-mtmd-cli llama-quantize llama-completion"
HOST_TARGETS="$TARGETS llama-perplexity"
COMMON=(-G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF)

patch_bpu() { # add the BPU vision backend to the llama.cpp tree (idempotent)
  cp "$RT"/mtmd-bpu.{h,cpp} "$SRC/tools/mtmd/"
  if ! grep -q MTMD_BPU "$SRC/tools/mtmd/CMakeLists.txt"; then git -C "$SRC" apply "$RT/llama.cpp-bpu.patch"; fi
}
a55() { # $1=build dir, rest = extra flags
  local dir=$1; shift
  # binutils from the unpacked debs need their own libbfd; keep that out of the host tools' way
  LD_LIBRARY_PATH=$X5_CROSS_ROOT/usr/lib/x86_64-linux-gnu \
  cmake -S "$SRC" -B "$W/build/$dir" "${COMMON[@]}" \
    -DCMAKE_TOOLCHAIN_FILE="$HERE/aarch64-x5.cmake" -DX5_CROSS_ROOT="$X5_CROSS_ROOT" \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 \
    -DCMAKE_EXE_LINKER_FLAGS="-L$X5_CROSS_ROOT/usr/aarch64-linux-gnu/lib -static-libstdc++ -static-libgcc" \
    "$@"
  LD_LIBRARY_PATH=$X5_CROSS_ROOT/usr/lib/x86_64-linux-gnu \
  cmake --build "$W/build/$dir" -j "${J:-32}" --target $TARGETS
}
host() {
  cmake -S "$SRC" -B "$W/build/host" "${COMMON[@]}"
  cmake --build "$W/build/host" -j "${J:-32}" --target $HOST_TARGETS
}
case "${1:-all}" in
  a55)        patch_bpu; a55 a55 -DMTMD_BPU=ON -DMTMD_BPU_INCLUDE="$W/dnn_include" ;;
  a55-kleidi) a55 a55-kleidi -DGGML_CPU_KLEIDIAI=ON ;;
  host)       patch_bpu; host ;;
  all)        "$0" a55; "$0" a55-kleidi; "$0" host ;;
esac
