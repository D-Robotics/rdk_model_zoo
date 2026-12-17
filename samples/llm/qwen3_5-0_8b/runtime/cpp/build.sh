#!/usr/bin/env bash
# Build llama.cpp b13171 with the BPU vision backend on the RDK X5 itself (about 25 minutes on 6 cores).
#   usage: build.sh            build from source into ./build/bin
#          PREBUILT=1 build.sh download the same programs, built with conversion/build_llama.sh, instead
#   JOBS   parallel compile jobs (default 6; 8 can run out of memory next to a running model)
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=$HERE/build/bin
if [ "${PREBUILT:-0}" = 1 ]; then
  PKG=qwen35-x5-runtime.tar.gz; SHA=cce068bec271234d6f73a5ac1900cc2d2afcacc360afbeed62260492a09738b2
  URL=${HF_ENDPOINT:-https://huggingface.co}/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF/resolve/main/$PKG
  mkdir -p "$HERE/build"; curl -fL --retry 5 -C - -o "$HERE/build/$PKG" "$URL"
  printf '%s  %s\n' "$SHA" "$HERE/build/$PKG" | sha256sum -c -
  T=$(mktemp -d); tar -xzf "$HERE/build/$PKG" -C "$T" ./bin/a55; mkdir -p "$OUT"; cp "$T"/bin/a55/* "$OUT"/; rm -rf "$T"
  ls -la "$OUT"; exit 0
fi
[ -f /usr/include/dnn/hb_dnn.h ] || { echo "ERROR: /usr/include/dnn/hb_dnn.h not found; install the board's hobot-dnn package" >&2; exit 1; }
cd "$HERE/build" 2>/dev/null || { mkdir -p "$HERE/build"; cd "$HERE/build"; }
[ -d llama.cpp ] || git clone --depth 1 -b b13171 https://github.com/ggml-org/llama.cpp
cp "$HERE/mtmd-bpu.h" "$HERE/mtmd-bpu.cpp" llama.cpp/tools/mtmd/
grep -q MTMD_BPU llama.cpp/tools/mtmd/CMakeLists.txt || git -C llama.cpp apply "$HERE/llama.cpp-bpu.patch"
cmake -S llama.cpp -B cmake-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 \
  -DMTMD_BPU=ON -DMTMD_BPU_INCLUDE=/usr/include
cmake --build cmake-build -j "${JOBS:-6}" --target llama-cli llama-server llama-mtmd-cli llama-bench
mkdir -p "$OUT"; cp cmake-build/bin/llama-cli cmake-build/bin/llama-server cmake-build/bin/llama-mtmd-cli cmake-build/bin/llama-bench "$OUT"/
ls -la "$OUT"
