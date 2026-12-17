#!/usr/bin/env bash
# One-time setup of the x86_64 Ubuntu 22.04 build server. No root, no Docker: everything goes to $W.
set -euo pipefail
W=${W:-$HOME/qwen35-x5}; mkdir -p "$W"/{debs,cross,models/{hf,gguf},logs,src,bpu,data}; cd "$W/debs"
apt-get download g++-11-aarch64-linux-gnu gcc-11-aarch64-linux-gnu gcc-11-aarch64-linux-gnu-base cpp-11-aarch64-linux-gnu \
  binutils-aarch64-linux-gnu libc6-arm64-cross libc6-dev-arm64-cross linux-libc-dev-arm64-cross libgcc-11-dev-arm64-cross \
  libgcc-s1-arm64-cross libstdc++-11-dev-arm64-cross libstdc++6-arm64-cross libgomp1-arm64-cross libitm1-arm64-cross \
  libatomic1-arm64-cross libasan6-arm64-cross liblsan0-arm64-cross libtsan0-arm64-cross libubsan1-arm64-cross \
  libhwasan0-arm64-cross gcc-11-cross-base gcc-12-cross-base ninja-build
for d in *.deb; do dpkg -x "$d" ../cross; done
[ -d "$W/src/llama.cpp" ] || git clone --depth 1 -b b13171 https://github.com/ggml-org/llama.cpp "$W/src/llama.cpp"
cd "$W"; command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
[ -d venv-mapper ] || { uv venv -p 3.10 venv-mapper; uv pip install -p venv-mapper/bin/python rdkx5-yolo-mapper==1.0.1; }
[ -d venv-torch ] || { uv venv -p 3.10 venv-torch; uv pip install -p venv-torch/bin/python torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cpu
  uv pip install -p venv-torch/bin/python "transformers>=5.2" accelerate safetensors pillow numpy onnx onnxruntime gguf; }
for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja \
  model.safetensors.index.json model.safetensors-00001-of-00001.safetensors; do
  [ -f "models/hf/$f" ] || curl -fL --retry 5 -C - -o "models/hf/$f" "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/$f"; done
echo "Next: copy /usr/include/dnn from the board to $W/dnn_include/dnn, then run conversion/build_llama.sh"
