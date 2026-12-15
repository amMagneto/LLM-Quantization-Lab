#!/usr/bin/env sh
# Pinned llama.cpp source build for Linux/macOS. Windows uses the prebuilt
# b13171 win-cpu-x64 archive in vendor/llama.cpp instead (see README.md).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
RELEASE=b13171
cd "$ROOT"
mkdir -p vendor/llama.cpp-src
if [ ! -d vendor/llama.cpp-src/llama.cpp ]; then
    git clone --depth 1 --branch "$RELEASE" https://github.com/ggml-org/llama.cpp vendor/llama.cpp-src/llama.cpp
fi
cmake -S vendor/llama.cpp-src/llama.cpp -B vendor/llama.cpp-src/llama.cpp/build \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build vendor/llama.cpp-src/llama.cpp/build --config Release -j
echo "Built binaries are in vendor/llama.cpp-src/llama.cpp/build/bin"
echo "Point configs/variants.yaml at them if you use this path instead of the Windows prebuilt."
