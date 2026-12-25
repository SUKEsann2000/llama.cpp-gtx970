#!/bin/bash
# 全部盛り llama.cpp ビルド（GTX 970 / sm_52）
# PC上で実行する。CUDA 12系必須（13はMaxwell切り捨て）。
set -euo pipefail
BASE="${1:-/mnt/hdd/my_programs/llama-allin}"
mkdir -p "$BASE" && cd "$BASE"

# 1. 本体取得（パッチ対応版 v1.1.1）
if [ ! -d llama.cpp ]; then
  git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp.git
fi
cd llama.cpp

# 2. Maxwell MMVQパッチ（decode +8〜28%実測）
if ! grep -q MMVQ_PARAMETERS_MAXWELL ggml/src/ggml-cuda/mmvq.cu; then
  git apply "$BASE/maxwell-mmvq-llama.cpp-v1.1.1.patch"
  echo "maxwell patch applied"
fi

# 3. CUDA版ビルド（sm_52専用、Flash Attention、curl無効）
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 \
  -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j"$(nproc)" --target llama-server llama-cli llama-bench llama-quantize

# 4. Vulkan版も作る（decode同等・prefill劣るが比較用）
cmake -B build-vulkan -DGGML_VULKAN=ON -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan -j"$(nproc)" --target llama-server llama-cli llama-bench

echo "done: $BASE/llama.cpp/build-cuda/bin / build-vulkan/bin"
echo "P0固定（要sudo）: sudo nvidia-smi -ac 3505,1392"
