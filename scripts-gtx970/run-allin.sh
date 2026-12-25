#!/bin/bash
# 全部盛り起動ラッパー（GTX 970）
# 使い方: run-allin.sh <model.gguf> [dense|moe] [追加引数...]
set -euo pipefail
MODEL="${1:?model path}"; KIND="${2:-dense}"; shift 2 || true
BIN="/mnt/hdd/my_programs/llama-allin/llama.cpp/build-cuda/bin/llama-server"

# 共通: 全層GPU、Flash Attention、KV q8_0（帯域節約）、n-gram投機
ARGS=(-m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -c 16384
      --spec-type ${SPEC:-ngram-mod} --host 127.0.0.1 --port 8080)

if [ "$KIND" = "moe" ]; then
  # expertをRAMへ。VRAM余ったら数字を下げる。expertキャッシュ512MiB
  ARGS+=(--n-cpu-moe 38 --moe-cache-mib 512)
fi

exec "$BIN" "${ARGS[@]}" "$@"
