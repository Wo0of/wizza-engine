#!/usr/bin/env bash
# ==============================================================================
# WIZZA ENGINE v2.5.10 — LINUX & NVIDIA DGX SPARK LAUNCHER
# ==============================================================================
# Auto-detects RTX 20/30/40/50, A100, H100/H200, B100/B200, and DGX Spark GB10
# (sm_121, 128 GB Unified Memory) via wizza_autotune.py and starts the API server.
#
# Usage:
#   ./start-wizza-linux.sh                # Qwen4-35B-A3B Hyper (auto-tuned)
#   ./start-wizza-linux.sh focus          # Qwen4-35B-A3B Focus
#   ./start-wizza-linux.sh turbo          # Qwen4-35B-A3B Turbo
#   ./start-wizza-linux.sh lossless       # Qwen4-35B-A3B Lossless
#   ./start-wizza-linux.sh flashnext      # Qwen3.8-Flash-Next IQ2_XS
#   ./start-wizza-linux.sh mistral5       # Mistral 5 Nano
#   ./start-wizza-linux.sh /path/to/model.gguf
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-hyper}"
shift || true

if [[ ! -x "bin/wizza-engine" && "$TARGET" != "mistral5" ]]; then
  echo "[WIZZA] Native Linux binary not found at bin/wizza-engine."
  echo "[WIZZA] Building for this host now (native-v2/build-dgx-spark.sh)..."
  bash native-v2/build-dgx-spark.sh
fi

exec python3 server/wizza_server.py --model "$TARGET" "$@"
