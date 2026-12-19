#!/usr/bin/env bash
# ==============================================================================
# WIZZA ENGINE v2.0 — NATIVE NVIDIA DGX SPARK (GB10 sm_121a / ARM64) BUILD
# ==============================================================================
# Builds native Linux ARM64 (Grace CPU) + Blackwell GB10 (sm_121a) binaries with
# CUDA 13.0+ FP4 / MXFP8 Tensor Core kernels (wizza_pf_fp4) enabled automatically.
# Also works on x86_64 Linux (H100/H200/B200/RTX 50) by passing CUDA_ARCHS.
#
# Usage:
#   ./build-dgx-spark.sh                 # builds both Qwen4 (40L) & Flash-Next (48L)
#   ./build-dgx-spark.sh q4_lite         # Qwen4-35B-A3B only
#   ./build-dgx-spark.sh flash_next      # Qwen3.8-Flash-Next only
#   CUDA_ARCHS="80;86;89;90;100;120;121" ./build-dgx-spark.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-all}"
CUDA_ARCHS="${CUDA_ARCHS:-121-real;121-virtual}"
JOBS="${JOBS:-$(nproc)}"

build_one() {
  local geo="$1"
  local bdir="build-spark-${geo}"
  local out_name="wizza-engine"
  if [[ "$geo" == "flash_next" ]]; then
    out_name="wizza-flashnext"
  fi
  echo "[WIZZA DGX SPARK] Configuring geometry=${geo} archs=${CUDA_ARCHS} jobs=${JOBS}..."
  cmake -S engine -B "${bdir}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DWIZZA_GEOMETRY="${geo}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
    -DCMAKE_CUDA_FLAGS="--threads 4"
  cmake --build "${bdir}" --target wizza -j "${JOBS}"
  mkdir -p ../bin
  cp -f "${bdir}/wizza-engine" "../bin/${out_name}"
  chmod +x "../bin/${out_name}"
  echo "[WIZZA DGX SPARK] Installed ../bin/${out_name}"
}

if [[ "$TARGET" == "all" ]]; then
  build_one q4_lite
  build_one flash_next
else
  build_one "$TARGET"
fi
