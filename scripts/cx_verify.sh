#!/usr/bin/env bash
# scripts/cx_verify.sh — One-command build + CTest verification gate for CUDAXceed and forks.
set -euo pipefail

BUILD_DIR="${1:-build-verify}"
ARCH_PACK="${2:-portable}"
CUDA_ARCH="${3:-native}"
DFLASH2="${4:-ON}"

echo "[cx_verify] Configuring build=${BUILD_DIR} pack=${ARCH_PACK} arch=${CUDA_ARCH} dflash2=${DFLASH2}"
cmake -S . -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCX_ARCH_PACK="${ARCH_PACK}" \
  -DCX_CUDA_ARCH="${CUDA_ARCH}" \
  -DCX_ENABLE_DFLASH2="${DFLASH2}"

echo "[cx_verify] Building..."
cmake --build "${BUILD_DIR}" -j

echo "[cx_verify] Running CTest suite..."
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "[cx_verify] PASS (${BUILD_DIR}, pack=${ARCH_PACK})"
