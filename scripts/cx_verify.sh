#!/usr/bin/env bash
# scripts/cx_verify.sh — One-command build + CTest verification gate for CUDAXceed and forks.
set -euo pipefail

if ! command -v nvcc >/dev/null 2>&1; then
  for d in "${CUDA_HOME:+${CUDA_HOME}/bin}" "${CUDA_PATH:+${CUDA_PATH}/bin}" "${CUDAToolkit_ROOT:+${CUDAToolkit_ROOT}/bin}" /usr/local/cuda/bin; do
    [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
  done
fi

BUILD_DIR="${1:-build-verify}"
ARCH_PACK="${2:-}"
CUDA_ARCH="${3:-native}"
DFLASH2="${4:-ON}"

EXTRA_ARGS=()
[ -n "${ARCH_PACK}" ] && EXTRA_ARGS+=("-DCX_ARCH_PACK=${ARCH_PACK}")

echo "[cx_verify] Configuring build=${BUILD_DIR} pack=${ARCH_PACK:-<fork-default>} arch=${CUDA_ARCH} dflash2=${DFLASH2}"
cmake -S . -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH="${CUDA_ARCH}" \
  -DCX_ENABLE_DFLASH2="${DFLASH2}" \
  "${EXTRA_ARGS[@]}"

echo "[cx_verify] Building..."
cmake --build "${BUILD_DIR}" -j

echo "[cx_verify] Running CTest suite..."
unset VX_DFLASH2_MODEL VX_DFLASH2_MODEL_DIR VX_DFLASH2_TAP_DIR VX_DFLASH2_DEV VX_DFLASH2_DEVICE VX_DFLASH2_DUMP_MTP_HID
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "[cx_verify] PASS (${BUILD_DIR})"
