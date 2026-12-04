# CUDAXceed Architecture Fork & Optimization Guide

**CUDAXceed** is the clean, portable CUDA (`sm_61`–`sm_121a`) upstream inference engine base for **Qwen3.8-Flash-Next (`qwen4exp`)**.

Rather than cramming contradictory micro-optimizations for every NVIDIA GPU generation into one monolith, CUDAXceed separates the **portable, verified engine core** from **per-architecture fork packs**:

```text
CUDAXceed (Upstream Portable Base · CX_ARCH_PACK=portable)
 ├── fork -> VoltaXceed     (CX_ARCH_PACK=volta     · sm_70 · mma.m8n8k4 FP16 TC, NL3 LUT, NVLink 2.0)
 ├── fork -> AmpereXceed    (CX_ARCH_PACK=ampere    · sm_80/86 · cp.async, BF16/FP16 m16n8k16, INT8 TC, L2 pin)
 └── fork -> BlackwellXceed (CX_ARCH_PACK=blackwell · sm_120/121 · TMA, native NVFP4/MXFP4 m16n8k64, CUDA 13)
```

## Golden Rules for Zero-Conflict Forks

1. **Core improvements go upstream (`CUDAXceed`)**: GGUF/quant loaders, continuous-batching `serve/`, `multi/` TP+EP, `offload/`/`tier/`, `probe/`, and `ref/` verification live in `CUDAXceed`. Forks pull updates via `git merge upstream/main`.
2. **Fork-specific defaults and optimizations live ONLY under `cmake/fork_default.cmake`, `src/arch/<pack>/`, and `profiles/<pack>/`**:
   - `cmake/fork_default.cmake` — sets fork default `CX_ARCH_PACK` and `CX_CUDA_ARCH` before `enable_language(CUDA)`
   - `src/arch/<pack>/arch_pack.cmake` — adds arch-specific `.cpp`/`.cu` sources and compile definitions/flags
   - `src/arch/<pack>/arch_decode_hooks.cuh` — specialized decode HC-TC / router / L1X kernel hooks
   - `src/arch/<pack>/arch_tc2_table.cuh` — static per-shape decode TC2 winner table
   - `src/arch/<pack>/arch_pf_gemm_hook.cuh` — specialized MoE / dense prefill Tensor-Core GEMM kernels
   - `src/arch/<pack>/arch_registry_hook.cpp` — registers `kern::Entry` / `CardMatch` / `Cost` / `Verdict` without touching upstream `src/kern/registry.cpp`
3. **Every kernel change MUST pass the 1-minute verification gate**:
   ```bash
   ./scripts/cx_verify.sh build-portable portable
   ```

## Build Examples

```bash
# Portable CUDAXceed base (native GPU auto-detect)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCX_NATIVE_ARCH=ON
cmake --build build -j

# Minimal base without DFlash2 drafter plugin
cmake -S . -B build-min -G Ninja -DCMAKE_BUILD_TYPE=Release -DCX_NATIVE_ARCH=ON -DCX_ENABLE_DFLASH2=OFF

# Architecture fork build (e.g., VoltaXceed / AmpereXceed / BlackwellXceed)
cmake -S . -B build-arch -G Ninja -DCMAKE_BUILD_TYPE=Release -DCX_ARCH_PACK=<pack> -DCX_CUDA_ARCH=<sm>-real
```
