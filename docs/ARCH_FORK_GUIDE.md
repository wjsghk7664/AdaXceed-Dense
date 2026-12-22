# CUDAXceed Multi-Architecture Pack & Hub-and-Spoke Fork Guide

**CUDAXceed** unifies all NVIDIA GPU generations (`sm_61` Pascal through `sm_121a` Blackwell) and all LLM/VLM model families (MoE/Hybrid + Universal Dense/VLM) into one upstream codebase while keeping specialized derivative forks (`VoltaXceed`, `AmpereXceed`, `BlackwellXceed`, `VoltaXceed-Dense`, `AmpereXceed-Dense`, `BlackwellXceed-Dense`) conflict-free and lightweight.

---

## 1. Two-Axis Build Topology (`CX_ARCH_PACKS` × `CX_MODEL_SCOPE`)

[`cmake/arch_pack.cmake`](../cmake/arch_pack.cmake) parameterizes every build along two orthogonal axes without modifying `CMakeLists.txt` or core `vx::` namespaces:

1. **Hardware Axis (`CX_ARCH_PACKS`)**:
   - `all` *(upstream default)*: Compiles all installed packs (`volta`, `ampere`, `blackwell`, `portable`) whose target SMs are supported by the active `VX_CUDA_ARCH` / `nvcc` version.
     - Under **CUDA 12.8 / 12.9**, `sm_61..sm_121a` (including Volta `sm_70`) compile together.
     - Under **CUDA 13.0+**, CMake automatically skips `src/arch/volta/*.cu` when `sm_70` is absent from `nvcc --list-gpu-code`, compiling `sm_75..sm_121a` cleanly.
   - Explicit list (e.g. `"ampere;portable"`, `"volta;portable"`, `"blackwell;ampere;portable"`): Compiles only the requested microarchitecture packs plus the mandatory `portable` fallback pack.
2. **Model Scope Axis (`CX_MODEL_SCOPE`)**:
   - `all` *(upstream & `*Xceed` default)*: Builds MoE/Hybrid (`qwen4exp`, `mistral5`, `gemma4`, `ds41`) + Universal Dense/VLM (`src/dense/`).
   - `dense` *(`*Xceed-Dense` lightweight fork default)*: Excludes all MoE translation units and MoE host/CUDA libraries from the build graph, producing a compact `vx` binary plus the fork's compatibility alias (`vxd`, `axd`, or `bxd` via `CX_COMPAT_BIN_ALIAS`).
   - `moe`: Builds MoE/Hybrid families without Universal Dense (`src/dense/`).

---

## 2. Directory Layout & Runtime Multi-Pack Dispatch

Unlike legacy single-pack header shadowing, multiple architecture packs link into the **same binary** and dispatch at runtime by detected GPU `compute_capability`:

```text
CUDAXceed (Upstream Hub · canonical binary: vx)
 ├── cmake/arch_pack.cmake             — Multi-pack & CX_MODEL_SCOPE resolver + fork/profile.cmake loader
 ├── fork/
 │    ├── profile.cmake                — (Optional, committed ONLY in derivative forks; absent in upstream)
 │    └── profiles/                    — Reference profiles (-DCX_FORK_PROFILE=<name>)
 │         ├── voltaxceed.cmake
 │         ├── amperexceed.cmake
 │         ├── blackwellxceed.cmake
 │         ├── voltaxceed-dense.cmake
 │         ├── amperexceed-dense.cmake
 │         └── blackwellxceed-dense.cmake
 ├── src/arch/
 │    ├── execution_tier.h             — Canonical Architecture x Model support matrix (vx arch-matrix)
 │    ├── arch_hooks.h                 — Multi-pack registry & runtime SM dispatch contracts
 │    ├── arch_registry_dispatch.cpp   — Aggregates active packs in priority order -> portable fallback
 │    ├── volta/                       — sm_70 HMMA.884, VTQ 1.0 (64..69), Asymmetric TP+EP (70-real per-TU)
 │    ├── ampere/                      — sm_80/86 m16n8k16 & m16n8k32 IMMA, cp.async, FITQ-128 / FITQ 1.0
 │    ├── blackwell/                   — sm_100a/120a/121a 5th-gen NVFP4 (kind::mxf4nvf4), W4A4 / MXFP8
 │    └── portable/                    — Universal CUDA fallback pack guaranteeing Portable Compat on all SMs
 ├── src/dense/                        — Universal Dense/VLM engine (axd + bxd + vxd unified, vx::dense_fitq1)
 └── src/ds41/                         — Cross-OS / cross-SM DeepSeek-V4.1 CED MoE + Engram + DSpark engine
```

---

## 3. Zero-Conflict Fork ↔ Upstream Workflow

1. **In a Specialized Fork** (e.g., `AmpereXceed`, `BlackwellXceed`, `AmpereXceed-Dense`):
   - Copy the corresponding [`fork/profiles/<name>.cmake`](../fork/profiles/) to `fork/profile.cmake` (5 lines).
   - Add or tune architecture-specific kernels inside `src/arch/<pack>/` (or `src/dense/` for Dense features) while guarding any SM-specific inline PTX behind `#if __CUDA_ARCH__ == ...` so multi-arch fat binaries assemble cleanly on every SM.
2. **Verification Gate Before Merging Back to `CUDAXceed`**:
   - Host build & unit tests: `cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON && cmake --build build-host -j && ctest --test-dir build-host --output-on-failure` (`17/17 PASS`).
   - Multi-arch CUDA build (`-DVX_WERROR=ON`) with zero register spills on hot kernels, `vx gpu-kcheck --synthetic` (`0 failures`), and `vx dense kcheck` (`0 failures`).
   - Full-TDP hardware benchmarks on standardized `sparkDash` (EN) + `sparkDash-KO` (`vx-prefill` 4K/16K/32K + Best-of-3 decode/speculative `T=0.0` & `T=0.7` reporting `E[τ]` and lossless invariance).
3. **Promote in Support Matrix**:
   - Once verified, update [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) and `README.md` to promote that `(ModelFamily, Architecture)` cell from `PortableCompat` (`✅`) to `NativeSpecialized` (`⭐`) and merge cleanly into `CUDAXceed`.

---

## 4. Per-Architecture Engineering Notes

- **Volta (`sm_70` — Tesla V100 16/32 GB, Titan V)**:
  - Requires CUDA 12.8–12.9 for offline `sm_70` SASS compilation; uses 1st-gen `mma.sync.aligned.m8n8k4` FP16 Tensor Cores (`HMMA.884`) and `VTQ 1.0` (`64..69`) Quadpair layouts without `cp.async` or `ldmatrix`.
- **Ampere (`sm_80` GA100 A100 / CMP 170HX & `sm_86` RTX 30-Series / A40 / A6000)**:
  - Size persistent/Split-K waves dynamically from detected SM count (`70` / `82` / `108` / `120–128` SMs); exploit `mma.m16n8k16` FP16/BF16, `mma.m16n8k32` INT8 (`u8×s8` for unsigned FITQ rings), and `STAGES=2|3` `cp.async.cg.16B` (`<= 100 KB` SMEM on `sm_86`, up to `164 KB` on `sm_80`).
- **Blackwell (`sm_100a` B200, `sm_120a` RTX 50-Series, `sm_121a` DGX Spark ARM64 UMA)**:
  - Guard 5th-gen block-scaled FP4/FP8 Tensor Core PTX (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` / `kind::f8f6f4`) strictly under `__CUDA_ARCH__ >= 1200` (or `1000` with `a` feature macros) so `sm_75`/`sm_86` passes in multi-arch builds fall back cleanly.
