# Changelog

All notable changes to **CUDAXceed** (portable CUDA upstream base) and its architecture forks (starting with **VoltaXceed** for NVIDIA Volta `sm_70`) are documented in this file.

---

## [0.1.2] - 2026-11-30

### Speculative Decoding (`DFlash2` Hybrid Fix) & Companion Model Benchmarks
- **DFlash2 Worker NUMA Affinity Fix (`src/spec/dflash2_cuda.cu`)**:
  - Updated `pin_thread_to_device_numa()` to parse the full PCIe `local_cpulist` range mask (e.g. `24-31,88-95`) instead of pinning solely to the node's first core (`std::atoi`), preventing single-core RT IRQ threads (such as PCIe `aerdrv`) from starving the DFlash2 background worker (`avg_main_commit_ms` `125.9 ms -> 0.010 ms`).
  - Enabled `nonblock_handoff = false` by default in single-auxiliary-GPU (`4+1`, `draft_device2 < 0`) hybrid mode unless `VX_DFLASH2_NONBLOCK` is explicitly overridden, eliminating `d=2` poll misses (`+8.5 tok/s` out-of-the-box).
- **Verified Base & Uncensored `NL3-CNY256` + Universal `mtp.vxd` + `vx-p6-ko-dflash2-gen3` Benchmarks (`README.md`)**:
  - Documented verified `4× V100-SXM2 NVLink @ 1,053 MHz` (`#120` 12-prompt `512t`, `relax 0.30`, `0 mismatches`) results: **Base `295.50 -> 318.64 tok/s`** (`2.78×`, Korean avg `290.7`), **Uncensored `297.48 -> 315.47 tok/s`** (`2.74×`, Korean avg `288.0`).

### 한국어 요약 (`v0.1.2`)
- **`dflash2_cuda.cu` 워커 NUMA 전체 코어 마스크 패치 및 `4+1` `nonblock_handoff` 자동 기본값 적용**: 단일 코어 IRQ 기아 스톨(`125.9 ms -> 0.010 ms`)을 근본 해결하고 무플래그 `4+1` 하이브리드에서 **Base `318.64 tok/s` · Uncensored `315.47 tok/s`** (`0 mismatches`) 달성.
- **Base/Uncensored `NL3-CNY256` · 공용 `mtp.vxd` · 자체 제작 `vx-p6-ko-dflash2-gen3` 실측 표와 드래프터 목적 안내를 `README.md`에 반영**.

---

## [0.1.1] - 2026-11-30

### Core Engine & Multi-GPU Serving (`CUDAXceed`)
- **Async 2-Lane `PP` Concurrent Serving (`VX_PP_LANES`, zero-flag auto-probed)**:
  - Enabled `max_lanes() == 2` (`decode_launch` / `decode_wait` with disjoint scratch slots) across `SpecEngine`, `GpuBackend`, and `Scheduler`, overlapping `Stage 0..N-2` and drafter execution behind `Stage N-1` in multi-GPU Pipeline Parallelism (`PP`) serving (`N >= 2`).
  - Automatic 1-lane / 2-lane prober prevents host-CPU contention regressions on NUMA-constrained offload topologies while unlocking large `N=2..8` speedups (`+19%` to `+71%`) with unchanged `TTFT`.
- **Variable-bpw Tightest-Stage `PP` Prefill & OOM Guard**:
  - Raised `pc_avs` safety reserve (`0.35 GB` for multi-request/PP), raised `ws_lend` all-VRAM reserve tail (`240 MB`), capped `Prefiller` workspace allocation via live `cudaMemGetInfo` (`cur_free - 144 MiB`) to eliminate `check_link` `probe_alloc` OOMs, and allowed `sub = 512` on tight static-VRAM `PP` stages to unlock `chunk 4096+` (`3.99×` 32K prefill recovery on `3×16 GB` `IQ3_XXS`).
- **Single-GPU & `PP` Prefill Acceleration & Full-VRAM `PP` `KV-BUDGET`**:
  - Enabled runtime `libcublas` dense prefill GEMM on single-GPU and `PP` paths, vectorized `L4` staging, balanced prefill chunk pass splitting, fixed asymmetric `PP` `KV-BUDGET` residency sizing, and enabled `100% VRAM` batch-MTP scheduling.
- **Exception Safety & Exact-Mode Speculative Compatibility**:
  - Added RAII `cudaStreamEndCapture` unwind guards to all CUDA graph capture sites in `spec_drafter_kernels.cuh` and `dflash2_engine.cuh` so fallback paths never inherit a stream stuck in capture mode.
  - Fixed `enqueue_mtp()` in `--mode exact` / `--mode reproducible` to dispatch `S1` drafter experts directly without falsely rejecting `IQ4_NL` drafter weights.
- **Brand, Install & Hygiene Unification**:
  - Propagated `CX_BRAND_NAME` / `CX_BRAND_SLUG` consistently across `vx --help`, `vx probe`, `vx plan --notice`, `vx serve`, `/v1/models` (`owned_by`), `/api/version`, CMake diagnostics, and `cmake --install` (`share/${CX_BRAND_SLUG}/` with `share/voltaxceed/` lookup fallback).
  - Normalized repository line endings to LF and stripped UTF-8 BOM from `src/prefill/tpep_pf_ops.cu`.

### Volta `sm_70` Verified 9-Topology Roofline Milestones (`VoltaXceed`)
- **`T5` (`16+16+32 GB` Pure-PCIe `PP-3`, `NL3-CNY256`, stock `877.5 MHz`)**: `N=8` concurrent serving **`192.4 → 329.7 tok/s` (`+71.4%`, forced 2L `334.7 tok/s`, `TTFT 704 ms`)**; 32K `pf_hi` **`2,667 tok/s` (`+63.0%`)**.
- **`T3` (`2×16 GB` Pure-PCIe `PP-2`)**: `N=4 172.4 (+68.3%)` / `N=8 160.1 (+42.2%)`, overtaking `1×32 GB` (`135.3`) across every workload.
- **`iq3_n3` (`3×16 GB` NVLink `IQ3_XXS`)**: 32K `pf_hi` **`764 → 3,052 tok/s` (`3.99×`)**; `vx-serve 8×8192` OOM resolved (`N=4 209.9`, `N=8 187.5`, forced 2L `200.0 tok/s`).
- **`T9` (`4×16 GB` NVLink `TP-4+EP-4`)**: 32K `pf_hi` **`5,437 tok/s`** (`IQ3_XXS` `5,611 tok/s`), `N=8` **`527.8 tok/s`** (`TTFT 324 ms`).

### 한국어 요약 (`v0.1.1`)
- **무플래그 비동기 2-레인 `PP` 동시 서빙 (`VX_PP_LANES`)**, **가변 비트폭 최밀 스테이지 `PP` 프리필·OOM 가드**, **단일/`PP` `cuBLAS`·L4 벡터화·균등 패스 프리필**, **CUDA 그래프 캡처 RAII 예외 안전성 및 `--mode exact` MTP 호환 수정**, **전역 브랜드(`CUDAXceed`/`VoltaXceed`) 통일 및 LF/BOM 위생 정리** 완료.

---

## [0.1.0] - 2026-11-29

First public release of **CUDAXceed** (`sm_61`–`sm_121a` portable upstream base) and **VoltaXceed** (`sm_70` Tesla V100-SXM2 / V100-PCIe architecture pack).

### Core Engine & Multi-GPU Parallelism (`CUDAXceed`)
- **Zero-Flag Auto Parallelism (`--stages auto`)**: Automatically discovers local GPUs, probes P2P/PCIe/NVLink bandwidth, and chooses the optimal topology:
  - Full-VRAM 4× NVLink 2.0 or Pure-PCIe rigs: auto-selects **TP-4 + EP-4** (toggleable via `VX_AUTO_TP_EP=0` or `--parallel pp|tp-ep|hybrid`).
  - Asymmetric / offload / mixed-capacity rigs (e.g., `16+16+32 GB` non-NVLink): auto-selects latency-optimal **Pipeline Parallelism (`PP`)** with balanced per-card headroom (`0` violations across `1,200` asymmetric 2-card DP checks and `10,500` ledger cells in `vx sim`).
- **NVLink & Pure-PCIe Host-L3 `TP+EP` AllReduce**:
  - Multi-SM Zero-Bounce Host-L3 AllReduce (`VX_PCIE_AR_FP16`, lock-free `host_flag` barriers, zero PCIe P2P DMA so strict `AMD-Vi` / Intel `VT-d` IOMMU hosts run cleanly with `0` IOMMU faults).
  - NVLink 2.0 4× direct P2P fused AllReduce + batched `Q/K/V` / `Gate/Up` GEMMs.
- **64K Long-Context Chunked Prefill**: Verified up to `65,561` tokens (`ctx=67584`, `2,904.6 tok/s` on 4× V100-SXM2-16GB) with zero OOM and `PfPipeSetupGuard` RAII resource safety.
- **3-Tier Offloading & Speculative Decoding**: VRAM / pinned Host RAM / SSD `ExpertTier` with waterfill scheduling, `DFlash2` / `MTP` speculative decoding (`--drafter`), and 30+ GGUF quantization formats including `NL3`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q4_K`, `Q8_0`, `BF16`, `FP16`.
- **OpenAI & Ollama-Compatible HTTP Server (`vx serve`) & Control CLI (`vx ctl`)**:
  - Continuous batching, SSE streaming, structured JSON grammar (`json_object`), reasoning/thinking toggles, `/api/tags`, `/api/generate`, `/api/chat`, `/api/version`.
  - Loopback security hardening: `Host` DNS-rebinding protection (`403`), browser `Origin` CSRF guard (`403`), `POST Content-Type` check (`415`), `--api-key` bearer auth (`401`), and `--cors-allow-origin`.
- **Portability & Release Hygiene**:
  - Portable `libcublas` resolution (`VX_CUBLAS_LIB` → `RUNPATH` → `LD_LIBRARY_PATH` → `CUDA_HOME` → `/usr/local/cuda/lib64` → `dladdr`), RPATH-free `cmake --install`, Win32 MSVC guards (`LoadLibraryA`/`GetProcAddress`, `CX_ENABLE_DFLASH2 AND NOT WIN32`), and unified `PROJECT_VERSION` + per-fork branding in `vx version` and `/api/version`.
  - Zero-conflict architecture fork layout (`cmake/fork_default.cmake`, `src/arch/<pack>/`, `profiles/<pack>/`).

### Volta `sm_70` Architecture Pack (`VoltaXceed`)
- Hand-tuned Volta `mma.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `arch_tc2_table.cuh`) with zero `nvcc` warnings/remarks under `-DVX_WERROR=ON`.
- Verified roofline performance on 4× Tesla V100-SXM2-16GB (NVLink 2.0 & Pure-PCIe Host-L3) and 3× non-NVLink V100 (`16+16+32 GB`, strict `AMD-Vi` IOMMU), plus `vx gpu-kcheck` (`0 failure(s)`) on both `V100-SXM2-16GB` and `V100-PCIE-32GB`.

### Verification Summary
- `-DVX_WERROR=ON` clean build (`0` warnings / `0` nvcc remarks); CPU-only `-DVX_CUDA=OFF` (`CTest 9/9`); cross-arch `sm_80 + sm_86` `-Werror` compile.
- `vx sim` full suite (`RC=0`): `21` representative rigs (`0` failures), `1,200` asymmetric 2-card DP (`0` violations), `150` S2 (`0` violations), `10,500` ledger/APU cells (`0` violations).
- `ASan + UBSan` (`0` ASan / `0` UBSan errors across all 9 tests).
- `--mode reproducible --check-invariance` (`N=1,2,4`): `0` mismatches on both NVLink 4× and Pure-PCIe 4×.

---

### 한국어 요약 (`v0.1.0`)
- **CUDAXceed** (이식 가능한 범용 CUDA 코어) 및 **VoltaXceed** (NVIDIA Volta `sm_70` 전용 최적화 포크) 최초 정식 릴리스.
- **제로-플래그 `--stages auto`**: NVLink 4× / Pure-PCIe 4× 풀-VRAM 환경은 `TP+EP` 자동 선택, 비대칭(`16+16+32 GB`)·오프로드 환경은 균형 헤드룸 `PP` 자동 선택.
- **Host-L3 Zero-Bounce Pure-PCIe AllReduce**: PCIe P2P DMA 없이 동작하여 엄격한 `AMD-Vi` / `VT-d` IOMMU 환경에서도 `IOMMU=0 / Xid=0`으로 안정 구동.
- **64K 롱컨텍스트 프리필**, **OpenAI·Ollama 호환 `vx serve` + 루프백 보안(DNS 리바인딩/CSRF/Bearer 인증)**, **경고·remark 0건(`-DVX_WERROR=ON`)**, **`vx sim` 위반 0건**, **`CTest 9/9`**, **`vx gpu-kcheck` 실패 0건**, **`reproducible` 배치 불변성 불일치 0건** 검증 완료.
