# Changelog

All notable changes to **CUDAXceed** (portable CUDA upstream base) and its architecture forks (starting with **VoltaXceed** for NVIDIA Volta `sm_70`) are documented in this file.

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
