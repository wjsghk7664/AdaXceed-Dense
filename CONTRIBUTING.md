# Contributing to CUDAXceed

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

Welcome! **CUDAXceed** is built to run **Qwen3.8-Flash-Next** across a wide spectrum of hardware—from single 6–12 GB consumer GPUs, Pascal/Volta datacenter cards (`Tesla P40`, `V100`), and mining cards on narrow PCIe x4/x1 risers (`CMP 170HX 8 GB`) to multi-GPU workstations and servers.

Because no single maintainer owns every GPU architecture, motherboard topology, or storage tier, community contributions for hardware tuning, kernel optimization, and platform portability are highly valued.

📖 See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a complete walkthrough of the engine pipeline and directory structure, and [docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md) for per-architecture fork packs (`VoltaXceed` / `AmpereXceed` / `BlackwellXceed`).

---

### 1. Quick Verification on Your Device

Before submitting changes—or when testing CUDAXceed on a new GPU, CPU, or OS—run the following four verification steps:

#### Step 1: Build for Your Native GPU Architecture
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build -j
```
*(On Windows 10 with VS 2022 MSVC 19.44 + Ninja, use `cmake -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON && cmake --build build-win -j`.)*

#### Step 2: Run the CTest Unit & Contract Suite
```bash
ctest --test-dir build --output-on-failure
```
All 9 core tests (`vx-close-fixture`, `vx-plan-fixture`, `vx-gold-verify-input-fixture`, `vx-loss-policy-fixture`, `vx-p1-lease-bulk-fixture`, `vx-quant-30fmt-fixture`, `vx-spec-selftest`, `vx-bench-mock`, `vx-mtp-fetch-offline`) must pass.

#### Step 3: Run the Hardware Probe & Full-System Policy Simulator
```bash
./build/vx probe
./build/vx sim
```
- `vx probe` verifies that your GPU(s), VRAM capacity, driver model (`TCC` vs. `WDDM`), NUMA nodes, CPU cores (P/E core topology and IRQ-heavy core filtering), RAM read bandwidth, and PCIe/NVLink/PLX links are detected accurately.
- `vx sim` verifies that the multi-stage split planner and non-redundant budget/policy sweeps (21 representative topologies with $\pm 30\%$ perturbation regret checks, 1,350 2/3-card DP oracle topologies, 520 `SplitPlan` stage-VRAM cells, and 10,500 ledger/APU/asymmetric cells) produce zero invariant violations.

#### Step 4: Verify GPU Kernel Bit-Accuracy & Microbenchmarks (`vx gpu-kcheck`)
If you have a GGUF model shard locally, run the GPU kernel verification harness on your device:
```bash
./build/vx gpu-kcheck <model.gguf> --device 0 --rows 64 --timing
```
- `vx gpu-kcheck` dequantizes every quantization format present in the model on your GPU, compares the output bit-for-bit against the CPU reference (`src/quant/dequant.cpp`), and checks sample GEMV rows across bucket sizes against a double-precision CPU dot product while reporting per-format kernel bandwidth.

---

### 2. How to Contribute Support or Tuning for Your GPU / Hardware

CUDAXceed never hardcodes assumptions for a single machine. Instead, hardware adaptation is centralized in four well-defined places:

#### A. Hardware Capacity & Bandwidth Thresholds (`src/plan/hw_profile.h`)
[`src/plan/hw_profile.h`](src/plan/hw_profile.h) defines the canonical VRAM tier boundaries, link predicates, and CPU-lane bandwidth estimators shared by the split/budget planner, offloader, chunked prefill, and serving layer:
- **VRAM Tiers**:
  - `kUltraLowVramBytes` (`< 7 GB`): Defaults to 1 serving slot and 4,096 context (`is_ultra_low_vram_card()`).
  - `kSmallVramBytes` (`< 13 GB` / `<= 12 GiB`): Defaults to 2 serving slots and 4,096 context (`is_small_vram_card()`), covering 8–12 GiB cards (e.g., `RTX 5050 8GB`, `CMP 170HX 8GB`, `RTX 3060 12GB`, `RTX 4070 12GB`).
  - `kTightStageVramBytes` (`<= 18 GiB`): Identifies 16 GB-class stages where workspace and dynamic slot growth margins must be compact (`is_tight_vram_stage()`).
  - `kHighVramBytes` (`>= 23 GB`): Identifies 24 GB+ cards (`P40 24GB`, `RTX 3090/4090 24GB`, `V100 32GB`, `A100 40/80GB`, `is_high_vram_card()`) that unlock wider single-GPU decode row buckets (`R = 16` at `>= 23 GB`, and `R = 32` at `>= 30 GB` for `>= 4` slots via `recommended_engine_max_rows()`); full default serving limits (`8` slots, `8,192` context) unlock at `>= kSmallVramBytes` (`>= 13 GB`).
- **Residency & Link Predicates**:
  - `kFullResidencyThreshold` (`0.98`): Disables PCIe-saving lossy levers when $\ge 98\%$ of MoE experts already reside in VRAM.
  - `is_narrow_pcie_link(link_gbs)` (`< 5.0 GB/s`): Detects narrow PCIe Gen3 x4/x1 risers or constrained chipset slots.
  - `estimate_stage_cpu_lane_gbs(...)`: Estimates per-stage host CPU worker throughput from measured multi-worker DRAM streaming bandwidth $B_{\text{cpu}}(w)$ or physical core count (`AVX2` and portable scalar are hardware-executed; x86-64 defaults to `AVX2` across both FP32 and INT8 CPU lanes, while `AVX-VNNI` / `AVX-512` via `VX_CPU_ISA=avxvnni|avx512vnni|avx512` and `ARM64 NEON` on `aarch64` are compile-only opt-in/target paths awaiting physical hardware verification).

#### B. Per-Architecture GPU Traits & Intrinsics (`src/gpu/arch_policy.cuh`)
[`src/gpu/arch_policy.cuh`](src/gpu/arch_policy.cuh) provides active SM-proportional helpers (`recommended_pull_ctas`) and L2/warp `ArchTraits` constants (`arch_traits_for(int cc_code)`) used by startup Tensor Core autotuning (`tc2_maybe_autotune`, which validates candidate outputs against `gemv2` before timing the median of 5 cold-L2 iterations with a `10%` margin), alongside inline PTX wrappers across GPU generations:
- **`sm_61` (Pascal — Tesla P40, GTX 1080 Ti; compile-verified)**: Sets `avoid_fp16_alu = true` and `has_dp4a = true` to use `__dp4a` INT8 dot-products + FP32 accumulation (and 3-limb lossless `pf_gemm_hilo` / 2-limb `pf_gemm_hi` in prefill), avoiding Pascal's 1:64 FP16 throughput penalty while respecting the 48 KB per-block shared-memory limit.
- **`sm_70` (Volta — V100 16GB/32GB; measured & quality-verified on Linux)**: Uses 96 KB shared-memory LUTs, `dp4a`, and `mma.sync.aligned.m8n8k4.f32.f16.f16.f32` (`has_hmma_884`).
- **`sm_75` (Turing — T4, RTX 2080 Ti; compile-verified)**: Compiles `mma.m16n8k8` Tensor Core decode/prefill paths and `< 44 KB` `pf_gdn_gch_compact` GDN prefill, and exposes `ArchTraits` constants (`recommended_cta_smem_bytes = 32768`, `has_imma_8816 = true`) and the `ldmatrix` PTX wrapper (`ldmatrix_m8n8_x4_b16`).
- **`sm_80` / `sm_86` / `sm_87` (Ampere — RTX 3060 `sm_86` `vx gpu-kcheck` 110/110 runtime-verified on Windows 10 across CUDA 12.9.86 / 13.5.0; A100 / CMP 170HX `sm_80` and Orin `sm_87` compile-verified)**: Runs `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` multi-row decode GEMV (`src/kern/dense_tc2_16816.cuh`, output-validated & cold-L2 autotuned over 5 trials with a `10%` margin) and exposes `cp.async.cg.shared.global` / `mma.m16n8k32` INT8 PTX wrappers.
- **`sm_89` (Ada — RTX 40-series, L40S; compile-verified)**: Compiles the `sm_80+` `mma.m16n8k16` decode GEMV and 32-format prefill Tensor Core GEMMs, plus contributor FP8 (`e4m3`) Tensor Core MMA PTX wrappers (`mma_m16n8k32_f32_e4m3`).
- **`sm_90a` / `sm_100a` / `sm_120a` / `sm_121a` (Hopper & Blackwell — RTX 5050 `sm_120a` runtime-verified on Windows 10: `vx serve` + `vx gpu-kcheck` 112/112 on CUDA 12.9.86, and `vx gpu-kcheck` 112/112 on CUDA 13.0.3 / 13.5.0; `sm_90a`/`sm_100a`/`sm_121a` compile-verified)**: Runs `mma.m16n8k16` decode GEMV (`dense_tc2_16816.cuh`), 32-format prefill Tensor Core GEMMs, and 5th-gen block-scaled FP4/MXFP4/NVFP4 Tensor Core PTX paths (`mma_m16n8k64_mxfp4_ue8m0`, `mma_m16n8k64_nvfp4_ue4m3` defined in `src/gpu/arch_policy.cuh` and dispatched in `src/kern/dense_tc2_16816.cuh` for `sm_120a`), while exposing the TMA capability flag (`has_tma_bulk = true`) for contributor expansion.

#### C. Multi-GPU Pipeline Split Planner (`src/multi/split_plan.cpp`)
[`src/multi/split_plan.cpp`](src/multi/split_plan.cpp) plans single- and multi-GPU execution (`--stages auto`):
- Separates **capacity feasibility** (dense weights + KV/GDN state + speculative tree/MTP buffers per card) from **time-optimal layer splitting** via Dynamic Programming (`plan_split()`).
- Accounts for **asymmetric cards** (different VRAM capacities, SM speeds, or HBM/GDDR6 bandwidths), **shared PLX switch upstream caps** (`upstream_group` / `upstream_cap_gbs`), **narrow PCIe x4/x1 links**, and **terminal-stage overhead** (shifting 2–3 layers off the final stage to balance LM Head + MTP Drafter work).
- You can test split planner changes without physical multi-GPU hardware using `./build/vx stage-plan <model.gguf> --what-if 16x8,32x8,16x4@1380/plx8#gddr6` and `./build/vx sim`.

#### D. VRAM-RAM Moving Market & Host/OS Adaptation (`src/offload/engine_track.cuh`)
[`src/offload/engine_track.cuh`](src/offload/engine_track.cuh) (and its modular sub-headers in `src/offload/`) adapts runtime offloading policy to the host environment:
- **PCIe Bandwidth & Hybrid Water-Filling**: Dynamically balances MoE expert misses between the host AVX2 CPU worker lane and PCIe H2D DMA/SM pulls, with optional narrow-link side-stream prefetching (`pf_slots=1` or `VX_AUTO_NARROW_PF=1` when measured PCIe bandwidth is $\le 4.0\text{ GB/s}$).
- **NUMA & Interrupt-Storm Filtering**: Binds CPU workers by default to physical P-cores on the GPU's primary local NUMA node (`s3:cross_node=0`; opt-in `s3:cross_node=1` / `VX_S3_CROSS_NUMA=1` spans sibling socket nodes), reserves host control cores (`host_pin=auto`), and filters out CPU cores experiencing PCIe AER/PME or device interrupt storms (`irq_cpus()`).
- **Windows WDDM vs. TCC Driver Model**: Detects whether a Windows GPU runs under WDDM or TCC and clamps usable VRAM with `std::min(free_vram, cap_left)` via `wddm_proc_cap_bytes()` (`src/gpu/engine.h`) to prevent OS shared-memory swapping slowdowns and multi-app VRAM contention.

---

### 3. How to Add or Optimize a CUDA Kernel

All device kernels live in [`src/kern/`](src/kern/) (with speculative tree kernels in [`src/spec/`](src/spec/) and prefill kernels in [`src/prefill/`](src/prefill/)) and are selected exclusively through the **Kernel Registry** in [`src/kern/registry.h`](src/kern/registry.h).

#### Step 1: Target-SASS First Design & Warp-Sync PTX Safety
Before writing a new kernel, calculate its hardware floor:
1. **Registers per thread $\rightarrow$ Warps per SM** (occupancy).
2. **Warp instructions per weight block** (dequantization ALU vs. MMA/DP4A throughput).
3. **Shared-memory wavefront cycles** (`LDS.128` $\ge 4$ wavefronts, `LDS.64` $\ge 2$, `LDS.32` $\ge 1$, bank conflicts).
4. **In-flight bytes per SM** (Little's Law: $\text{Bandwidth} \times \text{Latency}$).

Write portable CUDA C++ / inline PTX using `#if __CUDA_ARCH__` guards (`src/kern/kcommon.cuh`) and optional `src/gpu/arch_policy.cuh` wrappers so the kernel compiles cleanly across all target architectures. **Mandatory inline PTX rule**: Every warp-cooperative inline PTX instruction (`redux.sync`, `shfl.sync`, `vote.sync`, `bar.warp.sync`, `mma.sync`) **must** use `asm volatile(...)`—never plain `asm(...)`—so newer NVVM optimizers (e.g., CUDA 13.5+ NVVM 23) cannot sink a collective `0xffffffff` warp barrier into a single-lane conditional branch (`if (threadIdx.x == 0)`) and deadlock the warp.

#### Step 2: Register the Kernel in `src/kern/registry.h`
Every kernel entry (`vx::kern::Entry`) specifies:
- `op`, `impl`, and weight `format` (e.g., `op = "gemv"`, `impl = "dense2"`, `format = static_cast<uint32_t>(GgmlType::IQ3_S)`).
- `r_min`, `r_max`: The window row-count bucket range $R$ served by this launcher.
- `card` (`CardMatch{cc_major, cc_minor, vram_min, vram_max, min_cc, max_cc}`): Hardware compatibility class.
- `batch_invariant`: Must be `true`—a row's output in a window must never depend on other rows in the window, row order, or padding.
- `origin` (`Origin{source, where, commit, license, what}`): Full provenance if adapted from an open-source project (must be MIT/Apache-2.0 compatible and listed in `THIRD_PARTY_NOTICES.md`).

#### Step 3: Precision Grading (`Precision::Exact` vs. `Precision::Lossy`)
A kernel's precision grade is determined **by reference verification results**, never by how it was written:
- Every new kernel starts as **`Precision::Unverified`** (strictly rejected in `--mode exact` or `VX_STRICT_VERIFIED=1` unless `--verify` is passed; generic `vx gpu-kcheck`-verified compatibility fallbacks may set `kcheck_compat = true` for `--mode default` / `--mode reproducible` format coverage).
- To promote a kernel to **`Precision::Exact`**, verify it end-to-end on real GGUF weights using the built-in CPU FP32 reference engine (`vx ref`):
  1. `./build/vx gpu-kcheck <model.gguf>` (0 dequantization, KV-mode, GDN, router, or GEMV reference failures across all tested rows).
  2. Generate CPU FP32 reference logits on a representative token-ID prompt file (`p1.tok`) and compare the candidate GPU kernel against them:
     - `./build/vx ref <model.gguf> --tokens-file p1.tok --logits-out ref.bin`
     - `./build/vx run <model.gguf> --prompts p1.tok --kl-ref ref.bin --check-invariance --verify`
     - Mean teacher-forced KL divergence vs. CPU FP32 reference $\le 0.001$ across a multi-domain prompt set (e.g., $\ge 6{,}000$ positions covering prose, multilingual text, code, and structured JSON), plus matching greedy token generation (routing top-$k$ tie flips from rounding are permitted when documented).
     - Bitwise batch invariance across $R = 1, 2, 4, 8$ (and $16, 24, 32$ when applicable) with and without padding (`--check-invariance`).
- Kernels that intentionally trade numerical approximation for speed are graded **`Precision::Lossy`** (`Lossy::DefaultOn` or `Lossy::OptIn`) and gated behind `--mode default` or `--opt-in <feature>`.

---

### 4. Pull Request Checklist (Zero-Regression Policy)

Before opening a Pull Request, please ensure all items below are satisfied:

- [ ] **CTest 9/9 Pass**: `ctest --test-dir build --output-on-failure` passes with 0 failures.
- [ ] **Zero Compiler Warnings**:
  - **Linux**: **CUDA 12.9** (`12.9.86`, `GCC 13–14`, `Clang 17–19`; verified end-to-end on `sm_70`), **CUDA 13.0–13.1** (`GCC 13–15`, `Clang 17–20`), or **CUDA 13.2+** (`GCC >= 13` incl. `15+`, `Clang >= 17` incl. `20+`; Linux + CUDA 13 runtime unverified): Compiles with **0 warnings** (`-Wall -Wextra -Wno-unused-parameter` enabled by default; `-DVX_WERROR=ON` enables `-Werror`).
  - **Windows 10**: **CUDA 12.9** (`12.9.86`, `MSVC 19.30–19.44`, verified on `MSVC 19.44` for `vx serve` + `gpu-kcheck`) or **CUDA 13.0 / 13.5** (`13.0.3` on `MSVC 19.30–19.44`, `13.5.0` on `MSVC >= 19.30`, verified on `MSVC 19.44` for `sm_75+` build + `gpu-kcheck`; serving on CUDA 13 unverified): Compiles with **0 warnings** (`/W4` enabled by default; `-DVX_WERROR=ON` enables `/WX`).
- [ ] **Simulator & Kernel Check**:
  - `./build/vx sim` reports `0 failures` and `0 violations`.
  - `./build/vx gpu-kcheck <model.gguf>` passes with `0 failures` on your GPU.
- [ ] **Before / After Benchmark Logs**:
  - Attach the output of `./build/vx probe` (identifying your GPU, PCIe link, CPU, and OS) alongside before/after numbers from `./build/vx gpu-kcheck --timing`, `./build/vx run --bench`, or `./build/vx bench`.
  - For performance changes, prefer interleaved A/B pairs (`ABAB...`, $\ge 3$ pairs) to separate true speedups from thermal or clock drift.
- [ ] **Clean Public Repository Hygiene**:
  - Do not commit local model weights, `.vxd` files, build directories, or private machine paths/hostnames.
  - Update `THIRD_PARTY_NOTICES.md` and `vx::kern::Origin` if borrowing any third-party code or algorithm.

---
---

<a id="한국어"></a>

## 한국어

환영합니다! **CUDAXceed**는 6~12 GB 소비자용 단일 GPU, 데이터센터 카드(`Tesla P40`, `V100`), PCIe x4/x1 라이저에 장착된 채굴용 카드(`CMP 170HX 8 GB`)부터 다중 GPU 워크스테이션 및 서버까지 다양한 하드웨어에서 **Qwen3.8-Flash-Next**를 구동하도록 설계되었습니다.

단일 개발 환경만으로는 세상의 모든 GPU 아키텍처, 메인보드 PCIe/NUMA 토폴로지, 스토리지 조합을 전부 시험할 수 없으므로, 다양한 하드웨어 환경에서의 튜닝·커널 최적화·이식성 기여를 언제나 환영합니다.

📖 엔진의 전체 실행 파이프라인과 소스 코드 지도는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)에서, 아키텍처별 포크(`VoltaXceed` / `AmpereXceed` / `BlackwellXceed`) 구조는 [docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)에서 확인하실 수 있습니다.

---

### 1. 내 장비에서 빠르게 검증하기 (Quick Verification)

코드를 수정했거나 새로운 GPU·CPU·OS 환경에서 CUDAXceed를 시험할 때는 다음 4단계를 순서대로 실행합니다:

#### 1단계: 현재 장착된 GPU 아키텍처로 빠르게 빌드
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build -j
```
*(Windows 10 VS 2022 MSVC 19.44 + Ninja 환경에서는 `cmake -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON && cmake --build build-win -j`를 실행합니다.)*

#### 2단계: CTest 단위 및 계약(Contract) 테스트 실행
```bash
ctest --test-dir build --output-on-failure
```
9개의 핵심 테스트(`vx-close-fixture`, `vx-plan-fixture`, `vx-gold-verify-input-fixture`, `vx-loss-policy-fixture`, `vx-p1-lease-bulk-fixture`, `vx-quant-30fmt-fixture`, `vx-spec-selftest`, `vx-bench-mock`, `vx-mtp-fetch-offline`)가 모두 통과(9/9 Pass)해야 합니다.

#### 3단계: 하드웨어 프로브 및 전체 시스템 정책 시뮬레이터 실행
```bash
./build/vx probe
./build/vx sim
```
- `vx probe`: 장착된 GPU, VRAM 용량, 드라이버 모델(`TCC` 대 `WDDM`), NUMA 노드, CPU 코어(P/E 코어 분류 및 인터럽트 폭주 코어 제외), 호스트 RAM 읽기 대역폭, PCIe/NVLink/PLX 링크가 정확히 계측되는지 확인합니다.
- `vx sim`: 21가지 대표 단일/다중 GPU 토폴로지($\pm 30\%$ 섭동 후회율 검증 포함), 1,350개 2/3카드 전수 조사 DP 오라클 토폴로지, 520개 `SplitPlan` 스테이지 VRAM 셀, 10,500개 비중복 장부/APU/비대칭 예산 스위프에서 위반(violation)이 0건인지 확인합니다.

#### 4단계: GPU 커널 비트 정확도 및 마이크로벤치마크 검증 (`vx gpu-kcheck`)
로컬에 GGUF 모델 파일이 있다면 현재 GPU에서 커널 검증 하니스를 실행합니다:
```bash
./build/vx gpu-kcheck <model.gguf> --device 0 --rows 64 --timing
```
- 모델 내 모든 양자화 형식의 텐서를 GPU에서 역양자화하여 CPU 참조 구현(`src/quant/dequant.cpp`)과 비트 단위로 대조하고, 행 버킷별 GEMV 결과를 CPU 배정밀도(FP64) 내적과 비교하며 커널 대역폭을 출력합니다.

---

### 2. 내 GPU 및 하드웨어 지원·튜닝 기여하기

CUDAXceed는 특정 기계를 위한 상수를 하드코딩하지 않으며, 하드웨어 적응 로직을 다음 네 곳에 명확히 분리해 두었습니다:

#### A. 하드웨어 용량 및 대역폭 분류 상수 (`src/plan/hw_profile.h`)
[`src/plan/hw_profile.h`](src/plan/hw_profile.h)는 분할/예산 계획기, 오프로더, 청크 프리필, 서빙 계층이 공통으로 참조하는 VRAM 등급 경계와 링크/CPU 차선 판정 함수를 정의합니다:
- **VRAM 용량 등급**:
  - `kUltraLowVramBytes` (`< 7 GB`): 상태 풀 고갈을 막기 위해 기본 서빙 슬롯 1개, 문맥 4,096으로 설정합니다(`is_ultra_low_vram_card()`).
  - `kSmallVramBytes` (`< 13 GB` / `<= 12 GiB`): 8~12 GiB 카드(`RTX 5050 8GB`, `CMP 170HX 8GB`, `RTX 3060 12GB`, `RTX 4070 12GB` 등)에서 기본 서빙 슬롯 2개, 문맥 4,096으로 설정합니다(`is_small_vram_card()`).
  - `kTightStageVramBytes` (`<= 18 GiB`): 16 GB급 스테이지에서 작업 공간과 동적 슬롯 확장 마진을 정밀하게 관리합니다(`is_tight_vram_stage()`).
  - `kHighVramBytes` (`>= 23 GB`): 24 GB 이상 카드(`P40 24GB`, `RTX 3090/4090 24GB`, `V100 32GB`, `A100 40/80GB`, `is_high_vram_card()`)에서 단일 GPU 넓은 디코드 행 버킷(`recommended_engine_max_rows()` 기준 `>= 23 GB`에서 `R = 16`, `>= 30 GB`·슬롯 `>= 4`에서 `R = 32`)을 활성화합니다. 최대 기본 서빙 한도(슬롯 `8`개, 문맥 `8,192`)는 `>= kSmallVramBytes` (`>= 13 GB`)에서 활성화됩니다.
- **상주율 및 링크 판정 함수**:
  - `kFullResidencyThreshold` (`0.98`): 전문가의 98% 이상이 VRAM에 상주할 때 불필요한 손실형 오프로딩 레버를 자동으로 끕니다.
  - `is_narrow_pcie_link(link_gbs)` (`< 5.0 GB/s`): PCIe Gen3 x4/x1 마이닝 라이저나 대역폭이 좁은 슬롯을 판별합니다.
  - `estimate_stage_cpu_lane_gbs(...)`: 실측된 다중 워커 호스트 DRAM 대역폭 곡선 $B_{\text{cpu}}(w)$ 또는 물리 코어 수로부터 스테이지당 호스트 CPU 차선의 유효 처리 대역폭(GB/s)을 추정합니다(`AVX2`·스칼라는 실기 실행 검증 완료이며 x86-64에서는 FP32·INT8 CPU 차선 모두 기본값이 `AVX2`이고, `AVX-VNNI` / `AVX-512`(`VX_CPU_ISA=avxvnni|avx512vnni|avx512` 옵트인) 및 `aarch64`의 `ARM64 NEON`은 실기 검증 전 컴파일 전용 경로입니다).

#### B. GPU 아키텍처별 특성 및 PTX 래퍼 (`src/gpu/arch_policy.cuh`)
[`src/gpu/arch_policy.cuh`](src/gpu/arch_policy.cuh)는 활성 SM 비례 헬퍼(`recommended_pull_ctas`) 및 기동 텐서 코어 오토튜닝(`tc2_maybe_autotune`: `gemv2` 기준 출력 검증 후 콜드-L2 5회 중앙값 `10%` 마진 채택)에 연결된 `ArchTraits`(`arch_traits_for(int cc_code)`)와 함께 세대별 PTX 명령어 래퍼를 제공합니다:
- **`sm_61` (Pascal — Tesla P40, GTX 1080 Ti; 컴파일 검증)**: `avoid_fp16_alu = true`, `has_dp4a = true`를 통해 1:64 FP16 병목을 우회하는 `__dp4a` INT8 내적 + FP32 누적(및 프리필 3-limb 무손실 `pf_gemm_hilo` / 2-limb `pf_gemm_hi`) 경로를 사용하며 블록당 48 KB 공유 메모리 한도를 지킵니다.
- **`sm_70` (Volta — V100 16GB/32GB; Linux 실측 및 품질 관문 검증 완료)**: 96 KB 공유 메모리 LUT, `dp4a`, `mma.sync.aligned.m8n8k4.f32.f16.f16.f32`(`has_hmma_884`)를 활용합니다.
- **`sm_75` (Turing — T4, RTX 2080 Ti; 컴파일 검증)**: `mma.m16n8k8` 디코드/프리필 텐서 코어 경로 및 `< 44 KB` `pf_gdn_gch_compact` GDN 프리필을 컴파일하며, `ArchTraits` 상수(`recommended_cta_smem_bytes = 32768`, `has_imma_8816 = true`)와 `ldmatrix` PTX 래퍼(`ldmatrix_m8n8_x4_b16`)를 제공합니다.
- **`sm_80` / `sm_86` / `sm_87` (Ampere — Windows 10에서 RTX 3060 `sm_86` `vx gpu-kcheck` 110/110 실기 구동 검증[CUDA 12.9.86 / 13.5.0]; A100·CMP 170HX `sm_80` 및 Orin `sm_87` 컴파일 검증)**: `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` 다중 행 디코드 GEMV(`src/kern/dense_tc2_16816.cuh`, 출력 대조 후 콜드-L2 5회 중앙값 `10%` 마진 자동 튜닝) 및 `cp.async.cg.shared.global` / `mma.m16n8k32` INT8 PTX 래퍼를 포함합니다.
- **`sm_89` (Ada — RTX 40 시리즈, L40S; 컴파일 검증)**: `sm_80+` `mma.m16n8k16` 디코드 GEMV 및 32형식 프리필 텐서 코어 GEMM, 그리고 기여자 확장용 FP8(`e4m3`) 텐서 코어 MMA PTX 래퍼(`mma_m16n8k32_f32_e4m3`)를 컴파일합니다.
- **`sm_90a` / `sm_100a` / `sm_120a` / `sm_121a` (Hopper & Blackwell — Windows 10 RTX 5050 `sm_120a` 실기 구동 검증[CUDA 12.9.86 `vx serve` + `vx gpu-kcheck` 112/112, CUDA 13.0.3 / 13.5.0 `vx gpu-kcheck` 112/112]; `sm_90a`/`sm_100a`/`sm_121a` 컴파일 검증)**: `mma.m16n8k16` 디코드 GEMV(`dense_tc2_16816.cuh`), 32형식 프리필 텐서 코어 GEMM, `sm_120a`의 5세대 블록 스케일 FP4/MXFP4/NVFP4 텐서 코어 PTX 경로(`src/gpu/arch_policy.cuh`에 정의되고 `src/kern/dense_tc2_16816.cuh`에서 디스패치되는 `mma_m16n8k64_mxfp4_ue8m0`, `mma_m16n8k64_nvfp4_ue4m3`)를 실행하며, 기여자 확장용 TMA 지원 플래그(`has_tma_bulk = true`)를 제공합니다.

#### C. 다중 GPU 파이프라인 분할 계획기 (`src/multi/split_plan.cpp`)
[`src/multi/split_plan.cpp`](src/multi/split_plan.cpp)는 단일 및 다중 GPU 파이프라인(`--stages auto`)의 카드 선택과 층 분할을 담당합니다:
- 각 카드의 **용량 적합성**(밀집 가중치 + KV/GDN 상태 + 투기적 트리/MTP 버퍼)과 **토큰당 예상 디코드 시간을 최소화하는 동적 계획법(DP) 층 분할**(`plan_split()`)을 분리하여 계산합니다.
- **비대칭 카드 조합**(서로 다른 VRAM 크기, 연산 속도, HBM/GDDR6 대역폭), **공유 PLX 스위치 상류 대역폭 한도**(`upstream_group` / `upstream_cap_gbs`), **PCIe x4/x1 좁은 링크**, **마지막 스테이지의 고정 부하**(LM Head + MTP 드래프터 부하 균형을 위해 마지막 스테이지에서 2~3개 층을 앞 스테이지로 이동)를 모두 반영합니다.
- 실제 다중 카드가 없어도 `./build/vx stage-plan <model.gguf> --what-if 16x8,32x8,16x4@1380/plx8#gddr6` 및 `./build/vx sim`으로 분할 로직을 검증할 수 있습니다.

#### D. VRAM-RAM 이동 시장 및 호스트/OS 적응 (`src/offload/engine_track.cuh`)
[`src/offload/engine_track.cuh`](src/offload/engine_track.cuh)(및 `src/offload/` 하위 모듈 헤더)는 런타임 오프로딩 정책을 시스템 환경에 맞게 조정합니다:
- **PCIe 대역폭 및 하이브리드 물 채우기(Water-Filling)**: VRAM 미스 전문가를 호스트 AVX2 CPU 차선과 PCIe H2D DMA/SM pull 차선에 실시간 분배하며, 좁은 PCIe 링크($\le 4.0\text{ GB/s}$)에서는 사이드 스트림 선반입(`pf_slots=1` 또는 `VX_AUTO_NARROW_PF=1`)을 사용할 수 있습니다.
- **NUMA 토폴로지 및 인터럽트 폭주 코어 회피**: 기본적으로 카드가 속한 주 NUMA 노드의 물리 P-코어에 작업자 스레드를 고정하며(`s3:cross_node=0`; `s3:cross_node=1` / `VX_S3_CROSS_NUMA=1` 옵트인 시 동일 소켓 타 노드 확장), 제어 스레드 코어를 분리(`host_pin=auto`)하고, `/proc/interrupts`를 분석해 PCIe AER/PME 등 인터럽트가 집중되는 코어(`irq_cpus()`)를 작업자 차선에서 자동 제외합니다.
- **Windows WDDM 대 TCC 드라이버 적응**: Windows GPU가 WDDM인지 TCC인지 감지하고 `wddm_proc_cap_bytes()`(`src/gpu/engine.h`)와 `std::min(free_vram, cap_left)`로 안전한 가용 VRAM 한도를 산정하여 OS 공유 메모리 스와핑으로 인한 속도 저하와 다중 앱 간 VRAM 경합을 방지합니다.

---

### 3. CUDA 커널 추가 및 최적화 가이드

모든 디바이스 커널은 [`src/kern/`](src/kern/)(투기적 트리 커널은 [`src/spec/`](src/spec/), 프리필 커널은 [`src/prefill/`](src/prefill/))에 위치하며, 오직 [`src/kern/registry.h`](src/kern/registry.h)의 **커널 등록부(Registry)**를 통해서만 선택됩니다.

#### 1단계: 목표 SASS 우선 설계 및 워프 동기 PTX 안전 규칙
새 커널을 작성하기 전에 하드웨어 이론 하한(바닥)을 먼저 계산합니다:
1. **스레드당 레지스터 수 $\rightarrow$ SM당 활성 워프 수** (점유율).
2. **가중치 블록당 워프 명령어 수** (역양자화 ALU 명령 대 MMA/DP4A 처리량).
3. **공유 메모리 웨이브프론트 사이클** (`LDS.128` $\ge 4$, `LDS.64` $\ge 2$, `LDS.32` $\ge 1$, 뱅크 충돌 여부).
4. **SM당 비행 중(in-flight) 바이트 수** (리틀의 법칙: $\text{대역폭} \times \text{지연 시간}$).

모든 타겟 아키텍처에서 경고 없이 컴파일되도록 `#if __CUDA_ARCH__` 가드(`src/kern/kcommon.cuh`) 및 선택적 `src/gpu/arch_policy.cuh` 래퍼를 사용해 C++20 / 인라인 PTX로 작성합니다. **인라인 PTX 필수 규칙**: 모든 워프 협력 인라인 PTX 명령(`redux.sync`, `shfl.sync`, `vote.sync`, `bar.warp.sync`, `mma.sync`)은 반드시 `asm(...)`가 아닌 **`asm volatile(...)`**로 작성해야 합니다. 그렇지 않으면 최신 NVVM 최적화기(CUDA 13.5+ NVVM 23 등)가 `0xffffffff` 워프 동기 명령을 단일 레인 조건문(`if (threadIdx.x == 0)`) 안으로 끌어내려 영구 데드락을 유발할 수 있습니다.

#### 2단계: `src/kern/registry.h`에 커널 등록
모든 커널 항목(`vx::kern::Entry`)은 다음 메타데이터를 갖습니다:
- `op`, `impl`, `format`: 연산 이름(예: `"gemv"`, `"expert_gate_up"`), 구현 계열, 가중치 양자화 형식.
- `r_min`, `r_max`: 해당 커널이 처리하는 창(window) 행 수 $R$ 범위.
- `card` (`CardMatch{cc_major, cc_minor, vram_min, vram_max, min_cc, max_cc}`): 호환되는 GPU 아키텍처 및 VRAM 등급.
- `batch_invariant`: 반드시 `true`여야 합니다(창 내 한 행의 연산 결과가 함께 실행되는 다른 행, 행 순서, 패딩 여부에 영향을 받지 않아야 함).
- `origin` (`Origin{source, where, commit, license, what}`): 외부 오픈소스에서 차용·수정한 경우 정확한 출처와 라이선스(MIT/Apache-2.0 호환 필수, `THIRD_PARTY_NOTICES.md`에 병기).

#### 3단계: 정밀도 등급 판정 (`Precision::Exact` 대 `Precision::Lossy`)
커널의 정밀도 등급은 작성 방식(FP32/FP16/INT8 활성값 여부)이 아니라 **참조 대조 검증 결과**로만 부여합니다:
- 새로 추가된 커널은 처음에 **`Precision::Unverified`** 상태이며 `--mode exact`(또는 `VX_STRICT_VERIFIED=1`)에서는 `--verify` 없이 선택되지 않습니다(단, `vx gpu-kcheck` 검증을 통과한 호환 폴백 커널은 `kcheck_compat = true`로 등록해 `--mode default`/`reproducible`에서 미측정 양자화 형식의 구동을 지원합니다).
- **`Precision::Exact`** 등급을 부여하려면 실제 GGUF 가중치와 내장 CPU FP32 참조 엔진(`vx ref`)으로 종단간 검증을 통과해야 합니다:
  1. `./build/vx gpu-kcheck <model.gguf>`에서 역양자화·KV 모드·GDN·라우터·GEMV 참조 대조 실패 0건 통과.
  2. 대표 토큰 ID 프롬프트 파일(`p1.tok`)에서 CPU FP32 참조 로짓을 생성한 뒤 후보 GPU 커널과 대조:
     - `./build/vx ref <model.gguf> --tokens-file p1.tok --logits-out ref.bin`
     - `./build/vx run <model.gguf> --prompts p1.tok --kl-ref ref.bin --check-invariance --verify`
     - 다영역 프롬프트 세트(산문·다국어·코드·구조화 JSON 등 $\ge 6{,}000$ 위치 권장)에서 CPU FP32 참조 대비 평균 교사 강제(TF) KL 발산 $\le 0.001$ 및 greedy 생성 토큰 일치(반올림 수준 차이로 인한 라우팅 top-$k$ 경계 동점 뒤집힘은 사유 기록 시 허용).
     - $R = 1, 2, 4, 8$(및 해당 시 $16, 24, 32$) 버킷과 패딩 조합 전체에서 비트 단위 배치 불변성(`--check-invariance`) 통과.
- 속도를 위해 수치 근사를 도입한 커널은 **`Precision::Lossy`**(`Lossy::DefaultOn` 또는 `Lossy::OptIn`)로 분류하며 `--mode default` 또는 `--opt-in <feature>`에서만 활성화됩니다.

---

### 4. Pull Request 체크리스트 (무회귀 원칙)

Pull Request를 열기 전에 아래 항목을 모두 확인해 주세요:

- [ ] **CTest 9/9 통과**: `ctest --test-dir build --output-on-failure` 실행 시 모든 테스트가 통과해야 합니다.
- [ ] **컴파일러 경고 0건 (Zero Warnings)**:
  - **Linux**: **CUDA 12.9** (`12.9.86`, `GCC 13–14`, `Clang 17–19`; `sm_70` 종단간 실측 검증), **CUDA 13.0–13.1** (`GCC 13–15`, `Clang 17–20`), 또는 **CUDA 13.2+** (`GCC >= 13` [`15+` 포함], `Clang >= 17` [`20+` 포함]; Linux + CUDA 13 실기 구동 미검증): 경고 0건으로 컴파일(`-Wall -Wextra -Wno-unused-parameter` 기본 활성; `-DVX_WERROR=ON` 지정 시 `-Werror` 활성).
  - **Windows 10**: **CUDA 12.9** (`12.9.86`, `MSVC 19.30–19.44`, `MSVC 19.44`에서 `vx serve` + `gpu-kcheck` 종단간 검증) 또는 **CUDA 13.0 / 13.5** (`13.0.3`은 `MSVC 19.30–19.44`, `13.5.0`은 `MSVC >= 19.30`; `MSVC 19.44`에서 `sm_75+` 빌드 및 `gpu-kcheck` 검증, CUDA 13 서빙은 미검증): 경고 0건으로 컴파일(`/W4` 기본 활성; `-DVX_WERROR=ON` 지정 시 `/WX` 활성).
- [ ] **시뮬레이터 및 커널 하니스 통과**:
  - `./build/vx sim` 실행 시 `failures: 0`, `violations: 0` 확인.
  - `./build/vx gpu-kcheck <model.gguf>` 실행 시 본인 GPU에서 실패 0건 확인.
- [ ] **변경 전/후 벤치마크 로그 첨부**:
  - `./build/vx probe` 출력(GPU 모델, PCIe 링크, CPU, OS 정보)과 함께 `./build/vx gpu-kcheck --timing`, `./build/vx run --bench`, 또는 `./build/vx bench`의 변경 전/후 측정값을 첨부해 주세요.
  - 속도 최적화 PR의 경우 클럭·온도 드리프트를 배제하기 위해 교차 반복 측정(`ABAB...`, 3쌍 이상)을 권장합니다.
- [ ] **공개 저장소 보안 및 라이선스 준수**:
  - 로컬 모델 가중치, `.vxd` 파일, 빌드 폴더, 개인 서버 호스트네임이나 내부 경로가 포함되지 않았는지 확인합니다.
  - 외부 코드나 수식을 차용한 경우 `vx::kern::Origin`과 `THIRD_PARTY_NOTICES.md`에 출처와 라이선스를 명시합니다.
