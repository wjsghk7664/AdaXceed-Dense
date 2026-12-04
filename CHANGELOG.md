# Changelog

All notable changes to **CUDAXceed** (portable CUDA upstream base) and its architecture forks (starting with **VoltaXceed** for NVIDIA Volta `sm_70`) are documented in this file.

---

## [Unreleased]

### Experimental: Native DMTP (`T1`-Conditioned Parallel Continuation) Drafter Support
- **Native DMTP Checkpoint Auto-Detection & Fused `M=1` Q8 Conditioner (`src/spec/dflash2_engine.cuh`)**:
  - Auto-resolves `model.safetensors`, `model-00001-of-00001.safetensors`, or direct `.safetensors` paths and auto-detects `mtp_prefix_conditioner.linear_fc.weight` (`norm1`, `norm2`, `linear_fc`).
  - Added single-pass fused `M=1` Q8 GEMV + residual kernel (`d2_q8_gemv_add_kernel<4>`, `0` SMEM, `0` split-K, in-place residual add into slot 1) with clean FP16 fallback, plus CUDA-Graph `M = B - 2` (`T2..T7`) continuation drafting (`run_draft_block_dmtp_staged`).
- **Async P2P / Worker-0 Pipelining, `T1` Confidence Gate & Discrete Bucket-Aware Cutoff (`src/spec/dflash2_bridge.h`, `src/spec/dflash2_stub.cpp`, `src/spec/dflash2_cuda.cu`, `src/spec/spec_step_runtime.cuh`)**:
  - Stages Native MTP pass-0 post-norm `mixed` hidden state asynchronously via GPU-to-GPU `cudaMemcpyPeerAsync` (with automatic pinned host fallback, `VX_DMTP_P2P`) and overlaps DMTP draft execution on `Worker 0` (`kick_dmtp_async`, `VX_DMTP_EARLY_KICK`) with `ple_ahead_new`, `TreeBuilder`, and suffix matching.
  - Added `T1` confidence gate (`VX_DMTP_MIN_T1_P=0.55` / `VX_DMTP_MIN_T1_P_RELAX=0.40`) so low-confidence prose windows fall back to fast sequential Native MTP passes, discrete CUDA-Graph bucket-aware cutoff (`R ∈ {2, 4, 8, 16}`, `VX_DMTP_BUCKET_COST=1`), full-block option (`VX_DMTP_FULL=1`), and fixed `cap_dmtp` so `VX_PROSE_CAP3=1` does not truncate single-pass DMTP budgets.
- **Long-Context `max_context` Propagation Fix & Multi-Slot GPU-Batched DMTP (`N = 1..8`) (`src/spec/dflash2_{bridge.h,stub.cpp,engine.cuh,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`)**:
  - Fixed a pre-existing pipeline initialization bug where `dflash2_init_session(mf)` ran before `MultiEngine` attached `E`, silently clamping `max_ctx = 4096` and disabling DFlash2/DMTP for `pos >= 4096`; now propagates `cfg.max_context` directly (`max_ctx_hint`).
  - Added multi-slot GPU-batched DMTP (`kv_slots <= 8`, per-slot KV cache pool with automatic free-VRAM budget guard, batched T1 conditioner, block-isolated GDCC, L2-friendly batched sliding-window GQA, single-pass `N × (B-2)` 64K Q8 LM-head, parallel `N`-CTA CandidateSelector, and amortized shared-window cutoff) while preserving the `N == 1` slot-0 CUDA-Graph fast path 100% untouched. Verified bit-exact lossless `fnv1a` parity across `N = 4` concurrent requests (`256/256` tokens).
- **Phase 1C–3 DMTP Serving Optimization, S4 Tensor-Core 5-Layer Tap Prefill & Contiguity Hardening (`src/spec/dflash2_{bridge.h,stub.cpp,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`, `src/prefill/pf_engine.cuh`, `src/cli/vx_main.cpp`, `src/serve/cli.cpp`, `scripts/cx_verify.sh`)**:
  - **S4 Tensor-Core Prefill 5-Layer Tap Capture (`VX_DFLASH2_S4_PREFILL=1`)**: Captures `L5/15/25/35/45` HC-mean taps directly inside S4 chunked prefill (`d2_pf_tap` + `pf_tpep_allgather_hyper`), cutting `12K` TTFT `4.46×` (`26.25 s → 5.89 s` on 4× V100) with verified `S1 == S2` `0 mismatches` across odd prompt lengths (`257`, `513`, `2,051`, `4,099` tokens).
  - **Zero-Overhead Auto-Fallback at High Concurrency (`VX_DMTP_BATCH_MIN_CAP=4`) & `MTPHID1` Capture (`VX_DFLASH2_DUMP_MTP_HID=1`)**: Automatically bypasses D2H/ingest with zero overhead (`dmtp_multi_bypass`) during `N >= 4` / low-cap Native MTP fallback (`N=4` `498.37 tok/s`, `N=8` `551.89 tok/s` on 4× V100).
  - **Serving Contiguity & Edge-Case Hardening**: Added `dflash2::invalidate_req()` and per-slot KV contiguity tracking (`slot_kv_valid`/`slot_kv_end`) across `load_slot_local()`, `restore_prefix_checkpoint()`, `prefill_hch()`, `step_certain()`, and `N >= 2` single-slot bypass; preserved multi-slot DMTP slot 0 in `worker0` across `N=2 → N=1` transitions; separated non-chain single-request disarm from `multi_bypass`; added `vx --version`/`-V` aliases and portable `cpu_pause()`. Verified `vx bench --mode reproducible --check-invariance --cancel-after 8 --turns 2` (`0 mismatch(es)`) and ASan+UBSan (`9/9 CTest`).
  - *Experimental status*: activated automatically only when `VX_DFLASH2_MODEL` points to a DMTP checkpoint; standard Native MTP and `4+1` DFlash2 paths are completely unchanged.

### 한국어 요약 (`Unreleased` — 실험 기능 및 서빙 하드닝)
- **DMTP (`T1` 조건부 병렬 드래프터) 최적화(Phase 1C–3), S4 텐서 코어 5-레이어 탭 프리필 및 서빙 연속성 하드닝**:
  - `VX_DFLASH2_MODEL`에 DMTP 체크포인트(`mtp_prefix_conditioner.*`) 지정 시 자동 활성화되며 기존 Native MTP 및 DFlash2 경로에는 영향이 없음.
  - `M=1` 전용 퓨즈드 Q8 GEMV+Residual 커널, Pass 0 `mixed` 비동기 P2P/고정 메모리 스테이징 + `Worker 0` 조기 발사(`kick_dmtp_async`), `T1` 신뢰도 게이트(`VX_DMTP_MIN_T1_P`), 이산 버킷(`R=2/4/8/16`) 컷오프(`VX_DMTP_BUCKET_COST`), 장기 컨텍스트 `max_ctx` 전파 수정 및 멀티슬롯 배치 DMTP(`N=1..8`) 구현.
  - S4 텐서 코어 프리필 5-레이어 탭 추출(`VX_DFLASH2_S4_PREFILL=1`, `12K` TTFT `4.46×` 단축, 홀수 길이 `257/513/2,051/4,099` `0 mismatches`), `N >= 4` 무오버헤드 자동 폴백(`VX_DMTP_BATCH_MIN_CAP=4` + `dmtp_multi_bypass`), `dflash2::invalidate_req()` 기반 Radix/스냅샷 복원·`N=2→N=1` 전환 KV 연속성 보호(`--mode reproducible --check-invariance` `0 mismatch(es)`, ASan+UBSan `9/9 CTest`) 반영.

---

## [0.1.6] - 2026-12-01

### Generalized Hybrid / Multi-Group `StageGroup` S4 Prefill, `TP+EP`/`Hybrid` Radix Prefix Cache, Multi-Island NVLink Planner & `1.5–16 bpw` Kernel Backport
- **Generalized Hybrid / Multi-Group `StageGroup` Tensor Core S4 Chunked Prefill (`src/prefill/pf_engine.cuh`, `src/prefill/engine_track.cuh`, `src/spec/prefill_bridge.h`, `src/spec/spec_step_runtime.cuh`, `src/multi/multi_engine.{h,cpp}`, `src/multi/split_plan.cpp`)**:
  - Enabled full Tensor Core S4 chunked prefill across arbitrary ordered `StageGroup` chains (`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`) via `run_hch_prefill_hybrid()` and multi-rank `PfPipe::Stage` (`in_done_ranks` / `in_rec_ranks`, `pp_rank`, `pp_is_sender`, `balanced_passes`).
  - Uses double-buffered NUMA-local pinned host staging (`pipe.host_link = true`, zero cross-group P2P DMA, strict `AMD-Vi`/`VT-d` IOMMU safe) for inter-group 1-to-W broadcast while preserving per-group NVLink P2P or Host-L3 `PfTpEp` AllReduce (`MultiEngine::group_tp_ep_host_link()`), synchronized terminal multi-rank `VX_S4_MTP_BATCH`, and non-terminal `TP+EP` head/workspace guards.
  - Preserves **zero deferred S4 reservation** (`prefill_workspace_bytes = 0`, `ws_lend` disabled at load) on Hybrid prefix `PP` stages and `TP+EP` ranks so **100% decode expert VRAM residency (`0` misses)** stays intact, lazily sizing S4 workspaces within live free VRAM with automatic `PfWorkspaceOom` fallback down to `chunk = 128`.
- **Copy-on-Write Radix Prefix Cache & Multi-Rank Snapshots on `TP+EP` and `Hybrid` (`src/serve/gpu_backend.cpp`, `src/spec/spec_step_runtime.cuh`)**:
  - Unlocked CoW Paged KV + Radix Prefix Cache + GDN/MTP prefix checkpoints (`info_.radix_cache` & `info_.snapshots`) across both pure `TP+EP` and `Hybrid` modes (`paged_ckpt_ok = se_->paged_kv_enabled()`).
  - Fixed `restore_prefix_checkpoint()` to restore `n_mtp` & `pend` across all `m_tp_active` terminal `TP+EP` ranks (with explicit `cudaStreamSynchronize(stg->E->st)` after `install_request_kv_pages`), and fixed `slot_regions()` / `mtp_regions()` to index `d_pend` by `pend_stride()` instead of `Rm + 1` for safe multi-slot serving when `pend_cap > Rm + 1`.
- **Multi-Island NVLink + Mixed-PCIe Topology Planner, Multi-Group `TP+EP` Chaining & NVLink-Aware DP Replicas (`src/probe/probe_cuda.cu`, `src/multi/`, `src/spec/`, `src/serve/`)**:
  - Queries per-GPU active NVLink remote PCI bus IDs via runtime `nvmlDeviceGetNvLinkRemotePciInfo_v2` (with legacy fallback) and evaluates `PairTopo::NvLink` after `measure_p2p_pair_bandwidth()` (with corrected `4.0 * bytes` bidirectional byte accounting), requiring direct NVLink remote-PCI match or sustained NVLink P2P bandwidth (`>= 40 GB/s` bi-dir or `>= 28 GB/s` uni-dir) so disjoint NVLink islands are never misclassified across PCIe.
  - Generalized `ParallelMode::Hybrid` to arbitrary ordered `StageGroup` sequences (`PP` size `1` and `TP+EP` size `W ∈ {2, 4, 8}` in any order) with dedicated per-group `TpLaunchPool`s, non-terminal `TP+EP` `s7` forward handoff, group-level L1 wavefront (`VX_L1_PW`) overlap, explicit `--parallel hybrid --split CUTS@G0+G1+...` CLI syntax (e.g., `--split 24@4+4`, `--split 27@2+2`, `--split 10,29@1+2+2`), exact CPU-side `PlanIn::spec_measure_tp_fn` S2 sizing (`PASS 33.7`), and `K = 8` dense TP sharding parity (`hc_count = 4`).
  - Extracts maximal NVLink cliques (`find_nvlink_islands`) over the full GPU pool before subset truncation, evaluates Single-Clique `TP+EP`, Multi-Island `Dual TP+EP`, Clique-Aware `Hybrid`, `PP + Dual TP+EP`, and `PP` under calibrated headroom (`0 / 60` suboptimal full-VRAM `PP` fallbacks across 60 simulated topologies), and preserves NVLink islands intact under `--replicas N` via `group_dp_replicas_by_topology()`.
- **Full Precision-Spectrum (`1.5–16 bpw`) Host AVX2 & Dense GPU Kernels + Multi-Stage Offload Margin (`src/offload/`, `src/kern/dense_expert.cuh`)**:
  - Replaced scalar `quant::dequant_row` fallback in `gu_rows_t` with bit-exact inline AVX2 decoders `dec_q4k`, `dec_q5k`, and `dec_q6k` (`0.000e+00` max abs; EPYC single-core speedups `7.46×` / `5.48×` / `11.96×`).
  - Added `DN4<T_BF16>` and `DN4<T_F16>` (`GB=256, AL=4, NC=17`, `44.16 KB` SMEM `< 48 KB`) to v4 `expert_down4_kernel`.
  - Raised post-capture multi-stage `s3:grow` VRAM reserve from `96 / 32 MB` to `192 / 128 MB`, preventing `check_link()` `probe_alloc` OOM failures on tight high-bit multi-GPU offload pipelines.
- **Verification (`tests/plan_fixture.cpp` `PASS 33.1–33.8`)**:
  - Host-only (`-DVX_CUDA=OFF -DVX_WERROR=ON`) and CUDA (`-DVX_WERROR=ON`) builds pass with `0` warnings, `CTest 9/9 PASS`, and `vx sim` (`21/21` rigs, `0` violations).
  - Live `6× Tesla V100` (`sm_70`, `2 PIX x8 + 4 NV2`, `1,053 MHz`) validation via **VoltaXceed v0.1.6**: `Dual TP-2 -> TP-2` (`NL3-CNY256`) 4K Hybrid S4 prefill **`2,516.4 tok/s`** (`0` misses, **`25.4×`** vs S1) + decode **`231.85 tok/s`** (`0 mismatches`); `vx serve` `N=4` SSE + Radix Prefix Cache + mid-stream abort recovery verified on `TP+EP-4` (`7.059 s -> 1.430 s`, **`4.94×`**, `errors: 0`) and `Hybrid 1PP+TP-4` (`9.919 s -> 1.656 s`, **`5.99×`**, `errors: 0`).

### 한국어 요약 (`v0.1.6`)
- **일반화 `Hybrid` / 멀티-그룹 `StageGroup` 텐서 코어 S4 청크드 프리필**: `1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP` 등 임의 순서 `StageGroup` 체인에서 풀 S4 프리필(`run_hch_prefill_hybrid`), 그룹 간 이중 버퍼 NUMA 고정 호스트 브로드캐스트(엄격 IOMMU 호환), 그룹별 NVLink/Host-L3 `PfTpEp`, 다중 랭크 종단 `VX_S4_MTP_BATCH`, 지연 S4 예약 `0`바이트(디코드 전문가 `100%` VRAM 상주 보존, 실시간 여유 VRAM 산정 및 `chunk = 128` 자동 폴백) 구현.
- **`TP+EP` 및 `Hybrid` CoW Radix Prefix Cache · 다중 랭크 스냅샷 활성화**: `gpu_backend.cpp`의 `TP+EP`/`Hybrid` Radix Prefix Cache·스냅샷 차단 해제, `restore_prefix_checkpoint()`의 모든 종단 랭크 `n_mtp`/`pend` 동기 복원 및 `slot_regions()`/`mtp_regions()`의 `pend_stride()` 오프셋 통일.
- **다중 NVLink 아일랜드 + 혼합 PCIe 프로브·클리크 플래너·멀티-그룹 `TP+EP` 체이닝·NVLink 보존 DP 분할**: `probe_cuda.cu` NVML 원격 PCI 버스 ID 조회(`nvmlDeviceGetNvLinkRemotePciInfo_v2`) 및 양방향 P2P 바이트 계산(`4.0 * bytes`) 수정, 최대 NVLink 클리크 추출(`find_nvlink_islands`)과 통합 후보 점수화, 정확한 CPU `PlanIn::spec_measure_tp_fn` S2 실측(`PASS 33.7`), `K = 8` 밀집 `TP` 샤딩 조건 통일, `--parallel hybrid --split CUTS@G0+G1+...` CLI 문법 및 `--replicas N` NVLink 아일랜드 보존 분할(`group_dp_replicas_by_topology`) 백포트.
- **전 비트폭(`1.5–16 bpw`) 호스트 AVX2·밀집 GPU 커널 및 멀티-스테이지 오프로드 마진 개선**: bit-exact inline AVX2 `dec_q4k`/`dec_q5k`/`dec_q6k`(`7.46×`/`5.48×`/`11.96×`), `DN4<T_BF16>`/`DN4<T_F16>`, 멀티-스테이지 `s3:grow` 여유 마진 `192/128 MB` 상향 반영.
- **검증 통과**: 호스트(`-DVX_CUDA=OFF`) 및 CUDA `-DVX_WERROR=ON` 경고 `0`건, **`CTest 9/9 PASS`**(`PASS 33.1–33.8`), `vx sim` `0` 위반 및 실기 `6× V100` (`VoltaXceed v0.1.6`) `Dual TP-2 -> TP-2` 4K S4 **`2,516.4 tok/s`** · `vx serve` `N=4` Radix 캐시 `TP+EP-4` **`4.94×`** / `Hybrid 1PP+TP-4` **`5.99×`** 가속 및 중도 중단 복구(`errors: 0`) 확인.

---

## [0.1.2] - 2026-11-30

### Speculative Decoding (`DFlash2` Hybrid Fix) & Companion Model Benchmarks
- **DFlash2 Worker NUMA Affinity Fix (`src/spec/dflash2_cuda.cu`)**:
  - Updated `pin_thread_to_device_numa()` to parse the full PCIe `local_cpulist` range mask (e.g. `24-31,88-95`) instead of pinning solely to the node's first core (`std::atoi`), preventing single-core RT IRQ threads (such as PCIe `aerdrv`) from starving the DFlash2 background worker (`avg_main_commit_ms` `125.9 ms -> 0.010 ms`).
  - Enabled `nonblock_handoff = false` by default in single-auxiliary-GPU (`4+1`, `draft_device2 < 0`) hybrid mode unless `VX_DFLASH2_NONBLOCK` is explicitly overridden, eliminating `d=2` poll misses (`+8.5 tok/s` out-of-the-box).
- **Verified Base & Uncensored `NL3-CNY256` + Universal `mtp.vxd` + `vx-p6-ko-dflash2-gen3` Benchmarks (`VoltaXceed README.md`)**:
  - Documented verified `4× V100-SXM2 NVLink @ 1,053 MHz` (`#120` 12-prompt `512t`, `relax 0.30`, `0 mismatches`) results: **Base `295.50 -> 318.64 tok/s`** (`2.78×`, Korean avg `290.7`), **Uncensored `297.48 -> 315.47 tok/s`** (`2.74×`, Korean avg `288.0`).

### 한국어 요약 (`v0.1.2`)
- **`dflash2_cuda.cu` 워커 NUMA 전체 코어 마스크 패치 및 `4+1` `nonblock_handoff` 자동 기본값 적용**: 단일 코어 IRQ 기아 스톨(`125.9 ms -> 0.010 ms`)을 근본 해결하고 무플래그 `4+1` 하이브리드에서 **Base `318.64 tok/s` · Uncensored `315.47 tok/s`** (`0 mismatches`) 달성.
- **Base/Uncensored `NL3-CNY256` · 공용 `mtp.vxd` · 자체 제작 `vx-p6-ko-dflash2-gen3` 실측 표와 드래프터 목적 안내를 `VoltaXceed README.md`에 반영**.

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
- **`16+16+32 GB` Pure-PCIe `PP-3` (`NL3-CNY256`, stock `877.5 MHz`)**: `N=8` concurrent serving **`192.4 → 329.7 tok/s` (`+71.4%`, forced 2L `334.7 tok/s`, `TTFT 704 ms`)**; 32K `pf_hi` **`2,667 tok/s` (`+63.0%`)**.
- **`2×16 GB` Pure-PCIe `PP-2`**: `N=4 172.4 (+68.3%)` / `N=8 160.1 (+42.2%)`, overtaking `1×32 GB` (`135.3`) across every workload.
- **`3×16 GB` NVLink `PP-3` (`IQ3_XXS`)**: 32K `pf_hi` **`764 → 3,052 tok/s` (`3.99×`)**; `vx-serve 8×8192` OOM resolved (`N=4 209.9`, `N=8 187.5`, forced 2L `200.0 tok/s`).
- **`4×16 GB` NVLink `TP-4+EP-4`**: 32K `pf_hi` **`5,437 tok/s`** (`IQ3_XXS` `5,611 tok/s`), `N=8` **`527.8 tok/s`** (`TTFT 324 ms`).

### 한국어 요약 (`v0.1.1`)
- **무플래그 비동기 2-레인 `PP` 동시 서빙 (`VX_PP_LANES`)**, **가변 비트폭 최밀 스테이지 `PP` 프리필·OOM 가드**, **단일/`PP` `cuBLAS`·L4 벡터화·균등 패스 프리필**, **CUDA 그래프 캡처 RAII 예외 안전성 및 `--mode exact` MTP 호환 수정**, **전역 브랜드(`CUDAXceed`/`VoltaXceed`) 통일 및 LF/BOM 위생 정리** 완료.

---

## [0.1.0] - 2026-11-29

First public release of **CUDAXceed** (`sm_61`–`sm_121a` portable upstream base) and **VoltaXceed** (`sm_70` Tesla V100-SXM2 / V100-PCIe architecture pack).

### Core Engine & Multi-GPU Parallelism (`CUDAXceed`)
- **Zero-Flag Auto Parallelism (`--stages auto`)**: Automatically discovers local GPUs, probes P2P/PCIe/NVLink bandwidth, and chooses the optimal topology:
  - Full-VRAM 4× NVLink 2.0 or Pure-PCIe rigs: auto-selects **TP-4 + EP-4** (toggleable via `VX_AUTO_TP_EP=0` or `--parallel pp|tp_ep|hybrid`).
  - Asymmetric / offload / mixed-capacity rigs (e.g., `16+16+32 GB` non-NVLink): auto-selects latency-optimal **Pipeline Parallelism (`PP`)** with balanced per-card headroom (`0` violations across `1,200` asymmetric 2-card DP checks and `10,500` ledger cells in `vx sim`).
- **NVLink & Pure-PCIe Host-L3 `TP+EP` AllReduce**:
  - Multi-SM Zero-Bounce Host-L3 AllReduce (`VX_TP_HOST_FP16`, lock-free `host_flag` barriers, zero PCIe P2P DMA so strict `AMD-Vi` / Intel `VT-d` IOMMU hosts run cleanly with `0` IOMMU faults).
  - NVLink 2.0 4× direct P2P fused AllReduce + batched `Q/K/V` / `Gate/Up` GEMMs.
- **64K Long-Context Chunked Prefill**: Verified up to `65,561` tokens (`ctx=67584`, `2,904.6 tok/s` on 4× V100-SXM2-16GB) with zero OOM and `PfPipeSetupGuard` RAII resource safety.
- **3-Tier Offloading & Speculative Decoding**: VRAM / pinned Host RAM / SSD `ExpertTier` with waterfill scheduling, `DFlash2` / `MTP` speculative decoding (`--drafter`), and 30+ GGUF quantization formats including `NL3`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q4_K`, `Q8_0`, `BF16`, `FP16`.
- **OpenAI & Ollama-Compatible HTTP Server (`vx serve`) & Control CLI (`vx ctl`)**:
  - Continuous batching, SSE streaming, structured JSON grammar (`json_object`), reasoning/thinking toggles, `/api/tags`, `/api/generate`, `/api/chat`, `/api/version`.
  - Loopback security hardening: `Host` DNS-rebinding protection (`403`), browser `Origin` CSRF guard (`403`), `POST Content-Type` check (`415`), `--api-key` bearer auth (`401`), and `--cors-allow-origin`.
- **Portability & Release Hygiene**:
  - Portable `libcublas` resolution (`VX_CUBLAS_LIB` → `dlopen` via `LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache` → `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT` → `/usr/local/cuda/lib64` → `dladdr(&cudaGetDevice)`), relocatable `cmake --install` (embedding CUDA Toolkit `RUNPATH`), Win32 MSVC guards (`LoadLibraryA`/`GetProcAddress`, `CX_ENABLE_DFLASH2 AND NOT WIN32`), and unified `PROJECT_VERSION` + per-fork branding in `vx version` and `/api/version`.
  - Zero-conflict architecture fork layout (`cmake/fork_default.cmake`, `src/arch/<pack>/`, `profiles/<pack>/`).

### Volta `sm_70` Architecture Pack (`VoltaXceed`)
- Hand-tuned Volta `mma.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `arch_tc2_table.cuh`) with zero C++ compiler warnings under `-DVX_WERROR=ON` (`-Werror` / `/WX`) and zero `nvcc` warnings/remarks.
- Verified roofline performance on 4× Tesla V100-SXM2-16GB (NVLink 2.0 & Pure-PCIe Host-L3) and 3× non-NVLink V100 (`16+16+32 GB`, strict `AMD-Vi` IOMMU), plus `vx gpu-kcheck` (`0 failure(s)`) on both `V100-SXM2-16GB` and `V100-PCIE-32GB`.

### Verification Summary
- `-DVX_WERROR=ON` clean build (`0` C++ warnings under `-Werror` / `/WX`, `0` `nvcc` warnings/remarks); CPU-only `-DVX_CUDA=OFF` (`CTest 9/9`); cross-arch `sm_80 + sm_86` clean compile.
- `vx sim` full suite (`RC=0`): `21` representative rigs (`0` failures), `1,200` asymmetric 2-card DP (`0` violations), `150` S2 (`0` violations), `10,500` ledger/APU cells (`0` violations).
- `ASan + UBSan` (`0` ASan / `0` UBSan errors across all 9 tests).
- `--mode reproducible --check-invariance` (`N=1,2,4`): `0` mismatches on both NVLink 4× and Pure-PCIe 4×.

---

### 한국어 요약 (`v0.1.0`)
- **CUDAXceed** (이식 가능한 범용 CUDA 코어) 및 **VoltaXceed** (NVIDIA Volta `sm_70` 전용 최적화 포크) 최초 정식 릴리스.
- **제로-플래그 `--stages auto`**: NVLink 4× / Pure-PCIe 4× 풀-VRAM 환경은 `TP+EP` 자동 선택, 비대칭(`16+16+32 GB`)·오프로드 환경은 균형 헤드룸 `PP` 자동 선택.
- **Host-L3 Zero-Bounce Pure-PCIe AllReduce**: PCIe P2P DMA 없이 동작하여 엄격한 `AMD-Vi` / `VT-d` IOMMU 환경에서도 `IOMMU=0 / Xid=0`으로 안정 구동.
- **64K 롱컨텍스트 프리필**, **OpenAI·Ollama 호환 `vx serve` + 루프백 보안(DNS 리바인딩/CSRF/Bearer 인증)**, **C++ 경고 0건(`-DVX_WERROR=ON`, `-Werror` / `/WX`) 및 `nvcc` 경고·remark 0건**, **`vx sim` 위반 0건**, **`CTest 9/9`**, **`vx gpu-kcheck` 실패 0건**, **`reproducible` 배치 불변성 불일치 0건** 검증 완료.
