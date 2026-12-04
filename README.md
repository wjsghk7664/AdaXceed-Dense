# CUDAXceed

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

**CUDAXceed** is a standalone 3-tier (`VRAM <-> RAM <-> SSD`) offloading LLM inference engine (the portable CUDA upstream base for per-architecture optimization forks such as **VoltaXceed**) written from scratch in C++20 and CUDA to run **Qwen3.8-Flash-Next** (`general.architecture == "qwen4exp"`) across the full 1.5–16 bits-per-weight precision spectrum on single or multiple GPUs, pinned host RAM, and NVMe/SATA SSD storage.

Built with target-SASS optimization and end-to-end quality verification on NVIDIA Volta (`sm_70`), hardware execution verification on NVIDIA Blackwell (`sm_120a`) and Ampere (`sm_86`), and 11 native SASS targets plus PTX from Pascal (`sm_61`) to Blackwell (`sm_100a`, `sm_120a`, `sm_121a`), CUDAXceed probes installed GPUs, PCIe/NVLink/PLX links, NUMA RAM bandwidth, and storage media at startup to size memory budgets and work splits automatically.

📖 **[Architecture Guide](docs/ARCHITECTURE.md)** · 🔀 **[Architecture Fork Guide](docs/ARCH_FORK_GUIDE.md)** · 📋 **[Changelog](CHANGELOG.md)** · 🤝 **[Contributing & Hardware Tuning Guide](CONTRIBUTING.md)** · 📜 **[Third-Party Notices](THIRD_PARTY_NOTICES.md)**

---

### Hardware Verification & Support Matrix

| Status | Architectures & Platforms | Tested / Target Hardware | What Was Verified |
| :--- | :--- | :--- | :--- |
| **1. Measured & Quality-Verified** | **Volta (`sm_70`)** on **Linux `x86_64` (`AVX2`)**, CUDA 12.8/12.9 *(CUDA 13+ dropped `sm_70`)* | Tesla V100-SXM2-16GB & V100-PCIe-32GB (`1×`/`2×` `VR`/`VRS` offload; `4×` NVLink 2.0 `TP+EP` & `Dual TP-2 -> TP-2`; `4×` Pure-PCIe single-switch & Cross-NUMA `SYS` `TP+EP` Host-L3; `3×` non-NVLink `16+16+32 GB` strict `AMD-Vi` IOMMU `PP-3`; `5×`/`6×` `1–2 PIX x8 + 4 NVLink 2.0` `Hybrid 1PP+TP-4` & full `2.96–16.00 bpw` sweep) | **Full SASS optimization, reference KL & task quality gates, and multi-topology roofline benchmarks measured on physical hardware**: `mma.sync.aligned.m8n8k4` Tensor Core SASS, `--mode exact` ($\text{KL} \le 0.001$) and `--mode default` / `--mode reproducible` gates, 3-tier offloading (`1.5–16 bpw` incl. inline AVX2 `Q4_K`/`Q5_K`/`Q6_K` & `BF16`), `4K..64K` S4 chunked prefill (single, `PP`, `TP+EP`, & multi-group `Hybrid` `StageGroup`), zero-flag `--stages auto` `TP+EP` (NVLink & Pure-PCIe Host-L3) / `PP` / `Hybrid`, True-NUMA pinned allocator, strict-IOMMU host staging, and multi-request OpenAI/Ollama HTTP serving (`SSE`, `json_object`, `N=1..8`, CoW Radix Prefix Cache on `PP`/`TP+EP`/`Hybrid`, mid-stream abort). |
| **2. Executed & Compatibility-Verified** | **Blackwell (`sm_120a`)** & **Ampere (`sm_86`)** on **Windows 10 `x86_64` (`AVX2`)** | GeForce RTX 5050 8 GB (`sm_120a`) & GeForce RTX 3060 12 GB (`sm_86`) on Windows 10 Pro 22H2 (Build 19045, MSVC 19.44; CUDA 12.9.86, 13.0.3, 13.5.0) *(other RTX 50 / RTX 30 SKUs share `sm_120a` / `sm_86` SASS)* | **Executed on physical hardware**: **CUDA 12.9.86** verified end-to-end on RTX 5050 `sm_120a` (`vx gpu-kcheck` 112/112 + 3-tier SSD `vx serve` on `IQ3_XXS` / `Q8_0`) plus `vx gpu-kcheck` 110/110 on RTX 3060 `sm_86`; **CUDA 13.5.0** (`sm_75+`) verified for build and `vx gpu-kcheck` on Windows 10 (`RTX 3060` `sm_86` 110/110, `RTX 5050` `sm_120a` 112/112) and **CUDA 13.0.3** verified on `RTX 5050` `sm_120a` 112/112 (serving and Linux+CUDA 13 unverified). Covers `mma.sync.aligned.m16n8k16` multi-row decode GEMV (`dense_tc2_16816.cuh`, 15 formats compiled & kcheck-executed (13 quantized + BF16/F16), output-validated & cold-L2 autotuned over 5 trials with a `10%` margin), 5th-gen `m16n8k64.block_scale` FP4 (`MXFP4`/`NVFP4`) MMA (`sm_120a`), `mma.m16n8k32.s32.s8` INT8 Tensor Core `hc3` experts, chunked Tensor Core GDN prefill (`pf_gdn_gch6`), 128K split-select QSA, and 32-format prefill GEMMs. |
| **3. Compile-Only Targets** | **Pascal (`sm_61`)**, **Turing (`sm_75`)**, **Ampere (`sm_80`, `sm_87`)**, **Ada (`sm_89`)**, **Hopper (`sm_90a`, `compute_90`)**, **Blackwell Datacenter & SoC (`sm_100a`, `sm_121a`, `compute_120`)**; **`AVX-512` / `AVX-VNNI` (`x86_64`)**, **`ARM64 NEON` (`aarch64` build target only)** | Tesla P40 (24 GB), GTX 1080 Ti, Tesla T4 (16 GB), A100 (40/80 GB), CMP 170HX (8 GB), RTX 40-series, H100/H200, B200 (`sm_100a`), DGX Spark GB10 (`sm_121a`), Jetson Orin (`sm_87`, requires CUDA 12.9 cross/JetPack toolchain) | **CUDA targets (`sm_61`..`sm_121a`) and opt-in `AVX-512`/`AVX-VNNI` (`VX_CPU_ISA=avx512\|avx512vnni\|avxvnni`) compile into the `x86_64` fat binary (`-DVX_WERROR=ON`), while `ARM64 NEON` (`+dotprod+i8mm`) compiles on `aarch64` (`VX_ARM64`); planner/contract invariants are covered by `ctest` (`9/9`) and `vx sim`, not executed on physical hardware yet**: includes `sm_61` 3-limb `__dp4a` GEMV + 3-limb `pf_gemm_hilo` (`2-limb` `pf_gemm_hi`), `sm_61`/`sm_75` `< 44 KB` `pf_gdn_gch_compact`, `sm_75+` Tensor Core decode/prefill GEMMs, `K = 8` (`DGX-1`) `TP+EP`, `8`-card `Dual TP-4 -> TP-4` and `K > 48` `DP×PP`, `libcufile.so` GDS, Windows 11 `IoRing`, and integrated `UMA` zero-copy. Hardware test reports are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md). |

---

### Quickstart, Requirements & Limitations

#### 1. Model & Memory Regimes
- **Supported Model Architecture**: **Qwen3.8-Flash-Next** GGUF v2/v3 shards (`general.architecture == "qwen4exp"` only; other GGUF architectures are rejected with an explicit error). Typical 3–4 bpw quantizations (`NL3-CNY256`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) use **~46.5–71 GB** of GPU-mapped weights (`~42–64 GB` routed MoE experts + dense/attention/shared tensors) plus **28.8 GB** of RAM/SSD-resident Per-Layer Embeddings (`PLE`), totaling **~75–100 GB** across shards on disk.
- **3-Tier Memory Regimes**:
  - **`V` (All-VRAM)**: `>= 58–68 GB` aggregate GPU VRAM across 1 or more cards (e.g., an 80 GB+ card or multi-GPU `TP+EP` / `PP-2+`; a single 16/32 GB card runs `VR` / `VRS`).
  - **`VR` (VRAM + Pinned Host RAM)**: e.g., a 16–32 GB GPU with `>= 64 GB` system RAM (experts pinned via `cudaHostRegister`, falling back automatically to 256 MB chunked `cudaHostAlloc` on environments with restricted page locking such as WSL2).
  - **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: e.g., an 8–12 GB GPU with 16–32 GB system RAM and `>= 80–105 GB` SSD space for 3–4 bpw GGUF shards (including PLE). Live SSD offloading rejects rotational HDDs by default unless `--allow-hdd` is explicitly passed.
- **Default Serving Slots × Context Length**: Automatically sized by VRAM tier (`< 7 GB -> 1 × 4096`, `7..13 GB -> 2 × 4096`, `>= 13 GB -> up to 8 × 8192` via the KV/offload slope solver; override with `--slots` and `--ctx`).
- **Bundled Assets & Relocation**:
  - `assets/qwen38fn_popularity.txt` (`24,560` non-zero `(layer, expert, count)` entries across `48 × 512 = 24,576` routed experts, with the `16` zero-hit tail experts receiving uniform floor weight; profiled from Qwen3.8-Flash-Next routing traces across multilingual prose, code, math, and reasoning prompts) and `assets/qwen38fn_vocab64k_ids.txt` (top `65,536` token IDs ranked by corpus frequency from the 248,320-token Qwen3.8-Flash-Next tokenizer for compact `.vxd` MTP head projection) are bundled in this repository and auto-detected from the build or `cmake --install` prefix (`share/cudaxceed/assets/`, with `share/voltaxceed/assets/` fallback). Set `VX_ASSETS_DIR` if moving standalone binaries without the install tree.
  - `.vxd` drafter lookup order: `--drafter <file.vxd>`, `VX_DRAFTER`, then `mtp.vxd`, `qwen38fn_mtp.vxd`, and `qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd` in the model directory.

#### 2. Optional 2-Step Speculative MTP Drafter Setup (`qwen38fn_mtp.vxd`)
CUDAXceed runs target-only decoding out of the box, and achieves higher single- and low-concurrency decode throughput when paired with the 1-layer Multi-Token Prediction (MTP) speculative drafter (`~5.21 GB` raw BF16 download $\rightarrow$ compact `.vxd` quantized drafter; requires **Python 3.8+**, verifies all 31 files against pinned `de4b8e4d` SHA-256 digests, and prompts `[y/N]` interactively unless `--yes` is passed):

```bash
# 1. Download the 31 BF16 MTP drafter tensors from Hugging Face (pinned SHA-256 verified, resumable; --yes skips prompt)
./build/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]

# 2. Convert & bind against your local Qwen3.8-Flash-Next GGUF shard
./build/vx-spec convert --mtp ./mtp_raw --model /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --out qwen38fn_mtp.vxd
```

#### 3. Run Interactive Chat or the HTTP Server
```bash
# Inspect hardware probe & planned 3-tier memory budget
./build/vx probe
./build/vx plan /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --notice

# Interactive terminal chat (defaults to 1 slot in direct GPU mode)
./build/vx chat /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --drafter qwen38fn_mtp.vxd

# OpenAI & Ollama-compatible HTTP server on 127.0.0.1:8080
./build/vx serve /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --drafter qwen38fn_mtp.vxd --host 127.0.0.1 --port 8080
```

#### 4. Platform Scope & Current Limitations
- **Linux (`x86_64 AVX2`)** is the primary optimization and benchmark platform.
- **Windows 10 (`x86_64`, MSVC 19.44 + CUDA 12.9 or CUDA 13.0 / 13.5)** is portable, warning-clean (`/W4`), and verified on Windows 10 Pro (Build 19045, MSVC 19.44): **CUDA 12.9.86** is verified end-to-end (`vx serve` + `vx gpu-kcheck` 112/112 on RTX 5050 `sm_120a`, plus `vx gpu-kcheck` 110/110 on RTX 3060 `sm_86`), **CUDA 13.5.0** (`sm_75+`) is verified for build and `vx gpu-kcheck` on `RTX 3060` `sm_86` (110/110) and `RTX 5050` `sm_120a` (112/112), and **CUDA 13.0.3** is verified for build and `vx gpu-kcheck` on `RTX 5050` `sm_120a` (112/112; serving on CUDA 13 is unverified). Includes UTF-8 console output/arguments, WDDM process VRAM budgeting (`wddm_proc_cap_bytes`) to mitigate OS shared-memory paging, and buffered NTFS Standby-List SSD tiering by default (uses asynchronous IOCP overlapped `ReadFile` by default on Windows 10/11, with Windows 11 `CreateIoRing` opt-in via `VX_WIN_IORING=1` and synchronous fallback only if IOCP is unavailable; unbuffered `FILE_FLAG_NO_BUFFERING` is opt-in via `VX_WIN_DIRECT_COLD=1` / `VX_WIN_DIRECT_FILL=1`). Kernel and NUMA performance tuning remains Linux-first.
- **Multi-GPU (`TP+EP` / `PP` / `Hybrid`)**: Single-GPU (`1×16/32 GB`), `2×` offload `PP-2` / `TP-2`, `3×` non-NVLink asymmetric `16+16+32 GB` strict-IOMMU `PP-3` & `3×` NVLink `PP-3`, `4×` NVLink 2.0 `TP+EP` & `Dual TP-2 -> TP-2`, `4×` Pure-PCIe (single-switch and Cross-NUMA `SYS`) `TP+EP`, `5×` `Hybrid 1PP+TP-4` / `PP-5`, and `6×` `PP-6` with MTP, S4 chunked prefill (`4K..64K`), and concurrent HTTP serving (`N=1..8`) are hardware-verified on Volta (`sm_70`) under zero-flag `--stages auto`. `K = 8` (`DGX-1`), `8`-card `Dual TP-4 -> TP-4`, and `K > 48` `DP × PP` are simulation-verified (`ctest` `vx-plan-fixture`). Note that Volta (`sm_70`) requires CUDA 12.8/12.9 because NVIDIA dropped `sm_70` in CUDA 13.x+.
- **HTTP Loopback Security (`403` / `415`)**: When bound to `127.0.0.1` without `--api-key`, `vx serve` rejects non-loopback `Host` headers (such as `host.docker.internal` or reverse-proxy virtual hosts -> `403`), cross-origin browser `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`) to block DNS rebinding and CSRF. Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`) to authorize non-loopback `Host` headers; for browser apps, also set `--cors-allow-origin <origin>` (e.g., `http://localhost:3000`, which controls CORS `Origin` checks and does **not** disable `Host` validation).

---

### Precision Modes & Default-On Lossy Optimizations

CUDAXceed separates numerical precision into three explicit modes (`--mode default|reproducible|exact`) and prints all active lossy optimizations in the startup banner (`vx plan --notice`, `vx serve`, `vx chat`):

- **`--mode default` *(Default — Speed Mode with Quality-Gated Lossy Optimizations)***:
  - Enables lossy approximations that passed reference teacher-forced KL and downstream task quality gates on `sm_70` (measured across ~6,400 positions against the CPU FP32 reference, compared against the `--mode exact` threshold of $\text{KL} \le 0.001$):
    - `FP16` KV cache (`KL = 0.00678`), `pf_gdn_gch` chunked FP16-state GDN prefill recurrence with FP32 overflow fallback (`KL = 0.01233`), `hc_q8` INT8 Hyper-Connection state mixing (`KL = 0.0266`), `h6_combine_u` fused MoE combine + Hyper-Connection decoder (`KL = 0.00043..0.00067` across $R = 1..8$), and `hc3` INT8-activation grouped MoE experts on `IQ2_*`/`IQ3_*`/`NL3` (`KL = 0.0436`; `Q8_0` via `VX_HC3_Q8=1` and `IQ4_XS`/`Q4_K` via `VX_HC3_IQ4_Q4K=1` are OFF by default).
    - Non-resident cold-expert window tail-skip `q2_r7` when offloading (`fv < 0.98`, `KL = 0.0556`; automatically disabled when all experts fit in VRAM).
    - `cpu-act-q8` host AVX2 INT8 activations for `IQ`-family routed experts on `<= 20 GiB`, SSD-tier, or narrow-link (`<= 4.5 GB/s`) offloading (`KL = 0.0164`; `Q8_0`/`IQ4_NL` gate-up stays FP32 unless `VX_CPU_Q8_B32=1` with `--opt-in cpu-act-q8` in non-reproducible `--mode default`).
    - `s3_tail_depth_r6` tree-depth cold-miss pruning strictly on non-tier `13..20 GiB` cards with `0.15 <= fv < 0.38` (`KL = 0.0740`).
    - `q2_live_r7` SSD demand-miss tail-skip on 3-tier `VRS` setups with `fv_tier < 0.45` and `ssd_only <= 0.60` (`KL = 0.0459`).
  - **Short-Prefill `CertainChain` Routing**:
    - Active only in non-reproducible `--mode default` (bypassed in `--mode reproducible` / `--mode exact` in favor of S4 whenever S4 is available). Prompts up to `VX_PF_SHORT_MAX` (non-SSD RAM offloading auto-calibrates in `32..256` from the S4 vs. decode-window miss crossover; SSD-tier `ssd_only > 0.01` defaults to `32`; all-VRAM `TP+EP`/`Hybrid` uses `VX_PF_TPEP_SHORT_MAX`, default `256`; all-VRAM single-GPU/`PP` uses S4 at `pos == 0` without `ws_lend`, or up to `256` when `ws_lend` is active or `pos > 0`) run as certain chains on the decode graph with the active default-on decode-path approximations rather than bitwise-matching S4 chunked prefill, while scheduler short-first preemption stays capped at `<= 64` tokens.
  - **Speculative Verification & Multi-Request Depth Rules**:
    - In `Mode::Default` unshaped greedy decoding (`temperature = 0`, no output grammar enforced), quality-gated relaxed greedy acceptance (`relax`, `R=0.30, prose=0.10`) is **Default-ON (`Lossy::DefaultOn`)** across `vx serve`, `vx chat`, `vx bench`, and `vx-spec` (`vx-spec bench --arms|--arm|--verify` disables `relax` by default for isolated arm comparisons unless `--relax` is passed). It is automatically disabled when `temperature > 0`, when **output grammar is enforced** (`json_schema`, `json_object`, explicit GBNF grammar, or forced `tool_choice` — whereas `tool_choice: "auto"` without grammar keeps unshaped greedy decoding), or in `--mode exact` / `--mode reproducible` / `--reproducible`. Opt out via `--no-relax`, `--relax 0`, `--disable relax`, `VX_DEFAULT_RELAX=0`, or per-request `"vx_relax": 0`. Non-zero per-request `"vx_relax"` values must lie in `[0.30, 1.0]` by default (values `< 0.30` require server `--opt-in relax`, which lifts the `0.30` per-request floor) and are rejected (`400`) if `relax` was disabled at server startup.
    - When an MTP drafter is active under concurrent decoding: `TP+EP` full-VRAM caps `2..4` active decoders to `<= 3` draft nodes and `>= 5` to `<= 1` draft node; non-`TP+EP` single-lane (`residency >= 0.45`) caps `3..4` active decoders to `<= 1` and `>= 5` to `0` by default (or `<= 1` for `5..8` with `VX_SERVE_MULTI_SPEC=1` when non-tier `residency >= 0.80`); 2-lane `PP` offloading (`residency < 0.999`) caps `>= 3` active decoders per lane (`>= 5` total across 2 lanes) to `0` by default (`VX_SERVE_MULTI_SPEC=1` unlocks `<= 1` for `3..4` per lane / `5..8` total when `residency >= 0.80` and `rows >= 8`); low-residency offloading (`residency < 0.45`) caps `>= 3` active decoders to `0` even with `VX_SERVE_MULTI_SPEC=1`. (`VX_SCHED_MULTI_MODE=0` disables only scheduler-side fair-share capping, not `SpecEngine`'s runtime depth cap.)
    - Opt-in lossy features (`Lossy::OptIn`, OFF by default and rejected in `exact`/`reproducible` modes) include `--opt-in kv_int8` (required alongside `--kv i8`), `--opt-in kv_k32`, `--opt-in gdn-fp16` (enables FP16 GDN state compression in non-reproducible `default` mode; `VX_GDN_STATE_FP16=1` requires `--opt-in gdn-fp16` and is rejected standalone, while `VX_GDN_STATE_FP16=0` forces it off), `--opt-in tail-vram`, and `--opt-in pf_hi` (additionally, `--opt-in relax` lifts the `0.30` per-request `"vx_relax"` floor).
- **`--mode reproducible` *(Bitwise Reproducible Mode)***:
  - Disables runtime autotuning, online drift replanning, and dynamic CPU/GPU work-stealing races; defaults speculative draft depth to `0` (`--reproducible`) and enforces fixed R-bucket batch-invariant reduction order for deterministic token generation across runs.
- **`--mode exact` *(Reference-Verified Lossless Mode)***:
  - Forces full **FP32 KV cache** (rejecting `VX_KV_DTYPE` / `--kv` lossy overrides), disables all lossy features, and selects **only** `(op, format)` kernel entries certified `Precision::Exact` ($\text{KL} \le 0.001$ on `sm_70`: `gemv` 10 formats [`Q6_K`, `BF16`, `F32`, `Q2_0`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`], `pf_gemm_hilo` 14 GGUF formats [`F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q2_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`] + `NL3_32`/`NL3_8` and 3 `_L4` packed formats, `expert_gate_up` 9 formats [`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q8_0`, `NL3_32`, `NL3_8`], `expert_down` 3 [`IQ4_NL`, `Q2_0`, `Q8_0`], and **`AVX2`-only** host CPU `s3_cpu_gu` 9 / `s3_cpu_down` 3).
  - *Architecture Scope*: `--mode exact` starts up only on GPU architectures where `Precision::Exact` entries have been reference-verified (currently Volta `sm_70`). On other GPUs, use `--mode reproducible` or set `VX_ALLOW_CROSS_ARCH_EXACT=1` (unverified; passing `--verify` alone does not bypass this architecture check for the FP32 KV store).
  - *Note on `--verify`*: On `sm_70` (or when `VX_ALLOW_CROSS_ARCH_EXACT=1` is set), the remaining supported GGUF formats and `scalar` / `AVX-512` / `ARM64 NEON` CPU paths are `Precision::Unverified` and require `--verify` in `--mode exact` (or run via compatibility fallback in `default`/`reproducible` modes); `--verify` disables automatic policy selection and does **not** imply `Exact` certification.

---

### Key Architectural Features

- **3-Tier Moving Market (`VRAM <-> RAM <-> SSD`)**:
  - Unified value-based memory market pricing every VRAM, pinned RAM, and SSD slot by critical-path time saved per verification window, with zero-writeback clean eviction (`VX_S3_ZERO_WRITEBACK=1`) and popularity-sorted low-RAM static exclusive placement (`VX_S3_STATIC_EXCL=auto`).
  - **Hybrid Offloading Engine (`src/offload/`)**: Splits MoE misses across the full `1.5–16 bpw` spectrum between NUMA-local host CPU worker queues (`AVX2` default on x86-64 including bit-exact inline `Q4_K`/`Q5_K`/`Q6_K`, `Q8_0`, and `BF16` kernels alongside `DN4<T_BF16>`/`DN4<T_F16>` dense GPU kernels, portable scalar fallback, opt-in `AVX-VNNI` / `AVX-512` via `VX_CPU_ISA=avxvnni|avx512vnni|avx512`, and `ARM64 NEON` on `aarch64`) and asynchronous PCIe H2D pulls.
  - **Storage Tier (`src/tier/`)**: Parallel slab unpacking, adjacent read coalescing, per-thread Linux `io_uring` (with automatic multi-worker `pread` pool fallback when `io_uring` is blocked by container `seccomp`), optional runtime `dlopen("libcufile.so")` GDS, multi-NVMe striping, and Windows 10 buffered/unbuffered SSD I/O.
- **Speculative MTP Tree Decoding (`src/spec/`) & Chunked Prefill (`src/prefill/`)**:
  - Dynamic MTP candidate tree construction + optional Linux `4+1` DFlash2 block-16 early-tap streaming and `T1`-conditioned DMTP parallel continuation drafters (`CX_ENABLE_DFLASH2=ON`, with S4 5-layer tap capture `VX_DFLASH2_S4_PREFILL=1` and `VX_DMTP_BATCH_MIN_CAP=4` auto-fallback), token recycling, prose N-gram matching, zero-copy frontier state commit, GPU device sampling (greedy, temperature, top-p incl. `0`, top-k, min-p, penalties, DRY, `logit_bias`, GBNF/JSON schema masks), and default-on quality-gated relaxed greedy verification (`relax`, `R=0.30, prose=0.10` in unshaped greedy `default` mode; opt out via `--no-relax` or `VX_DEFAULT_RELAX=0`).
  - Layer-ordered chunked prefill across all 32 supported GGUF formats, chunked Tensor Core GDN recurrent prefill (`pf_gdn_gch6` / `pf_gdn_gch_compact` with lossless FP32 overflow fallback), 128K split-select QSA indexing, idle workspace lending (`ws_lend`), and decode-interleaved prefill (`VX_PREFILL_INTERLEAVE=1`).
- **Zero-Flag Multi-GPU Parallelism (`src/multi/`, `--stages auto`)**:
  - Startup hardware/link probing (NVML active NVLink remote-PCI island detection + calibrated bidirectional P2P bandwidth, cached per hardware and CPU-affinity mask fingerprint) automatically selects the optimal multi-GPU mode across single-island, multi-island NVLink, and mixed-PCIe rigs with zero topology flags: full-VRAM **`TP+EP`** on homogeneous `K ∈ {2, 4, 8}` NVLink (`>= 50 GB/s`, LL8/Direct PUSH P2P) and `K ∈ {2, 4}` Pure-PCIe (`>= 6 GB/s`, Multi-SM Zero-Bounce AllReduce + 4-thread NUMA-local `HostL3Reducer` + True-NUMA `mmap + mbind + cudaHostRegister` allocator + Full-Duplex Skip-Own DMA S4 prefill) with full MTP drafting, `4K..64K` S4 chunked prefill, and multi-slot concurrent serving (`N = 1..8`); headroom-aware DP **`PP`** (up to 48 stages/replica, NVLink-island-preserving `DP × PP` via `--replicas N`, L1 wavefront `VX_L1_PW`, zero-flag async 2-lane concurrent `PP` serving via `VX_PP_LANES`, variable-bpw tightest-stage prefill & OOM guards, automatic largest-VRAM terminal placement for asymmetric `16+16+32 GB` setups, and automatic strict-IOMMU host staging whenever native P2P atomics are unavailable); and generalized multi-group **`Hybrid`** (`StageGroup` chains such as `1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, or `TP-4 -> 1PP`) with full Tensor Core S4 chunked prefill, zero deferred S4 workspace reservation, and strict-IOMMU-safe NUMA-pinned inter-group broadcast.
- **OpenAI & Ollama HTTP Server (`src/serve/`)**:
  - Endpoints `/v1/chat/completions` (supporting both string and multimodal-style text-part array `content`), `/v1/completions`, `/v1/models`, `/v1/status`, `/health` (`503` on device fault), `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/tokenize`, `/detokenize`, plus Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`, `<tool_call>` parsing, `<think>...</think>` separation, two-phase CoW paged KV admission control (`503` on temporary pool exhaustion), CoW radix prefix caching & multi-rank prefix snapshots across single-GPU, `PP`, `TP+EP`, and `Hybrid`, and idle sleep/wake (`vx ctl sleep|wake`).

---

### Build Instructions

#### Prerequisites & Driver Requirements
- **CMake**: `>= 3.24` (`>= 3.26` for `90a`/`100a`/`120a`/`121a` targets; Ninja recommended: `-G Ninja`)
- **CUDA Toolkit**: **CUDA 12.8 / 12.9** *(12.9 recommended)* or **CUDA 13.0 / 13.5** (static `cudart`, zero compile-time cuBLAS/cuDNN/CUTLASS link dependencies; optional runtime `dlopen` / `LoadLibrary` of `libcublas` via `VX_CUBLAS_LIB` for accelerated prefill GEMM when available, with automatic fallback to built-in CUDA Tensor Core kernels).
  - **CUDA 12.8 / 12.9 (`12.9.86` recommended)** *(recommended for full 13-target fat builds and required for Pascal/Volta)*: Verified end-to-end (`sm_61..sm_121a`; verified on Linux V100 `sm_70` and Windows 10 RTX 5050 `sm_120a` `vx serve` + `vx gpu-kcheck` 112/112, plus RTX 3060 `sm_86` `vx gpu-kcheck` 110/110). CUDA 12.9 is the final CUDA release supporting offline native SASS compilation for Pascal (`sm_61`) and Volta (`sm_70`) alongside Blackwell (`sm_120a`, `sm_121a`).
  - **CUDA 13.0 / 13.5 (`13.0.3`, `13.5.0`)** *(for Turing `sm_75` through Blackwell `sm_121a`+; `sm_61`/`sm_70` were removed by NVIDIA in CUDA 13.0)*: Verified for build and `vx gpu-kcheck` on Windows 10 (`CUDA 13.5.0`: `RTX 3060` `sm_86` 110/110 and `RTX 5050` `sm_120a` 112/112; `CUDA 13.0.3`: `RTX 5050` `sm_120a` 112/112; serving on CUDA 13 and Linux + CUDA 13 runtime execution are unverified).
- **NVIDIA Driver**:
  - Linux `>= 525.60.13` for CUDA 12.8/12.9 (`>= 580` for CUDA 13.x without forward-compat).
  - **Volta (`sm_70`)**: Requires **CUDA 12.8 / 12.9 (12.9 recommended)**, the **NVIDIA proprietary kernel module** (NVIDIA Open Kernel Modules `nvidia-open` do not support Volta), and driver branch `< R590` (pass `--ignore-driver` to bypass check if needed).
- **C++20 Host Compiler**:
  - **Linux**:
    - `CUDA 12.9`: `GCC 13–14` or `Clang 17–19`.
    - `CUDA 13.0–13.1`: `GCC 13–15` or `Clang 17–20`.
    - `CUDA 13.2+`: `GCC >= 13` (incl. `15+`) or `Clang >= 17` (incl. `20+`).
    - *Building with CUDA 12.9 on Ubuntu 25.10+ / Fedora 42+ / Arch (where default `g++` is GCC 15+)*: Install `g++-14` (or `clang++-19`) and pass **both** C++ and CUDA host compilers explicitly:
      ```bash
      cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
        -DVX_NATIVE_ARCH=ON
      ```
  - **Windows 10 (`x86_64`)**:
    - `CUDA 12.9` and `CUDA 13.0–13.1`: Visual Studio 2022 (`MSVC 19.30–19.44`, `_MSC_VER 1930–1944`; verified on `MSVC 19.44`) + Ninja.
    - `CUDA 13.2+` (incl. `13.5.0`): Visual Studio 2022+ (`MSVC >= 19.30`, verified on `MSVC 19.44`) + Ninja.
  - *(Pass `-DVX_ALLOW_UNSUPPORTED_COMPILER=ON` to downgrade CMake host-compiler ceiling checks to warnings on newer point toolchains; strict warnings-as-errors `-Werror` / `/WX` are opt-in via `-DVX_WERROR=ON`.)*

#### 1. Fast Single-GPU Native Build (Recommended)
`-DVX_NATIVE_ARCH=ON` (or `-DVX_CUDA_ARCH=native`) detects your installed GPU and compiles SASS only for that architecture, automatically mapping Blackwell `120` $\rightarrow$ `120a-real` and Hopper `90` $\rightarrow$ `90a-real` so hardware FP4/TMA instructions are enabled:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build -j
```

#### 2. Specific GPU Architecture Build (`-DVX_CUDA_ARCH`)
```bash
# NVIDIA Volta (Tesla V100 16GB/32GB, Titan V — requires CUDA 12.8/12.9, 12.9 recommended)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="70-real" && cmake --build build -j

# NVIDIA Ampere (A100 40/80GB -> "80-real"; CMP 170HX 8GB -> "80-real"; RTX 30-series / A40 -> "86-real")
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="86-real" && cmake --build build -j

# NVIDIA Ada Lovelace (RTX 40-series, L40S)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="89-real" && cmake --build build -j

# NVIDIA Blackwell (RTX 50-series, RTX PRO 6000 -> "120a-real"; B200 -> "100a-real"; GB10 -> "121a-real")
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="120a-real" && cmake --build build -j

# NVIDIA Pascal ("61-real", CUDA 12.8/12.9), Turing ("75-real"), or Hopper ("90a-real"; bare "90"/"120" keeps PTX)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="75-real" && cmake --build build -j
```

#### 3. Multi-Arch Fat Binary Build (Default) & Installation
Omitting `VX_NATIVE_ARCH` and `VX_CUDA_ARCH` automatically queries `nvcc --list-gpu-code` and compiles all supported targets—11 native SASS targets (`sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_87`, `sm_89`, `sm_90a`, `sm_100a`, `sm_120a`, `sm_121a`) plus PTX for `compute_90` and `compute_120` on CUDA 12.9, or `sm_75` through `sm_121a`+ plus PTX on CUDA 13.x. `VX_NVCC_THREADS` defaults to `2` on multi-arch builds (`-DVX_NVCC_THREADS=N` to override) to keep peak `ptxas` memory bounded (measured on 8 CPU cores with CUDA 12.9 / GCC 13.3: ~92 min wall time, 6.6 GiB peak RSS, 682 MB `vx` binary):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
# Optional install (installs binaries to <prefix>/bin and assets/scripts to <prefix>/share/cudaxceed)
cmake --install build --prefix /opt/cudaxceed
```

Built executables: **`vx`** (unified CLI, chat, planner, simulator, and HTTP server), **`vx-serve`** (standalone HTTP/CLI server binary), and standalone subsystem drivers **`vx-spec`**, **`vx-tier`**, and **`vx-prefill`**. Pass `-DVX_WERROR=ON` to enforce zero C++ compiler warnings (`-Werror` / `/WX`), or `-DCX_ENABLE_DFLASH2=OFF` to build without the optional DFlash2/DMTP plugin.

#### 4. Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)
To run unit tests (`ctest`, `9/9` including `vx-bench-mock` and `vx-mtp-fetch-offline`), the deterministic policy simulator (`vx sim`), GGUF inspection (`vx inspect`), hypothetical memory planning (`vx plan --cards ...`), or mock-backend HTTP server tests (`vx serve --backend mock`, `vx bench --backend mock`) without an NVIDIA GPU or CUDA Toolkit:

```bash
cmake -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

#### 5. Windows 10 Build (VS 2022 MSVC 19.44 + CUDA 12.9 / 13.0 / 13.5 + Ninja)
Open an **x64 Native Tools Command Prompt for VS** (or initialize `vcvars64.bat`) and run:

```powershell
cmake -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build-win -j
ctest --test-dir build-win --output-on-failure
```

---

### CLI Command Reference

| Command | Description & Self-Contained Example |
| :--- | :--- |
| **`vx probe`** | Probes GPUs, VRAM, WDDM/TCC driver model, NUMA/CPU topology, host RAM bandwidth curve, PCIe H2D/D2H & GPU HBM bandwidth, and P2P/NVLink/PLX topology.<br>`./build/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]` |
| **`vx plan`** | Computes the 3-tier memory ledger (`V` / `VR` / `VRS`), expert residency, hit rate $h(f)$, and startup notice for installed hardware (`--notice`) or a hypothetical setup (`--cards`, `--ram`).<br>`./build/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8] [--notice]`<br>`./build/vx plan <model.gguf> --cards 32,16 --ram 64 --ctx 8192` |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite across single/multi-GPU, asymmetric, narrow-link, and UMA configurations (supported in both CUDA and `-DVX_CUDA=OFF` host builds).<br>`./build/vx sim` |
| **`vx chat`** | Interactive terminal chat—directly on the GPU(s) (defaults to 1 slot to maximize expert cache) or attached to a `vx serve` daemon.<br>`./build/vx chat <model.gguf> [--drafter qwen38fn_mtp.vxd] [--stages auto] [--max-tokens 1024] [--no-think]`<br>`./build/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | Starts the OpenAI & Ollama-compatible HTTP server (`< 7 GB -> 1×4096`, `7..13 GB -> 2×4096`, `>= 13 GB -> up to 8×8192` by default).<br>`./build/vx serve <model.gguf> [--drafter qwen38fn_mtp.vxd] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--cors-allow-origin http://localhost:3000] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | Runs multi-request serving benchmarks (`relax` `R=0.30, prose=0.10` default-on in unshaped greedy `default` mode; pass `--no-relax` or `--relax 0` for lossless greedy, or `--backend mock` for GPU-free scheduler tests) from a JSON prompt list (`[{"id":"p1","kind":"en","p":"Hello"}]`; `"prompt"` is also accepted).<br>`./build/vx bench <model.gguf> [--drafter qwen38fn_mtp.vxd] --set prompts.json [--n 1,2,4] [--max-tokens 128] [--out results.json]` |
| **`vx run`** | Low-level token-ID file runner (`space/newline-separated int32 token IDs`), CPU FP32 KL verification (`--kl-ref`), and batch-invariance check.<br>`./build/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--timing] [--check-invariance]` |
| **`vx gpu-kcheck`** | Verifies dequantization, 4 runtime KV modes, multi-step GDN, router synchronization, and GEMV accuracy against CPU FP32/FP64 references.<br>`./build/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`**<br>**`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates.<br>`./build/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)`<br>`./build/vx stage-trial <model.gguf> --cards 0,1 --prompts p1.tok --bench 32` |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern (`GDN` vs. `QSA`), and byte breakdown.<br>`./build/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel <id>`).<br>`./build/vx ctl status [--url http://127.0.0.1:8080]` |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`) from Hugging Face (`scripts/vx_mtp_fetch.py`, Python 3.8+, pinned `de4b8e4d` SHA-256 verified, interactive `[y/N]` prompt unless `--yes`), ready for `vx-spec convert`.<br>`./build/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

---

### Runtime Tuning Flags & Environment Variables

#### Key CLI Flags
- **`--stages auto`** *(or `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`)*:
  Automatically plans single-GPU offloading, full-VRAM `TP+EP` (default-ON on `K ∈ {2,4,8}` NVLink `>= 50 GB/s` and `K ∈ {2,4}` homogeneous Pure-PCIe `>= 6 GB/s` with full MTP, S4 chunked prefill, and multi-slot serving), headroom-aware `PP` (with automatic strict-IOMMU host staging for non-NVLink links and largest-VRAM terminal placement for asymmetric VRAM), generalized multi-group `Hybrid` (`StageGroup` chains with explicit `--split 27@2+2` / `24@4+4` / `10,29@1+2+2` override and full Tensor Core S4 prefill), or NVLink-island-preserving `DP × PP` replicas.
- **`--kv f16|k32|f32|i8|auto`**:
  Selects runtime KV cache precision in a single binary (`f16`: default in `default`/`reproducible`; `k32`: opt-in FP32 K + FP16 V; `f32`: lossless FP32 K/V, enforced in `--mode exact`; `i8`: opt-in INT8 KV cache requiring **both** `--mode default` and explicit `--opt-in kv_int8` — passing `--kv i8` alone is rejected).
- **`--api-key <key>`** & **`--cors-allow-origin <origin>`**:
  Configures Bearer/API-key authentication (required when `--host` is non-loopback, and authorizes non-loopback `Host` headers behind Docker/reverse proxies) and CORS `Access-Control-Allow-Origin` headers for browser clients.
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**:
  Caps the host pinned RAM pool or GPU VRAM cache for routed MoE experts (`-1` = automatic sizing).
- **`--max-context <tokens>`** *(or `--ctx <tokens>`)*:
  Sets per-slot maximum context length (`VX_AUTO_MAX_CONTEXT=1` clamps automatically to fit smaller VRAM).
- **`--track-opt s3:auto_policy=2`** *(and `s3:` options)*:
  Controls offloading policy (`s3:cpus=0-7;policy=waterfill;pf_slots=1;cross_node=0`).
- **`--no-relax`**, **`--disable <name>`**, & **`--opt-in <feature>`**:
  Opts out of default-on greedy relaxed acceptance (`--no-relax`, `--relax 0`, `--disable relax`, `VX_DEFAULT_RELAX=0`, or per-request `"vx_relax": 0`), disables specific kernel/lossy entries (e.g., `--disable tail-depth-r6`, `--disable cpu-act-q8`), or opts into OFF-by-default lossy features in `--mode default` (`Lossy::OptIn`: `--opt-in kv_int8`, `--opt-in kv_k32`, `--opt-in gdn-fp16`, `--opt-in tail-vram`, `--opt-in pf_hi`; `--opt-in relax` lifts the `0.30` per-request `"vx_relax"` floor).

#### Key Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| **`VX_DEFAULT_RELAX`** | `1` | `0` disables default-on greedy `relax` (`--no-relax`); non-zero keeps default-on greedy `relax` (`R=0.30, prose=0.10`) in unshaped greedy `default` mode. Use `--relax <R>` or per-request `"vx_relax"` to set a custom threshold `R`. |
| **`VX_L1_PW`** | `auto` (`-1`: `1` on `PP-2+` / multi-group `Hybrid`) | Multi-GPU **L1 Pipeline Wavefront** mode (`0` = serialized stages, `1` = overlapped wavefront across stages, `2` = overlap verification diagnostic that forces rollback on every window, `3` = non-overlapping host-comparison diagnostic). |
| **`VX_PP_LANES`** | `1` *(auto-probed in `default`)* | Async **2-lane `PP` concurrent serving** (`1` = overlap `Stage 0..N-2` and drafter behind `Stage N-1` for `N >= 2` requests on multi-stage `PP` in `--mode default` with automatic 1L/2L contention probing; `0` = disable; automatically OFF in `--mode reproducible` / `--mode exact`). |
| **`VX_AUTO_TP_EP`** | `1` | Enables zero-flag automatic `TP+EP`, multi-island `Dual TP+EP`, and clique-aware `Hybrid` selection under `--stages auto --parallel auto` for full-VRAM NVLink (`K ∈ {2,4,8}`) and Pure-PCIe (`K ∈ {2,4}`, `>= 6 GB/s`) topologies (`0` = stay on `PP`). |
| **`VX_TP_HOST_FP16`** | `0` | Pure-PCIe Host-L3 AllReduce wire precision (`0` = lossless FP32 default; `2` = FP16 D2H/FP32 H2D; `1` = Full FP16 wire reaching ~86–90% of NVLink throughput on shared Gen3 x16 switches). |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Optional explicit path to `libcublas.so.12` / `libcublas.so.13` (Linux) or `cublas64_12.dll` / `cublas64_13.dll` (Windows); otherwise resolved via dynamic loader search path (`LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache` on Linux, DLL search path on Windows), `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT`, and on Linux `/usr/local/cuda/lib64` and the `dladdr(&cudaGetDevice)` directory (executable directory under static `cudart`, or `libcudart` directory if dynamically linked). |
| **`VX_PIPE_ALLVRAM_CHAIN3`** | `1` | Keeps 3-token chain speculation on high-residency (`fv >= 0.85`) multi-GPU pipelines (`0` = disable). |
| **`VX_PF_SHORT_MAX`** | *(auto: `32..256` RAM offload, `32` SSD tier, `256` all-VRAM `ws_lend`/`pos>0`)* | Maximum prompt token length routed as a `CertainChain` on the decode graph in non-reproducible `--mode default` before switching to S4 chunked prefill. Bypassed in `--mode reproducible` / `--mode exact` whenever S4 is available. When `VX_PF_SHORT_MAX` is unset in non-reproducible `--mode default`: non-SSD RAM offloading auto-calibrates in `32..256` from the S4 vs. decode-window miss crossover; SSD-tier (`ssd_only > 0.01`) defaults to `32`; all-VRAM `TP+EP`/`Hybrid` uses `VX_PF_TPEP_SHORT_MAX` (default `256`); all-VRAM single-GPU/`PP` uses S4 at `pos == 0` without `ws_lend` (or up to `256` when `ws_lend` is active or `pos > 0`). (`VX_AUTO_PF_SHORT_CAP=0` applies only when `pf_short_max` is unset in direct `SpecEngine` / `vx-spec` runs — use `VX_PF_SHORT_MAX=32` in `vx serve`.) Scheduler short-first preemption stays capped at `<= 64` tokens. |
| **`VX_PF_F32_TC`** | `0` | Experimental `Unverified` 22-bit Tensor Core prefill/multi-row GEMM for `F32` 2D weights (`1` requires `default` mode with `--verify`; off in `exact` / `reproducible`). |
| **`VX_S3`** | *(empty)* | Environment equivalent of `--track-opt s3:...` (e.g., `VX_S3="auto_policy=2;cpus=0-7"`). |
| **`VX_S3_CROSS_NUMA`** | `0` | Keeps CPU workers on the GPU's primary local NUMA node by default (`1` = expand across sibling nodes on the same CPU socket). |
| **`VX_CPU_ISA`** | `auto` (`avx2` on x86-64) | Host CPU expert kernel ISA for both FP32 and INT8 CPU lanes (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512` on supported hosts). |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(auto-detect)* | Default paths to the `.vxd` MTP drafter file, expert popularity profile, or relocated `assets/` directory (`qwen38fn_popularity.txt` & `qwen38fn_vocab64k_ids.txt`). |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** | *(unset)* | Path to optional DFlash2 or DMTP model directory (DMTP auto-detected via `mtp_prefix_conditioner`), 64K vocab file, and auxiliary GPU device index for `4+1` hybrid decoding (Linux, when built with `CX_ENABLE_DFLASH2=ON`). |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | Captures 5-layer (`L5/15/25/35/45`) DFlash2/DMTP context taps directly during Tensor-Core S4 chunked prefill (`0` = fall back to `CertainChain` prefill; `12K` TTFT `4.46×` faster). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` | Minimum per-request draft budget for `N > 1` multi-slot batched DMTP; automatically falls back to Native MTP with zero D2H/ingest overhead when `cap < 4` (e.g., `N >= 4`). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` / `0.40` | Native MTP `T1` confidence gate below which DMTP defers to sequential MTP passes (`VX_DMTP_FULL=1` emits full `B-2` block; `VX_DMTP_P2P=1`, `VX_DMTP_EARLY_KICK=1`, `VX_DMTP_BUCKET_COST=1` default ON). |
| **`VX_POP_AUTOCACHE`** | `0` | Default `0` (OFF). When set to `1`, synchronously saves a 30-day EWMA observed-routing popularity cache under `VX_PROBE_CACHE_DIR` on clean shutdown (no background thread; when `--popularity` is omitted, subsequent runs adapt initial expert placement). |
| **`VX_KV_DTYPE`** | *(unset)* (`f16`; `f32` in `exact`) | Runtime KV cache precision (`f16`, `k32`, `f32`, `i8`, or `auto`; `i8` requires `--mode default` and `--opt-in kv_int8`, and lossy values are rejected in `--mode exact`). |
| **`VX_ALLOW_CROSS_ARCH_EXACT`** | `0` | **Unverified**: Set `1` to allow `--mode exact` to start on GPU architectures other than `sm_70` by inheriting `sm_70` `Exact` verdicts without per-architecture reference verification (prefer `--mode reproducible` on non-`sm_70` GPUs). |
| **`VX_GDN_STATE_FP16`** | `0` | Opt-in IEEE `fp16` compression for scratch, snapshot, and radix-cached GDN recurrent states: enable via `--opt-in gdn-fp16` in non-reproducible `default` mode (`1` requires `--opt-in gdn-fp16` and is rejected standalone; `0` forces off). |
| **`VX_SERVE_MULTI_SPEC`** | `0` | Set `1` to opt into `<= 1` draft node for `5..8` concurrent single-lane decoders when non-tier `residency >= 0.80` (or `3..4` decoders per lane / `5..8` total on 2-lane `PP` offloading when `residency >= 0.80` and `rows >= 8`; `residency < 0.45` stays `0` for `>= 3` decoders; `VX_SCHED_MULTI_MODE=0` disables only scheduler-side fair-share capping). |
| **`VX_AUTO_KV_BUDGET`** | `1` | Sizes default serving slots and context length using the attention HBM + offloading slope solver (`0` = static tier defaults). |
| **`VX_STARTUP_TRIAL`** | `auto` | Loads cached iso-quality startup trial winners if present; set to `1` to run a 12-window (4 warmup + 8 measured) live micro-trial at startup (`0` = disable). |
| **`VX_ONLINE_REPLAN`** | `1` | Re-calibrates offloading bandwidth/split estimates at window boundaries when sustained EWMA window drift exceeds **`20%`** (`0` = disable; off in `reproducible` / `exact`). |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | Enables 64-token reference-counted physical KV pages and Copy-on-Write radix prefix caching (`0` = disable). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | Interleaves incoming long-prompt prefill chunks with active decode requests (`0` = disable). |
| **`VX_PF_GCH6`** | `1` | Enables chunked Tensor Core GDN recurrent prefill (`pf_gdn_gch6` on `sm_70+`, `< 44 KB` `pf_gdn_gch_compact` on `sm_61`/`sm_75`; `0` = sequential loop). |
| **`VX_L2_PERSIST`** | `0` | Opt-in (`1`) L2 cache persistence window for hot dense weights on `sm_80+` GPUs supporting L2 persistence (`persistingL2CacheMaxSize > 0`). |
| **`VX_UMA_ZEROCOPY`** | `auto` | Enables mapped host memory (`cudaHostRegisterMapped`) on integrated UMA CUDA devices (`0` = disable, `1` = force). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Prefetches GGUF shards (`MADV_SEQUENTIAL` / `POSIX_FADV_WILLNEED` on Linux, `FILE_FLAG_SEQUENTIAL_SCAN` on Windows) and copies initial weights in parallel across allowed NUMA CPU threads (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware/CPU-affinity probe and autotune caches (`$XDG_CACHE_HOME/voltaxceed` or `~/.cache/voltaxceed` on Linux; `%LOCALAPPDATA%\voltaxceed` on Windows). |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Caps visible per-card VRAM (e.g., `12` or `16,32`) or overrides planner PCIe link speed (GB/s) for testing. |

> **Stability Note on Internal `VX_*` Knobs**: The CLI flags and `VX_*` environment variables documented in the tables above form the supported public configuration surface. Additional undocumented `VX_*` diagnostic, micro-benchmark, or kernel-experimentation variables in the source tree are internal development knobs whose names, defaults, and behavior may change or be removed without notice (and internal fault-injection hooks are compiled out unless built with `-DVX_ENABLE_TEST_HOOKS=ON`).

---

### License

MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full license text and third-party attributions.

---
---

<a id="한국어"></a>

## 한국어

**CUDAXceed**는 다른 추론 프레임워크 위에 올리지 않고 C++20과 CUDA로 처음부터 작성한 독립형 **3계층(`VRAM <-> RAM <-> SSD`) 오프로딩 LLM 추론 엔진**(및 **VoltaXceed** 등 아키텍처별 최적화 포크의 포터블 CUDA 업스트림 기반)으로, 단일 또는 다중 GPU, 고정(pinned) 시스템 RAM, NVMe/SATA SSD 환경에서 **Qwen3.8-Flash-Next**(`general.architecture == "qwen4exp"`)를 1.5~16 bpw 전 비트폭 대역으로 구동합니다.

NVIDIA Volta(`sm_70`)에서의 목표-SASS 최적화 및 종단간 품질 관문 실측, NVIDIA Blackwell(`sm_120a`) 및 Ampere(`sm_86`)에서의 실기 구동 검증, 그리고 Pascal(`sm_61`)부터 Blackwell(`sm_100a`, `sm_120a`, `sm_121a`)까지 11개 네이티브 SASS 및 PTX 컴파일 타깃을 갖추고 있으며, 기동 시 GPU·PCIe/NVLink/PLX 링크·NUMA RAM 대역폭·저장장치를 직접 측정해 메모리 예산과 작업 분배를 자동으로 계산합니다.

📖 **[아키텍처 상세 가이드 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)** · 🔀 **[아키텍처 포크 가이드 (docs/ARCH_FORK_GUIDE.md)](docs/ARCH_FORK_GUIDE.md)** · 📋 **[변경 이력 (CHANGELOG.md)](CHANGELOG.md)** · 🤝 **[기여 및 하드웨어 튜닝 가이드 (CONTRIBUTING.md)](CONTRIBUTING.md)** · 📜 **[오픈소스 고지 (THIRD_PARTY_NOTICES.md)](THIRD_PARTY_NOTICES.md)**

---

### 하드웨어 검증 및 지원 현황 표

| 검증 단계 | 아키텍처 및 플랫폼 | 실측·실행 / 대상 하드웨어 | 검증 범위 및 세부 내용 |
| :--- | :--- | :--- | :--- |
| **1. 실측 및 품질 검증 완료 (Measured)** | **Volta (`sm_70`)** / **Linux `x86_64` (`AVX2`)**, CUDA 12.8/12.9 *(CUDA 13+에서 `sm_70` 제거)* | Tesla V100-SXM2-16GB & V100-PCIe-32GB (`1×`/`2×` `VR`/`VRS` 오프로딩; `4×` NVLink 2.0 `TP+EP` 및 `Dual TP-2 -> TP-2`; `4×` 순수 PCIe 단일 스위치·Cross-NUMA `SYS` `TP+EP` Host-L3; `3×` 비-NVLink `16+16+32 GB` 엄격 `AMD-Vi` IOMMU `PP-3`; `5×`/`6×` `1–2 PIX x8 + 4 NVLink 2.0` `Hybrid 1PP+TP-4` 및 `2.96–16.00 bpw` 전 비트폭 실측) | **목표-SASS 최적화, 참조 KL·과제 품질 관문, 다중 토폴로지 루프라인 실기 검증 완료**: `mma.sync.aligned.m8n8k4` 텐서 코어 SASS, `--mode exact`($\text{KL} \le 0.001$)·`default`·`reproducible` 관문, 3계층 오프로딩(`1.5–16 bpw`, 인라인 AVX2 `Q4_K`/`Q5_K`/`Q6_K` 및 `BF16` 포함), `4K..64K` S4 청크 프리필(단일·`PP`·`TP+EP` 및 멀티-그룹 `Hybrid` `StageGroup`), 무플래그 `--stages auto` `TP+EP`(NVLink·순수 PCIe Host-L3)/`PP`/`Hybrid`, True-NUMA 고정 메모리 할당기, 엄격 IOMMU 호스트 스테이징, 다중 요청 OpenAI/Ollama HTTP 서빙(`SSE`, `json_object`, `N=1..8`, `PP`/`TP+EP`/`Hybrid` CoW Radix Prefix Cache, 중간 중단 복구) 실기 검증. |
| **2. 실기 구동 및 호환 검증 (Executed)** | **Blackwell (`sm_120a`)** & **Ampere (`sm_86`)** / **Windows 10 `x86_64` (`AVX2`)** | GeForce RTX 5050 8 GB (`sm_120a`) & GeForce RTX 3060 12 GB (`sm_86`) — Windows 10 Pro 22H2 (빌드 19045, MSVC 19.44; CUDA 12.9.86, 13.0.3, 13.5.0) *(그 외 RTX 50 / RTX 30 제품군은 동일한 `sm_120a` / `sm_86` SASS 공유)* | **실기 구동 및 정확성 검증**: **CUDA 12.9.86**에서 RTX 5050 `sm_120a` 종단간 검증(`vx gpu-kcheck` 112/112 + `IQ3_XXS` / `Q8_0` 3계층 SSD `vx serve`) 및 RTX 3060 `sm_86` `vx gpu-kcheck` 110/110 확인; **CUDA 13.5.0**(`sm_75+`)에서 Windows 10 빌드 및 `vx gpu-kcheck` 확인(`RTX 3060` `sm_86` 110/110, `RTX 5050` `sm_120a` 112/112) 및 **CUDA 13.0.3**에서 `RTX 5050` `sm_120a` 112/112 확인(서빙 및 Linux+CUDA 13은 미검증). `mma.sync.aligned.m16n8k16` 다중 행 디코드 GEMV(`dense_tc2_16816.cuh`, 15형식 컴파일 및 kcheck 실행(양자화 13종 + BF16/F16), 출력 대조 후 콜드-L2 5회 중앙값·`10%` 마진 자동 튜닝), 5세대 `m16n8k64.block_scale` FP4(`MXFP4`/`NVFP4`) MMA(`sm_120a`), `mma.m16n8k32.s32.s8` INT8 텐서 코어 `hc3` 전문가, GDN 청크 텐서 코어 프리필(`pf_gdn_gch6`), 128K 분할 선택 QSA, 32형식 프리필 GEMM 구동 확인. |
| **3. 컴파일 전용 타깃 (Compile-Only)** | **Pascal (`sm_61`)**, **Turing (`sm_75`)**, **Ampere (`sm_80`, `sm_87`)**, **Ada (`sm_89`)**, **Hopper (`sm_90a`, `compute_90`)**, **Blackwell 데이터센터 & SoC (`sm_100a`, `sm_121a`, `compute_120`)**; **`AVX-512` / `AVX-VNNI` (`x86_64`)**, **`ARM64 NEON` (`aarch64` 빌드 타깃 전용)** | Tesla P40 (24 GB), GTX 1080 Ti, Tesla T4 (16 GB), A100 (40/80 GB), CMP 170HX (8 GB), RTX 40 시리즈, H100/H200, B200 (`sm_100a`), DGX Spark GB10 (`sm_121a`), Jetson Orin (`sm_87`, CUDA 12.9 크로스/JetPack 툴체인 필요) | **CUDA 타깃(`sm_61`..`sm_121a`) 및 옵트인 `AVX-512`/`AVX-VNNI`(`VX_CPU_ISA=avx512\|avx512vnni\|avxvnni`)는 `x86_64` 통합 바이너리(`-DVX_WERROR=ON`)에 컴파일되며, `ARM64 NEON`(`+dotprod+i8mm`)은 `aarch64`(`VX_ARM64`) 타깃 빌드 시 컴파일되고, 계획기·계약 불변성은 `ctest`(`9/9`)와 `vx sim`으로 검증(실기 미실행)**: `sm_61` 3-limb `__dp4a` GEMV + 3-limb `pf_gemm_hilo`(`2-limb` `pf_gemm_hi`), `sm_61`/`sm_75` `< 44 KB` `pf_gdn_gch_compact`, `sm_75+` 텐서 코어 디코드/프리필 GEMM, `K = 8`(`DGX-1`) `TP+EP`, 8장 `Dual TP-4 -> TP-4` 및 `K > 48` `DP×PP`, `libcufile.so` GDS, Windows 11 `IoRing`, 통합 메모리 `UMA` 제로카피 포함. 실기 테스트 기여를 환영합니다([CONTRIBUTING.md](CONTRIBUTING.md)). |

---

### 빠른 시작(Quickstart), 요구 사항 및 한계

#### 1. 지원 모델 및 3계층 메모리 체제
- **지원 모델 아키텍처**: **Qwen3.8-Flash-Next** GGUF v2/v3 샤드 전용(`general.architecture == "qwen4exp"`만 적재하며, 다른 GGUF 모델은 명확한 오류 메시지와 함께 거부합니다). 일반적인 3~4 bpw 양자화(`NL3-CNY256`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) 기준 GPU 매핑 가중치는 **약 46.5~71 GB**(라우팅 전문가 약 42~64 GB + 밀집/어텐션/공유 텐서)이며, RAM/SSD 상주 레이어별 임베딩(`PLE`) **28.8 GB**를 포함해 디스크 전체 샤드 크기는 **약 75~100 GB**입니다.
- **3계층 실행 체제**:
  - **`V` (전량 VRAM 상주)**: 단일 또는 다중 카드 합산 가용 VRAM `>= 58~68 GB`(예: 80 GB급 이상 단일 카드 또는 다중 카드 `TP+EP` / `PP-2+`; 16/32 GB 단일 카드는 `VR` / `VRS`로 구동).
  - **`VR` (VRAM + 고정 호스트 RAM)**: 예: 16~32 GB GPU + 시스템 RAM `>= 64 GB` (`cudaHostRegister`로 전문가를 고정하며, WSL2 등 페이지 잠금 제한 환경에서는 256 MB 청크 단위 `cudaHostAlloc`으로 자동 폴백).
  - **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: 예: 8~12 GB GPU + 16~32 GB 시스템 RAM + 3~4 bpw GGUF 샤드(PLE 포함)가 놓인 NVMe/SATA SSD(`>= 80~105 GB`). 회전식 HDD에서의 실시간 오프로딩은 기본적으로 차단됩니다(`--allow-hdd`로 우회 가능).
- **기본 서빙 슬롯 × 문맥 길이**: 가용 VRAM 등급에 따라 자동 산정됩니다(`< 7 GB -> 1 × 4096`, `7..13 GB -> 2 × 4096`, `>= 13 GB -> KV/오프로딩 기울기 솔버에 따라 최대 8 × 8192`; `--slots` 및 `--ctx`로 재정의 가능).
- **기본 동봉 자산(`assets/`) 및 바이너리 이동**:
  - `assets/qwen38fn_popularity.txt`(전체 `48 × 512 = 24,576`개 라우팅 전문가 중 비영(non-zero) 빈도 `24,560`행 기록, 미관측 `16`개 전문가는 균등 바닥 가중치 적용; 다국어 산문·코드·수학·추론 프롬프트 Qwen3.8-Flash-Next 라우팅 추적에서 추출)와 `assets/qwen38fn_vocab64k_ids.txt`(Qwen3.8-Flash-Next 248,320 어휘 중 코퍼스 빈도 상위 `65,536`개 토큰 ID 목록, `.vxd` MTP 헤드 축소 투영용)가 저장소에 동봉되어 빌드 폴더 및 `cmake --install` 설치 경로(`share/cudaxceed/assets/`, `share/voltaxceed/assets/` 폴백 포함)에서 자동 인식됩니다. 실행 파일만 단독 이동할 때는 `VX_ASSETS_DIR`로 자산 폴더를 지정하세요.
  - `.vxd` 드래프터 탐색 순서: `--drafter <file.vxd>`, `VX_DRAFTER`, 그리고 모델 폴더의 `mtp.vxd`, `qwen38fn_mtp.vxd`, `qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd`를 순서대로 확인합니다.

#### 2. 선택적 2단계 투기적 MTP 드래프터 생성 (`qwen38fn_mtp.vxd`)
드래프터 없이도 목표 모델 단독 디코드로 즉시 실행되며, 1레이어 다중 토큰 예측(MTP) 드래프터(원본 BF16 약 5.21 GB 다운로드 $\rightarrow$ 양자화 `.vxd` 변환; **Python 3.8+** 필요, 31개 텐서 모두 고정 `de4b8e4d` SHA-256 해시 대조 검증, `--yes` 미지정 시 대화형 `[y/N]` 확인)를 함께 쓰면 단일·저동시성 생성 속도가 크게 향상됩니다:

```bash
# 1. Hugging Face에서 31개 BF16 MTP 드래프터 텐서 다운로드 (고정 SHA-256 검증, 이어받기 지원; --yes로 확인 생략)
./build/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]

# 2. 보유한 Qwen3.8-Flash-Next GGUF 모델에 맞춰 양자화 .vxd 드래프터 파일 생성
./build/vx-spec convert --mtp ./mtp_raw --model /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --out qwen38fn_mtp.vxd
```

#### 3. 대화형 CLI 또는 HTTP 서버 실행
```bash
# 하드웨어 탐색 결과 및 3계층 메모리 배치 계획 확인
./build/vx probe
./build/vx plan /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --notice

# 터미널 대화형 채팅 (직접 GPU 실행 시 전문가 캐시 확보를 위해 기본 1슬롯 사용)
./build/vx chat /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --drafter qwen38fn_mtp.vxd

# OpenAI 및 Ollama 호환 HTTP 서버 기동 (기본 127.0.0.1:8080)
./build/vx serve /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf --drafter qwen38fn_mtp.vxd --host 127.0.0.1 --port 8080
```

#### 4. 플랫폼 지원 범위 및 현재 한계
- **Linux (`x86_64 AVX2`)**가 주 최적화 및 성능 기준 플랫폼입니다.
- **Windows 10 (`x86_64`, MSVC 19.44 + CUDA 12.9 또는 CUDA 13.0 / 13.5)**은 경고 0건(`/W4`) 코드 이식성과 Windows 10 Pro(빌드 19045, MSVC 19.44) 실기 검증이 완료되어 있습니다: **CUDA 12.9.86**은 종단간 검증(`vx serve` + RTX 5050 `sm_120a` `vx gpu-kcheck` 112/112, RTX 3060 `sm_86` `vx gpu-kcheck` 110/110)을 통과했으며, **CUDA 13.5.0**(`sm_75+`)은 `RTX 3060` `sm_86`(110/110) 및 `RTX 5050` `sm_120a`(112/112)에서, **CUDA 13.0.3**은 `RTX 5050` `sm_120a`(112/112)에서 빌드 및 `vx gpu-kcheck`를 통과했습니다(CUDA 13 서빙은 미검증). UTF-8 콘솔 출력·인자 처리, 공유 메모리 스와핑 위험을 줄이는 WDDM 프로세스 VRAM 상한(`wddm_proc_cap_bytes`), 기본 NTFS Standby-List 버퍼드 SSD 티어링을 포함합니다(Windows 10/11 기본 I/O 백엔드는 비동기 IOCP 오버랩드 `ReadFile`이며, Windows 11 `CreateIoRing`은 `VX_WIN_IORING=1` 옵트인이고 IOCP 불가 시에만 동기 폴백하며, 비버퍼 `FILE_FLAG_NO_BUFFERING`은 `VX_WIN_DIRECT_COLD=1` / `VX_WIN_DIRECT_FILL=1` 옵트인; 커널·NUMA 심층 속도 최적화는 Linux 우선).
- **다중 GPU (`TP+EP` / `PP` / `Hybrid`)**: 단일 GPU(`1×16/32 GB`), `2×` 오프로딩 `PP-2`/`TP-2`, `3×` 비-NVLink 비대칭 `16+16+32 GB` 엄격 IOMMU `PP-3` 및 `3×` NVLink `PP-3`, `4×` NVLink 2.0 `TP+EP` · `Dual TP-2 -> TP-2`, `4×` 순수 PCIe(단일 스위치·Cross-NUMA `SYS`) `TP+EP`, `5×` `Hybrid 1PP+TP-4` / `PP-5`, `6×` `PP-6`(MTP, `4K..64K` S4 청크 프리필, `N=1..8` 동시 HTTP 서빙 포함) 전 구간이 무플래그 `--stages auto`로 Volta(`sm_70`) 실기 검증되었습니다. `K = 8`(`DGX-1`), 8장 `Dual TP-4 -> TP-4`, `K > 48` `DP × PP`는 시뮬레이션(`ctest` `vx-plan-fixture`) 검증 완료 상태이며, Volta(`sm_70`)는 NVIDIA가 CUDA 13+에서 `sm_70`을 제거했으므로 CUDA 12.8/12.9가 필요합니다.
- **HTTP 루프백 보안 정책 (`403` / `415`)**: `--api-key` 없이 `127.0.0.1`로 기동하면 DNS 리바인딩 및 CSRF 방지를 위해 비루프백 `Host` 헤더(`host.docker.internal`, 리버스 프록시 등 $\rightarrow$ `403`), 브라우저 `Origin` 헤더(`403`), JSON이 아닌 `POST` `Content-Type`(`415`)을 거부합니다. Docker 컨테이너(Open WebUI 등)나 리버스 프록시 뒤에서 연결할 때는 비루프백 `Host` 헤더를 허용하는 `--api-key <비밀키>`(또는 `VX_API_KEY`)를 지정하고, 웹 브라우저 클라이언트는 `--cors-allow-origin <오리진>`(예: `http://localhost:3000`; 브라우저 `Origin`/CORS 전용이며 `Host` 검사는 해제하지 않음)을 함께 지정하세요.

---

### 정밀도 모드 및 기본 활성 손실형 최적화 안내

CUDAXceed는 수치 정밀도를 세 가지 모드(`--mode default|reproducible|exact`)로 명확히 구분하며, 기동 배너(`vx plan --notice`, `vx serve`, `vx chat`)에 활성화된 모든 손실형 최적화를 표시합니다:

- **`--mode default` *(기본값 — 품질 관문을 통과한 손실형 가속 포함)***:
  - `sm_70`에서 CPU FP32 참조 대비 교사 강제(TF) KL 및 과제 품질 관문을 통과한 아래 손실형 근사를 기본으로 켭니다(약 6,400개 위치 실측 기준; `--mode exact` 기준선은 $\text{KL} \le 0.001$):
    - `FP16` KV 캐시(`KL = 0.00678`), `pf_gdn_gch` 청크 FP16-상태 GDN 프리필 순환(FP32 오버플로 폴백 포함, `KL = 0.01233`), `hc_q8` INT8 Hyper-Connection 상태 혼합(`KL = 0.0266`), `h6_combine_u` 융합 MoE 결합 및 Hyper-Connection 디코더($R = 1..8$ 구간 `KL = 0.00043..0.00067`), `IQ2_*`/`IQ3_*`/`NL3`의 `hc3` INT8 활성값 그룹화 전문가 커널(`KL = 0.0436`; `Q8_0`용 `VX_HC3_Q8=1` 및 `IQ4_XS`/`Q4_K`용 `VX_HC3_IQ4_Q4K=1`은 기본 OFF).
    - 오프로딩(`fv < 0.98`) 시 비상주 차가운 전문가 창 꼬리 생략 `q2_r7`(`KL = 0.0556`; 전량 VRAM 상주 시 자동 OFF).
    - `<= 20 GiB` 카드·SSD 티어·좁은 링크(`<= 4.5 GB/s`) AVX2 오프로딩 시 `IQ` 계열 전문가 `cpu-act-q8` 호스트 INT8 활성값(`KL = 0.0164`; `Q8_0`/`IQ4_NL` gate-up은 비-재현 `--mode default`에서 `--opt-in cpu-act-q8`과 `VX_CPU_Q8_B32=1`을 함께 지정하지 않으면 FP32 유지).
    - 비티어 `13..20 GiB` 카드(`0.15 <= fv < 0.38`)에 한정한 `s3_tail_depth_r6` 트리 깊이 미스 생략(`KL = 0.0740`).
    - 3계층 `VRS` 티어(`fv_tier < 0.45` 및 `ssd_only <= 0.60`)의 `q2_live_r7` SSD 수요 읽기 꼬리 생략(`KL = 0.0459`).
  - **단문 프리필 `CertainChain` 라우팅**:
    - 비-재현 `--mode default`에서만 활성화됩니다(`--mode reproducible` / `--mode exact`에서는 S4 가용 시 S4 직행). `VX_PF_SHORT_MAX` 이하 프롬프트(비-SSD RAM 오프로딩은 S4 대 디코드 창 미스 교차점으로부터 `32..256` 자동 보정, SSD 티어 `ssd_only > 0.01`은 기본 `32`, 전량 VRAM `TP+EP`/`Hybrid`는 `VX_PF_TPEP_SHORT_MAX` 기본 `256`, 전량 VRAM 단일 GPU/`PP`는 `ws_lend` 없는 `pos == 0`에서 S4 직행 또는 `ws_lend` 활성/`pos > 0` 시 최대 `256`)는 S4 청크 프리필과 비트 단위로 일치하는 대신 활성화된 기본 디코드 경로 근사를 적용한 디코드 그래프의 확정 사슬(`CertainChain`)로 실행되며, 스케줄러의 단문 우선 선점은 `<= 64` 토큰 이하로 유지됩니다.
  - **투기적 검증 기본값 및 다중 요청 깊이 규칙**:
    - `vx serve`, `vx chat`, `vx bench`, `vx-spec` 전 진입점에서 `Mode::Default` 비제약 그리디 디코딩(`temperature = 0`, 출력 문법 미강제) 시 품질 관문을 통과한 완화 그리디 수락(`relax`, `R=0.30, prose=0.10`)이 **기본 활성(`Lossy::DefaultOn`)**으로 동작합니다(단, 팔 간 순수 비교용 `vx-spec bench --arms|--arm|--verify`에서는 `--relax` 명시 전까지 기본 OFF). `temperature > 0` 샘플링, **출력 문법이 강제될 때**(`json_schema`, `json_object`, 명시적 GBNF 문법, 강제 `tool_choice` — 반면 문법 없는 `tool_choice: "auto"`는 비제약 그리디 유지), 또는 `--mode exact` / `--mode reproducible` / `--reproducible`에서는 자동으로 꺼집니다. 무손실 그리디 검증은 `--no-relax`, `--relax 0`, `--disable relax`, `VX_DEFAULT_RELAX=0`, 또는 요청별 `"vx_relax": 0`으로 전환합니다. 요청별 비영 `"vx_relax"` 값은 기본적으로 `[0.30, 1.0]` 범위여야 하며(`0.30` 미만은 요청별 `0.30` 하한을 해제하는 서버 `--opt-in relax` 필요), 서버 기동 시 `relax`를 끈 상태에서는 `400`으로 거부됩니다.
    - MTP 드래프터가 활성화된 다중 요청 디코드에서: `TP+EP` 전량 VRAM은 동시 활성 디코더 `2..4`개를 드래프트 노드 최대 `3`개, `>= 5`개를 최대 `1`개로 제한합니다. 비-`TP+EP` 단일 레인(`residency >= 0.45`)은 동시 `3..4`개 최대 `1`개, `>= 5`개는 기본 `0`(비-티어 `residency >= 0.80`에서 `VX_SERVE_MULTI_SPEC=1` 시 `5..8`개 최대 `1`개)입니다. 2-레인 `PP` 오프로딩(`residency < 0.999`)은 레인당 `>= 3`개(2레인 합계 `>= 5`개) 기본 `0`(`residency >= 0.80` 및 `rows >= 8`에서 `VX_SERVE_MULTI_SPEC=1` 시 레인당 `3..4`개 / 합계 `5..8`개 최대 `1`개)이며, 저상주 오프로딩(`residency < 0.45`)은 `VX_SERVE_MULTI_SPEC=1`에서도 `>= 3`개가 `0`으로 유지됩니다(`VX_SCHED_MULTI_MODE=0`은 스케줄러 측 공정 분배 제한만 해제하며 `SpecEngine` 런타임 깊이 상한은 유지됩니다).
    - 옵트인 손실형 기능(`Lossy::OptIn`, 기본 OFF이며 `exact`/`reproducible` 모드에서 거부)으로는 `--opt-in kv_int8`(`--kv i8` 사용 시 필수), `--opt-in kv_k32`, `--opt-in gdn-fp16`(비-재현 `default` 모드에서 FP16 GDN 상태 압축 활성화; `VX_GDN_STATE_FP16=1` 단독 지정은 기동 시 거부되며 `VX_GDN_STATE_FP16=0`으로 강제 해제 가능), `--opt-in tail-vram`, `--opt-in pf_hi`가 있습니다(추가로 `--opt-in relax`는 요청별 `"vx_relax"`의 `0.30` 하한을 해제합니다).
- **`--mode reproducible` *(비트 단위 완전 재현 모드)***:
  - 기동 자동 튜닝, 온라인 드리프트 재계획, 동적 CPU/GPU 작업 훔치기 경쟁을 끄고, 기본 투기 드래프트 깊이를 `0`으로 두며(`--reproducible`), R-버킷 배치 불변 합산 순서를 고정하여 실행 간 동일한 출력을 보장합니다.
- **`--mode exact` *(참조 검증 무손실 정확 모드)***:
  - 전체 **FP32 KV 캐시**를 강제하고(`VX_KV_DTYPE` / `--kv` 손실형 지정 시 즉시 거부), 모든 손실형 기능을 끄며, `sm_70` 종단간 $\text{KL} \le 0.001$ 검증을 통과한 `Precision::Exact` 등급 `(op, format)` 커널(`gemv` 10종[`Q6_K`, `BF16`, `F32`, `Q2_0`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`], `pf_gemm_hilo` 14종 GGUF[`F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q2_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`] + `NL3_32`/`NL3_8` 및 `_L4` 3종, `expert_gate_up` 9종[`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q8_0`, `NL3_32`, `NL3_8`], `expert_down` 3종[`IQ4_NL`, `Q2_0`, `Q8_0`], 그리고 **`AVX2` 전용** 호스트 CPU `s3_cpu_gu` 9종 / `s3_cpu_down` 3종)만 선택합니다.
  - *아키텍처 제한*: `--mode exact`는 `Precision::Exact` 등급이 참조 검증된 아키텍처(현재 Volta `sm_70`)에서만 기동합니다. 다른 GPU에서는 `--mode reproducible`을 사용하거나 `VX_ALLOW_CROSS_ARCH_EXACT=1`(미검증; `--verify`만으로는 FP32 KV 아키텍처 검사를 통과하지 못함)을 설정하세요.
  - *`--verify` 주의 사항*: `sm_70`(또는 `VX_ALLOW_CROSS_ARCH_EXACT=1` 설정 시)에서 나머지 지원 GGUF 형식과 `scalar` / `AVX-512` / `ARM64 NEON` CPU 경로는 `Precision::Unverified` 등급이므로 `--mode exact`에서는 `--verify`를 함께 지정해야 실행됩니다(`default`/`reproducible` 모드에서는 호환 폴백으로 구동; `--verify`는 자동 정책을 끄며 `Exact` 인증을 뜻하지 않습니다).

---

### 핵심 아키텍처 기능

- **3계층 통합 이동 시장 (`VRAM <-> RAM <-> SSD`)**:
  - 모든 VRAM 슬롯, 고정 호스트 RAM, SSD 페이지를 검증 창당 아끼는 임계 경로 시간으로 가격 매기며, 무역기록 클린 퇴거(`VX_S3_ZERO_WRITEBACK=1`)와 인기도 정렬 기반 저RAM 정적 배타 배치(`VX_S3_STATIC_EXCL=auto`)를 지원합니다.
  - **하이브리드 오프로딩 엔진 (`src/offload/`)**: `1.5–16 bpw` 전 비트폭의 VRAM 미스 전문가를 NUMA 로컬 호스트 CPU 작업 큐(x86-64에서는 bit-exact 인라인 `Q4_K`/`Q5_K`/`Q6_K`, `Q8_0`, `BF16`을 포함한 기본 `AVX2` 커널 및 `DN4<T_BF16>`/`DN4<T_F16>` 밀집 GPU 커널, 범용 스칼라 폴백, `VX_CPU_ISA=avxvnni|avx512vnni|avx512` 옵트인, `aarch64`에서는 `ARM64 NEON`)와 비동기 PCIe H2D 전송으로 분배합니다.
  - **스토리지 계층 (`src/tier/`)**: 병렬 슬랩 언패킹, 인접 읽기 병합, 스레드별 독립 Linux `io_uring`(컨테이너 `seccomp` 등으로 차단 시 멀티워커 `pread` 풀로 자동 폴백), 런타임 `dlopen("libcufile.so")` GDS, 다중 NVMe 스트라이핑, Windows 10 버퍼드/비버퍼 SSD I/O를 지원합니다.
- **투기적 MTP 트리 디코딩 (`src/spec/`) 및 청크 프리필 (`src/prefill/`)**:
  - MTP 후보 트리 생성 + 선택형 Linux `4+1` DFlash2 블록-16 조기 탭 스트리밍 및 `T1` 조건부 DMTP 병렬 연속 드래프터(`CX_ENABLE_DFLASH2=ON`, S4 5-레이어 탭 추출 `VX_DFLASH2_S4_PREFILL=1` 및 `VX_DMTP_BATCH_MIN_CAP=4` 자동 폴백), 토큰 재활용, 산문 N-gram 매칭, 무복사 프론티어 상태 커밋, GPU 디바이스 샘플러(greedy, temperature, `0` 포함 top-p, top-k, min-p, 페널티, DRY, `logit_bias`, GBNF/JSON 스키마 마스크) 및 기본 활성 품질 검증 완화 그리디 수락(`relax`, 비제약 그리디 `default` 모드에서 `R=0.30, prose=0.10`; `--no-relax` 또는 `VX_DEFAULT_RELAX=0`으로 해제)을 결합합니다.
  - 32종 GGUF 양자화 형식 전체의 청크 프리필 GEMM, GDN 청크 텐서 코어 프리필(`pf_gdn_gch6` / `pf_gdn_gch_compact`, 무손실 FP32 넘침 폴백 포함), 128K 분할 선택 QSA 인덱싱, 유휴 프리필 작업 공간 대여(`ws_lend`), 디코드 인터리빙 프리필(`VX_PREFILL_INTERLEAVE=1`)을 지원합니다.
- **무플래그 다중 GPU 병렬화 (`src/multi/`, `--stages auto`)**:
  - 기동 하드웨어·링크 프로브(NVML 활성 NVLink 원격 PCI 아일랜드 판별 + 보정된 양방향 P2P 대역폭, 하드웨어 및 CPU 친화도 마스크 지문 캐시)만으로 단일·다중 NVLink 아일랜드 및 혼합 PCIe 장비에서 최적 모드를 자동 선택합니다: 전량 VRAM 균질 **`TP+EP`**(NVLink `K ∈ {2,4,8}` `>= 50 GB/s` LL8/Direct PUSH P2P 및 순수 PCIe `K ∈ {2,4}` `>= 6 GB/s` Multi-SM Zero-Bounce AllReduce + 4스레드 NUMA-로컬 `HostL3Reducer` + True-NUMA `mmap + mbind + cudaHostRegister` 할당기 + Full-Duplex Skip-Own DMA S4 프리필, MTP·`4K..64K` S4·`N=1..8` 동시 서빙 완전 지원), 여유공간 인식 DP **`PP`**(복제본당 최대 48스테이지, NVLink 아일랜드 보존 `--replicas N` `DP × PP`, L1 웨이브프론트 `VX_L1_PW`, 무플래그 비동기 2-레인 동시 `PP` 서빙 `VX_PP_LANES`, 가변 비트폭 최밀 스테이지 프리필·OOM 가드, 비대칭 `16+16+32 GB` 32GB 자동 말단 배치, 비-NVLink 엄격 IOMMU 자동 호스트 스테이징), 그리고 일반화된 멀티-그룹 **`Hybrid`**(`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP` 등 임의 `StageGroup` 체인, 풀 텐서 코어 S4 청크드 프리필, 지연 S4 작업 공간 예약 0바이트, 엄격 IOMMU 안전 NUMA 고정 그룹 간 브로드캐스트).
- **OpenAI 및 Ollama 호환 HTTP 서버 (`src/serve/`)**:
  - `/v1/chat/completions`(문자열 및 멀티모달 파트 배열 `content` 모두 지원), `/v1/completions`, `/v1/models`, `/v1/status`, `/health`(장치 고장 시 `503`), `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/tokenize`, `/detokenize`, Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`, `<tool_call>` 함수 호출 파싱, `<think>...</think>` 추론 분리, 2단계 CoW 페이지형 KV 입장 제어(일시적 풀 부족 시 서버 고장 대신 `503` 반환), 단일 GPU·`PP`·`TP+EP`·`Hybrid` 전 모드 CoW 기수 프리픽스 캐시 및 다중 랭크 프리픽스 스냅샷, 유휴 잠자기/깨우기(`vx ctl sleep|wake`)를 제공합니다.

---

### 빌드 방법

#### 필수 요구 사항 및 드라이버 조건
- **CMake**: `>= 3.24` (`90a`/`100a`/`120a`/`121a` 타깃은 `>= 3.26`; `-G Ninja` 권장)
- **CUDA 툴킷**: **CUDA 12.8 / 12.9** *(12.9 권장)* 또는 **CUDA 13.0 / 13.5** (`cudart` 정적 링크, cuBLAS/cuDNN/CUTLASS 컴파일 타임 링크 의존 0개; 런타임 `VX_CUBLAS_LIB`를 통한 `libcublas` 선택적 `dlopen` / `LoadLibrary` 프리필 GEMM 가속 지원, 미설치 시 내장 CUDA 텐서 코어 커널로 자동 폴백).
  - **CUDA 12.8 / 12.9 (`12.9.86` 권장)** *(13개 전 타깃 통합 바이너리 권장 및 Pascal/Volta 필수)*: 종단간 검증 완료(`sm_61..sm_121a`; Linux V100 `sm_70` 및 Windows 10 RTX 5050 `sm_120a` `vx serve` + `vx gpu-kcheck` 112/112, RTX 3060 `sm_86` `vx gpu-kcheck` 110/110 확인). CUDA 12.9는 NVIDIA Pascal(`sm_61`)·Volta(`sm_70`) 오프라인 네이티브 SASS 컴파일과 Blackwell(`sm_120a`, `sm_121a`)을 동시에 지원하는 마지막 CUDA 릴리스입니다.
  - **CUDA 13.0 / 13.5 (`13.0.3`, `13.5.0`)** *(Turing `sm_75` ~ Blackwell `sm_121a`+ 대상; `sm_61`/`sm_70`은 CUDA 13.0에서 NVIDIA가 제거)*: Windows 10에서 빌드 및 `vx gpu-kcheck` 구동이 검증되어 있습니다(`CUDA 13.5.0`: `RTX 3060` `sm_86` 110/110 및 `RTX 5050` `sm_120a` 112/112; `CUDA 13.0.3`: `RTX 5050` `sm_120a` 112/112; CUDA 13 서빙 및 Linux + CUDA 13 실기 구동은 미검증).
- **NVIDIA 드라이버**:
  - Linux: CUDA 12.8/12.9는 `>= 525.60.13`, CUDA 13.x는 `>= 580`(포워드 호환 미사용 기준).
  - **Volta (`sm_70`)**: **CUDA 12.8 / 12.9 (12.9 권장)**, **NVIDIA 독점(proprietary) 커널 모듈 필수**(`nvidia-open` 오픈 커널 모듈은 Volta 미지원) 및 `< R590` 드라이버 브랜치(필요 시 `--ignore-driver`로 우회 가능).
- **C++20 호스트 컴파일러**:
  - **Linux**:
    - `CUDA 12.9`: `GCC 13–14` 또는 `Clang 17–19`.
    - `CUDA 13.0–13.1`: `GCC 13–15` 또는 `Clang 17–20`.
    - `CUDA 13.2+`: `GCC >= 13`(`15+` 포함) 또는 `Clang >= 17`(`20+` 포함).
    - *CUDA 12.9로 Ubuntu 25.10+ / Fedora 42+ / Arch(기본 `g++`가 GCC 15+)에서 빌드할 때*: `g++-14`(또는 `clang++-19`)를 설치하고 **두 컴파일러 변수를 함께** 지정하세요:
      ```bash
      cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
        -DVX_NATIVE_ARCH=ON
      ```
  - **Windows 10 (`x86_64`)**:
    - `CUDA 12.9` 및 `CUDA 13.0–13.1`: Visual Studio 2022(`MSVC 19.30–19.44`, `_MSC_VER 1930–1944`; `MSVC 19.44` 검증) + Ninja.
    - `CUDA 13.2+`(`13.5.0` 포함): Visual Studio 2022+(`MSVC >= 19.30`; `MSVC 19.44` 검증) + Ninja.
  - *(마이너 컴파일러 업데이트에서 CMake 컴파일러 상한 검사를 경고로 낮추려면 `-DVX_ALLOW_UNSUPPORTED_COMPILER=ON`을 전달하세요. 엄격한 경고 오류 처리 `-Werror` / `/WX`는 `-DVX_WERROR=ON`으로 켭니다.)*

#### 1. 단일 GPU 네이티브 빠른 빌드 (로컬 사용 권장)
`-DVX_NATIVE_ARCH=ON`(또는 `-DVX_CUDA_ARCH=native`)은 장착된 GPU 아키텍처만 감지해 빠르게 빌드하며, Blackwell(`120` $\rightarrow$ `120a-real`)과 Hopper(`90` $\rightarrow$ `90a-real`)에서도 아키텍처 가속 접미사(`a`)를 자동으로 활성화합니다:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build -j
```

#### 2. 특정 GPU 아키텍처 지정 빌드 (`-DVX_CUDA_ARCH`)
```bash
# NVIDIA Volta (Tesla V100 16GB/32GB, Titan V — CUDA 12.8/12.9 필수, 12.9 권장)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="70-real" && cmake --build build -j

# NVIDIA Ampere (A100 40/80GB -> "80-real"; CMP 170HX 8GB -> "80-real"; RTX 30 시리즈 / A40 -> "86-real")
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="86-real" && cmake --build build -j

# NVIDIA Ada Lovelace (RTX 40 시리즈, L40S)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="89-real" && cmake --build build -j

# NVIDIA Blackwell (RTX 50 시리즈, RTX PRO 6000 -> "120a-real"; B200 -> "100a-real"; GB10 -> "121a-real")
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="120a-real" && cmake --build build -j

# NVIDIA Pascal ("61-real", CUDA 12.8/12.9), Turing ("75-real"), Hopper ("90a-real"; 접미사 없는 "90"/"120"은 PTX 유지)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA_ARCH="75-real" && cmake --build build -j
```

#### 3. 다중 아키텍처 통합 바이너리 빌드 (기본값) 및 설치
`VX_NATIVE_ARCH`와 `VX_CUDA_ARCH`를 생략하면 `nvcc --list-gpu-code`를 자동 조회해 지원되는 전 아키텍처(CUDA 12.9 기준 `sm_61`~`sm_121a` 11개 SASS + `compute_90`·`compute_120` 2개 PTX, CUDA 13.x 기준 `sm_75`~`sm_121a`+ SASS + PTX)를 모두 담은 팻 바이너리를 빌드합니다. 다중 아키텍처 빌드에서는 `ptxas` 동시 메모리 사용량을 제한하기 위해 `VX_NVCC_THREADS`가 기본 `2`로 설정됩니다(`-DVX_NVCC_THREADS=N`으로 변경 가능; CUDA 12.9 / GCC 13.3 8코어 빌드 실측: 약 92분 소요, 최대 RSS 6.6 GiB, `vx` 실행 파일 682 MB):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
# 선택적 설치 (<prefix>/bin에 실행 파일, <prefix>/share/cudaxceed에 자산·스크립트 설치)
cmake --install build --prefix /opt/cudaxceed
```

생성 실행 파일: **`vx`**(통합 CLI·채팅·계획기·시뮬레이터·HTTP 서버), **`vx-serve`**(독립 HTTP/CLI 서버 실행 파일), 및 독립 서브시스템 드라이버 **`vx-spec`**, **`vx-tier`**, **`vx-prefill`**. `-DVX_WERROR=ON`으로 C++ 컴파일러 경고 제로 빌드(`-Werror` / `/WX`)를 강제하거나 `-DCX_ENABLE_DFLASH2=OFF`로 선택형 DFlash2/DMTP 플러그인 없이 빌드할 수 있습니다.

#### 4. CUDA 없는 호스트 전용 빌드 (`-DVX_CUDA=OFF`)
NVIDIA GPU나 CUDA 툴킷이 없는 환경에서도 단위 테스트(`ctest`, `vx-bench-mock`·`vx-mtp-fetch-offline` 포함 `9/9`), 결정론적 정책 시뮬레이터(`vx sim`), GGUF 검사(`vx inspect`), 가상 메모리 계획(`vx plan --cards ...`), 모의 백엔드 HTTP 서버 시험(`vx serve --backend mock`, `vx bench --backend mock`)을 빌드·실행할 수 있습니다:

```bash
cmake -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

#### 5. Windows 10 빌드 (VS 2022 MSVC 19.44 + CUDA 12.9 / 13.0 / 13.5 + Ninja)
**VS용 x64 네이티브 도구 명령 프롬프트**(또는 `vcvars64.bat` 적용 셸)에서 실행합니다:

```powershell
cmake -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON
cmake --build build-win -j
ctest --test-dir build-win --output-on-failure
```

---

### CLI 명령 레퍼런스

| 명령 | 설명 및 자체 완결 사용 예시 |
| :--- | :--- |
| **`vx probe`** | 장착된 GPU, VRAM, WDDM/TCC 드라이버 모델, NUMA/CPU 토폴로지, 시스템 RAM 대역폭 곡선, PCIe H2D/D2H·GPU HBM 대역폭, P2P/NVLink/PLX 토폴로지를 실측합니다.<br>`./build/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]` |
| **`vx plan`** | 실장착 하드웨어(`--notice`) 또는 가상(`--cards`, `--ram`) 구성의 3계층 메모리 장부(`V` / `VR` / `VRS`), 전문가 상주율, 적중률 $h(f)$, 기동 안내를 출력합니다.<br>`./build/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8] [--notice]`<br>`./build/vx plan <model.gguf> --cards 32,16 --ram 64 --ctx 8192` |
| **`vx sim`** | 단일/다중 GPU, 비대칭 카드, 좁은 링크, 통합 메모리(UMA) 구성에 대한 계획기·장부 불변성 스위트를 실행합니다(CUDA 빌드 및 `-DVX_CUDA=OFF` 호스트 빌드 모두 지원).<br>`./build/vx sim` |
| **`vx chat`** | 터미널 대화형 추론을 실행합니다(직접 GPU 구동 시 전문가 캐시 최대화를 위해 기본 1슬롯; 또는 실행 중인 `vx serve` 데몬 접속).<br>`./build/vx chat <model.gguf> [--drafter qwen38fn_mtp.vxd] [--stages auto] [--max-tokens 1024] [--no-think]`<br>`./build/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | OpenAI 및 Ollama 호환 HTTP 서버를 기동합니다(기본 `< 7 GB -> 1×4096`, `7..13 GB -> 2×4096`, `>= 13 GB -> 최대 8×8192`).<br>`./build/vx serve <model.gguf> [--drafter qwen38fn_mtp.vxd] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--cors-allow-origin http://localhost:3000] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | JSON 프롬프트 목록(`[{"id":"p1","kind":"ko","p":"안녕"}]`; `"prompt"` 키도 허용)으로 다중 요청 서빙 벤치마크를 실행합니다(비제약 그리디 `default` 모드에서 `relax` `R=0.30, prose=0.10` 기본 활성; 무손실 그리디는 `--no-relax` 또는 `--relax 0`, GPU 없는 스케줄러 시험은 `--backend mock` 지정).<br>`./build/vx bench <model.gguf> [--drafter qwen38fn_mtp.vxd] --set prompts.json [--n 1,2,4] [--max-tokens 128] [--out results.json]` |
| **`vx run`** | 공백/줄바꿈 구분 토큰 ID 파일 기반 저수준 실행, CPU FP32 참조 KL 검증(`--kl-ref`), 배치 불변성 검사를 수행합니다.<br>`./build/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--timing] [--check-invariance]` |
| **`vx gpu-kcheck`** | 역양자화, 런타임 KV 모드 4종, 다단계 GDN, 라우터 동기화, GEMV 정확도를 CPU FP32/FP64 참조와 대조합니다.<br>`./build/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`**<br>**`vx stage-trial`** | 다중 GPU 파이프라인 층 분할 후보를 조회하거나 실측 비교합니다.<br>`./build/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)`<br>`./build/vx stage-trial <model.gguf> --cards 0,1 --prompts p1.tok --bench 32` |
| **`vx inspect`** | GGUF 샤드 무결성, 텐서 바인딩, 층 패턴(`GDN` 대 `QSA`), 바이트 분포를 검사합니다.<br>`./build/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ctl`** | 실행 중인 `vx serve` 데몬을 제어합니다(`status`, `sleep`, `wake`, `cancel <id>`).<br>`./build/vx ctl status [--url http://127.0.0.1:8080]` |
| **`vx fetch-mtp`** | Hugging Face에서 31개 BF16 MTP 드래프터 텐서(`~5.21 GB`)를 다운로드(`scripts/vx_mtp_fetch.py`, Python 3.8+, 고정 `de4b8e4d` SHA-256 검증, `--yes` 미지정 시 대화형 `[y/N]` 확인)합니다(`vx-spec convert` 입력용).<br>`./build/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

---

### 주요 런타임 튜닝 플래그 및 환경 변수

#### 핵심 CLI 플래그
- **`--stages auto`** *(또는 `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`)*:
  단일 GPU 오프로딩, 전량 VRAM `TP+EP`(NVLink `K ∈ {2,4,8}` `>= 50 GB/s` 및 균질 순수 PCIe `K ∈ {2,4}` `>= 6 GB/s`에서 기본 자동 선택 — MTP·S4 청크 프리필·다중 슬롯 서빙 완전 지원), 여유공간 인식 `PP`(비-NVLink 엄격 IOMMU 호스트 스테이징 및 비대칭 VRAM 32GB 말단 자동 배치), 일반화 멀티-그룹 `Hybrid`(`--split 27@2+2` / `24@4+4` / `10,29@1+2+2` 명시 지정 및 풀 텐서 코어 S4 프리필 지원), NVLink 아일랜드 보존 `DP × PP` 복제를 자동 계획합니다.
- **`--kv f16|k32|f32|i8|auto`**:
  단일 바이너리 런타임 KV 캐시 정밀도를 선택합니다(`f16`: `default`/`reproducible` 기본값; `k32`: 옵트인 FP32 K + FP16 V; `f32`: 무손실 FP32 K/V, `--mode exact`에서 강제; `i8`: `--mode default` 및 명시적 `--opt-in kv_int8`이 **모두** 필요한 옵트인 INT8 KV 캐시 — `--kv i8` 단독 지정 시 거부).
- **`--api-key <key>`** 및 **`--cors-allow-origin <origin>`**:
  Bearer/API 키 인증(비루프백 `--host` 바인딩 시 필수이며 Docker/리버스 프록시 뒤 비루프백 `Host` 헤더를 허용)과 웹 브라우저 클라이언트용 CORS `Access-Control-Allow-Origin` 헤더를 설정합니다.
- **`--expert-ram-gb <GB>`** 및 **`--expert-vram-gb <GB>`**:
  라우팅 전문가용 호스트 고정 RAM 풀 또는 GPU VRAM 캐시 상한을 지정합니다(`-1` = 자동 산정).
- **`--max-context <tokens>`** *(또는 `--ctx <tokens>`)*:
  슬롯당 최대 문맥 길이를 설정합니다(`VX_AUTO_MAX_CONTEXT=1` 설정 시 소용량 VRAM에 맞춰 자동 조정).
- **`--track-opt s3:auto_policy=2`** *(및 `s3:` 세부 옵션)*:
  오프로딩 정책을 제어합니다(예: `s3:cpus=0-7;policy=waterfill;pf_slots=1;cross_node=0`).
- **`--no-relax`**, **`--disable <name>`** 및 **`--opt-in <feature>`**:
  기본 활성 그리디 완화 수락을 끄거나(`--no-relax`, `--relax 0`, `--disable relax`, `VX_DEFAULT_RELAX=0`, 또는 요청별 `"vx_relax": 0`), 특정 커널·손실형 항목을 비활성화하고(예: `--disable tail-depth-r6`, `--disable cpu-act-q8`), `--mode default`에서 기본 OFF인 옵트인 손실형 기능을 켭니다(`Lossy::OptIn`: `--opt-in kv_int8`, `--opt-in kv_k32`, `--opt-in gdn-fp16`, `--opt-in tail-vram`, `--opt-in pf_hi`; `--opt-in relax`는 요청별 `"vx_relax"`의 `0.30` 하한 해제).

#### 핵심 환경 변수
| 환경 변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| **`VX_DEFAULT_RELAX`** | `1` | `0`으로 설정하면 기본 활성 그리디 `relax`를 끄고(`--no-relax`), `0`이 아닌 값은 비제약 그리디 `default` 모드의 기본 활성 그리디 `relax`(`R=0.30, prose=0.10`)를 유지합니다. 사용자 지정 임계값 `R` 설정은 `--relax <R>` 또는 요청별 `"vx_relax"`를 사용하세요. |
| **`VX_L1_PW`** | `auto` (`-1`: `PP-2+` / 다중 그룹 `Hybrid` 시 `1`) | 다중 GPU **L1 파이프라인 웨이브프론트** 모드(`0` = 직렬 실행, `1` = 스테이지 간 웨이브프론트 중첩, `2` = 매 창마다 강제 롤백하는 중첩 검증 진단 모드, `3` = 비중첩 호스트 대조 진단 모드). |
| **`VX_PP_LANES`** | `1` *(`default` 자동 프로빙)* | 다중 GPU **비동기 2-레인 `PP` 동시 서빙**(`1` = `--mode default` 다중 스테이지 `PP`의 `N >= 2` 요청에서 `Stage 0..N-2`·드래프터를 `Stage N-1` 뒤에 중첩 실행하며 1L/2L 경합을 자동 프로빙; `0` = 비활성; `--mode reproducible` / `--mode exact`에서는 자동 OFF). |
| **`VX_AUTO_TP_EP`** | `1` | `--stages auto --parallel auto`에서 전량 VRAM NVLink(`K ∈ {2,4,8}`) 및 순수 PCIe(`K ∈ {2,4}`, `>= 6 GB/s`) 환경의 자동 `TP+EP` · 다중 아일랜드 `Dual TP+EP` · 클리크 인식 `Hybrid` 선택 활성화(`0` = `PP` 유지). |
| **`VX_TP_HOST_FP16`** | `0` | 순수 PCIe Host-L3 AllReduce 전송 정밀도(`0` = 무손실 FP32 기본값; `2` = FP16 D2H/FP32 H2D; `1` = Full FP16으로 단일 Gen3 x16 스위치에서도 NVLink의 86~90% 달성). |
| **`VX_CUBLAS_LIB`** | *(자동 탐색)* | `libcublas.so.12` / `libcublas.so.13`(Linux) 또는 `cublas64_12.dll` / `cublas64_13.dll`(Windows) 수동 지정 경로(미지정 시 동적 로더 탐색 경로(Linux: `LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache`, Windows: DLL 탐색 경로), `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT`, 그리고 Linux에서는 `/usr/local/cuda/lib64` 및 `dladdr(&cudaGetDevice)` 디렉터리(정적 `cudart` 빌드 시 실행 파일 디렉터리, 동적 링크 시 `libcudart` 디렉터리) 순으로 자동 탐색). |
| **`VX_PIPE_ALLVRAM_CHAIN3`** | `1` | 고상주율(`fv >= 0.85`) 다중 GPU 파이프라인에서 3토큰 사슬 투기를 유지합니다(`0` = 비활성). |
| **`VX_PF_SHORT_MAX`** | *(자동: RAM 오프로딩 `32..256`, SSD 티어 `32`, 전량 VRAM `ws_lend`/`pos>0` `256`)* | 비-재현 `--mode default`에서 S4 청크 프리필로 전환하기 전 디코드 그래프의 확정 사슬(`CertainChain`)로 처리할 최대 프롬프트 토큰 길이입니다. `--mode reproducible` / `--mode exact`에서는 S4 가용 시 우회합니다. 비-재현 `--mode default`에서 `VX_PF_SHORT_MAX`가 미설정이면 비-SSD RAM 오프로딩은 S4 대 디코드 창 미스 교차점으로부터 `32..256` 범위에서 자동 보정되며, SSD 티어(`ssd_only > 0.01`)는 기본 `32`, 전량 VRAM `TP+EP`/`Hybrid`는 `VX_PF_TPEP_SHORT_MAX`(기본 `256`), 전량 VRAM 단일 GPU/`PP`는 `ws_lend` 없는 `pos == 0`에서 S4 직행(`ws_lend` 활성 또는 `pos > 0` 시 최대 `256`)입니다(`VX_AUTO_PF_SHORT_CAP=0`은 `pf_short_max` 미지정 직접 `SpecEngine` / `vx-spec` 전용이며 `vx serve`에서는 `VX_PF_SHORT_MAX=32` 사용). 스케줄러의 단문 우선 선점은 `<= 64` 토큰 이하로 유지됩니다. |
| **`VX_PF_F32_TC`** | `0` | `F32` 2D 가중치용 실험적 `Unverified` 22비트 텐서 코어 프리필/다중 행 GEMM(`1` 활성화 시 `default` 모드와 `--verify` 필요; `exact` / `reproducible`에서는 자동 OFF). |
| **`VX_S3`** | *(비어 있음)* | `--track-opt s3:...`와 동일한 오프로딩 설정 문자열(예: `VX_S3="auto_policy=2;cpus=0-7"`). |
| **`VX_S3_CROSS_NUMA`** | `0` | 기본적으로 CPU 작업자를 카드의 주 NUMA 노드에 고정합니다(`1` = 동일 소켓 내 타 NUMA 노드까지 확장). |
| **`VX_CPU_ISA`** | `auto` (x86-64 기본 `avx2`) | FP32·INT8 CPU 전문가 커널 공통 호스트 ISA 선택(`avx2`, `scalar`, 또는 지원 호스트의 옵트인 `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(자동 탐색)* | 기본 `.vxd` MTP 드래프터 파일, 전문가 인기도 파일, 또는 이동된 `assets/` 디렉터리(`qwen38fn_popularity.txt` 및 `qwen38fn_vocab64k_ids.txt`) 경로. |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** | *(미설정)* | `4+1` 하이브리드용 선택형 DFlash2 또는 DMTP(`mtp_prefix_conditioner` 자동 감지) 모델 디렉터리, 64K 어휘 파일, 보조 GPU 장치 번호(Linux `CX_ENABLE_DFLASH2=ON` 빌드). |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | 텐서 코어 S4 청크 프리필 중 DFlash2/DMTP 5-레이어(`L5/15/25/35/45`) 컨텍스트 탭을 직접 추출(`0` = `CertainChain` 프리필 폴백; `12K` TTFT `4.46×` 단축). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` | `N > 1` 멀티슬롯 배치 DMTP의 요청당 최소 드래프트 예산(`cap < 4`, 예: `N >= 4` 구간에서는 D2H/주입 오버헤드 없이 Native MTP로 자동 폴백). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` / `0.40` | Native MTP `T1` 신뢰도 게이트(임계 미만 저신뢰 산문은 순차 MTP로 폴백; `VX_DMTP_FULL=1`은 전체 `B-2` 블록 방출; `VX_DMTP_P2P=1`, `VX_DMTP_EARLY_KICK=1`, `VX_DMTP_BUCKET_COST=1` 기본 ON). |
| **`VX_POP_AUTOCACHE`** | `0` | 기본값 `0`(OFF). `1`로 설정하면 정상 종료 시 `VX_PROBE_CACHE_DIR` 아래에 30일 만료 EWMA 관측 라우팅 인기도를 동기적으로 저장합니다(백그라운드 스레드 없음; `--popularity` 미지정 시 다음 실행부터 초기 전문가 배치에 반영). |
| **`VX_KV_DTYPE`** | *(미설정)* (`f16`; `exact` 시 `f32`) | 런타임 KV 캐시 정밀도(`f16`, `k32`, `f32`, `i8`, 또는 `auto`; `i8`은 `--mode default` 및 `--opt-in kv_int8` 필요, `--mode exact`에서 손실형 지정 시 거부). |
| **`VX_ALLOW_CROSS_ARCH_EXACT`** | `0` | **미검증(`Unverified`)**: `sm_70` 외의 GPU 아키텍처에서 아키텍처별 참조 검증 없이 `sm_70`의 `Exact` 판정을 상속해 `--mode exact` 기동을 허용합니다(`1`; 비-`sm_70` GPU에서는 `--mode reproducible` 권장). |
| **`VX_GDN_STATE_FP16`** | `0` | 스크래치·스냅샷·기수 캐시 GDN 순환 상태의 옵트인 IEEE `fp16` 압축(비-재현 `default` 모드에서 `--opt-in gdn-fp16`으로 활성화; `1` 단독 지정은 거부되며 `0`은 강제 해제). |
| **`VX_SERVE_MULTI_SPEC`** | `0` | 비-티어 `residency >= 0.80` 단일 레인에서 `5..8`개 동시 요청 `<= 1`노드를 켜는 옵트인(`1`) 스위치입니다(2-레인 `PP` 오프로딩은 `residency >= 0.80`·`rows >= 8`에서 레인당 `3..4`개 / 합계 `5..8`개 `<= 1`노드 해제; `residency < 0.45`는 `>= 3`개 `0` 유지; `VX_SCHED_MULTI_MODE=0`은 스케줄러 측 공정 분배 제한만 해제). |
| **`VX_AUTO_KV_BUDGET`** | `1` | 어텐션 HBM 비용 + 오프로딩 기울기 솔버로 기본 서빙 슬롯 및 문맥 길이를 산정합니다(`0` = 고정 등급 기본값). |
| **`VX_STARTUP_TRIAL`** | `auto` | 지문 캐시에 저장된 등품질 기동 트라이얼 승자를 반영하며, `1` 설정 시 기동 중 12창(워밍업 4창 + 측정 8창) 라이브 마이크로 트라이얼을 실행합니다(`0` = 비활성). |
| **`VX_ONLINE_REPLAN`** | `1` | 지속적인 창 EWMA 잔차가 **`20%`**를 넘으면 창 경계에서 오프로딩 대역폭·분할 추정치를 재보정합니다(`0` = 비활성; `reproducible` / `exact`에서는 자동 OFF). |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | 64토큰 참조 카운팅 물리 KV 페이지 풀과 Copy-on-Write 기수 프리픽스 캐시를 활성화합니다(`0` = 비활성). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | 디코드 중 유입되는 긴 프롬프트 프리필을 청크 단위로 인터리빙합니다(`0` = 비활성). |
| **`VX_PF_GCH6`** | `1` | GDN 청크 텐서 코어 프리필(`sm_70+` `pf_gdn_gch6`, `sm_61`/`sm_75` `< 44 KB` `pf_gdn_gch_compact`)을 활성화합니다(`0` = 순차 루프). |
| **`VX_L2_PERSIST`** | `0` | L2 지속성(`persistingL2CacheMaxSize > 0`)을 지원하는 `sm_80+` GPU에서 핫 밀집 가중치 L2 상주 창을 켜는 옵트인(`1`) 스위치입니다. |
| **`VX_UMA_ZEROCOPY`** | `auto` | 통합 메모리(UMA) CUDA 장치에서 단일 매핑 제로카피(`cudaHostRegisterMapped`)를 활성화합니다(`0` = 비활성, `1` = 강제). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | GGUF 샤드 순차 선취(Linux `MADV_SEQUENTIAL` / `POSIX_FADV_WILLNEED`, Windows `FILE_FLAG_SEQUENTIAL_SCAN`) 및 허용된 NUMA CPU 스레드 병렬 초기 적재를 활성화합니다(`0` = 비활성). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | 하드웨어·CPU 친화도 프로브 및 자동 튜닝 캐시 저장 디렉터리(Linux는 `$XDG_CACHE_HOME/voltaxceed` 또는 `~/.cache/voltaxceed`, Windows는 `%LOCALAPPDATA%\voltaxceed`). |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(미설정)* | 시험용 카드별 가용 VRAM 상한(예: `12`, `16,32`) 또는 계획기 PCIe 링크 대역폭(GB/s) 재정의. |

> **내부 `VX_*` 환경 변수 안내**: 위 표에 문서화된 CLI 플래그와 `VX_*` 환경 변수만 공식 지원되는 공개 설정 인터페이스입니다. 소스 트리 내부의 그 밖의 미문서화 `VX_*` 진단·마이크로 벤치마크·커널 실험용 변수는 내부 개발 전용 스위치로서 예고 없이 이름·기본값·동작이 바뀌거나 제거될 수 있습니다(내부 결함 주입 훅은 `-DVX_ENABLE_TEST_HOOKS=ON`으로 빌드하지 않으면 컴파일에서 제외됩니다).

---

### 라이선스

MIT License. 라이선스 전문과 차용 구성 요소의 출처 고지는 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 파일을 참고하세요.
