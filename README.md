# AdaXceed-Dense (`adx`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/AdaXceed-Dense/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-2563EB.svg" alt="Release v0.1.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Ada%20Lovelace%20sm__89-76B900.svg" alt="CUDA Ada Lovelace sm_89" /></a>
  <a href="#pre-quantized-ada-compatible-model-hub"><img src="https://img.shields.io/badge/Formats-Ada--Dual--8%20%7C%20NVFP4%20%7C%20VTQ%20%7C%20FITQ%20%7C%2030%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#verified-physical-benchmarks-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204090-747%20C%3D1%20%7C%202,664%20C%3D16%20Pure%20Dec-059669.svg" alt="RTX 4090 Pure Decode" /></a>
  <a href="#verified-physical-benchmarks-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204060%20Ti%2016GB-227%20C%3D1%20%7C%20522%20C%3D16%20Pure%20Dec-0284C7.svg" alt="RTX 4060 Ti 16GB Pure Decode" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 Ecosystem Convergence (`AdaXceed-Dense` · `adx` (+ unified `vx` alias))** — Synced from `CUDAXceed v1.0.0` SSOT for NVIDIA Ada Lovelace (`sm_89`: RTX 4060 Ti–4090, L40S, RTX 6000 Ada).
> - Converted from a 658-file monorepo fork into a **lean 178-file standalone Dense/VLM export** directly from **CUDAXceed v1.0.0 SSOT** (**zero MoE dead weight**, standalone `CMakeLists.txt` v1.0.0 with `-DADX_CUDA_ARCH=89-real` + unified GitHub Actions CI + `audit_ptxas_spills.py`).
> - Preserves 100% of **`Ada-Dual-8`** (`sm_89` zero-scratch fused `NVFP4->FP8` QMMA, `AdaPair-S8` Direct-IMMA, `D=512` TC FlashPrefill `k_flash_prefill_m16n8k16_d512_sm80`, zero-D2H GPU SpecInfer + masked greedy argmax, RAII `ScopedStreamCapture`, non-uniform SWA KV stride).
> - Absorbs cross-repo Dense v1.0.0 upgrades (**TP=2/TP=4 Extreme Collectives**, **Split-K Flash-Decoding**, **Pipeline Parallelism `pp_engine.cu`**, `kv_page_pool`, `gguf_writer`, `fitq1_tp2_backend.cu`, `lora_adapter`, **Hyper-W3** policies, unified `vx::KvInvalidatedError`, and clean 3-language WebUI).
> - Verified on Linux GCC 13.3 `-Werror` (**4/4 CTest PASS**, 0 warnings). Pre-release low-VRAM & high-VRAM Vast.ai physical benchmarks are scheduled before tagging `v1.0.0`.
<!-- XCEED_V1_CONVERGENCE_END -->

**AdaXceed-Dense (`adx`)** is a native C++20/CUDA inference engine engineered specifically for **NVIDIA Ada Lovelace (`sm_89`)** GPUs — prioritizing **Consumer GeForce RTX 40-Series** cards (`RTX 4060 8GB`, `RTX 4060 Ti 16GB`, `RTX 4070 / 4070 Super 12GB`, `RTX 4070 Ti Super / 4080 Super 16GB`, `RTX 4090 24GB` on Windows WDDM and Linux) alongside **Workstation / Datacenter Ada** (`RTX 6000 Ada`, `L40S`) with **zero GPU-model-name hardcoding**.

Built around the **`Ada-Dual-8`** microarchitecture (**`AdaPair-S8` Direct-IMMA** for `VTQ`/`FITQ` + **Zero-Scratch Fused & L2-Resident `NVFP4 -> FP8 E4M3/128` QMMA**), it natively runs **`NVFP4`**, **`NVFP4+VTQ`**, **Official `FITQ 1.0` (`.fitq`)**, **`FITQ-128` / `VTQ-128`**, and **all 30 GGML GGUF formats** across **Universal Dense & Vision-Language Transformers** (`Muse-Glimmer-1.5-30B`, `Gemma 2/3/4 12B & 31B`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`, `DeepSeek-R1-Distill`, `EXAONE`) with **100% lossless `DFlash`/`DFlash-2` speculative decoding**, **native Vision & Tool Calling**, **Paged Radix KV / 4-bit FP4-KV**, and **3-Way Hybrid Offloading**.

### Highlights (Pure Decode & Pure Prefill · `sparkDash EN + KO` · Best-of-3 · `lossless=yes` · Default Auto)

- **1× GeForce RTX 4090 24GB (`sm_89`, 128 SMs, 72 MB L2, 100% Full-VRAM)**:
  - **[`AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4)** (`Pure QAT NVFP4`, `13.89 GiB` VRAM): **`55.37 tok/s`** Pure AR, **`672.66` (EN) / `669.97 tok/s` (KO)** `DFlash-2` (`C=1`, `T=0.0`, `E[τ]=15.94`), **`493.22 tok/s`** KO Free JSON (`T=0.7`), **`2,664.43 tok/s`** Pure Decode at `C=16` (`1,798.7 E2E`, `TTFT 45.9 ms`, `parity=16/16` — surpassing `1× RTX 3090` by `+38%` and `2× RTX 3090 TP=2`), and **`3,755.2 / 3,961.4 / 3,847.5 tok/s`** Pure Prefill (`4K / 16K / 32K`).
  - **[`BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ)** (`3.85 bpw`, `12.48 GiB`): **`62.71 tok/s`** Pure AR, **`746.99` (EN) / `744.36 tok/s` (KO)** `DFlash-2` (`C=1`, `code 664.50`), **`2,483.10 tok/s`** Pure Decode at `C=16` (`parity=16/16`), and **`3,896.6 / 4,108.5 / 3,984.5 tok/s`** Pure Prefill (`4K / 16K / 32K`).
  - **[`BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4)** (`Pure NVFP4`, `6.24 GiB`): **`108.40 tok/s`** Pure AR (**`99.5%`** DRAM roofline), **`796.94 tok/s`** KO / **`714.52 tok/s`** EN `DFlash` (`C=1`, `code 701.34`, `json_guided 634.07`), **`2,081.28 tok/s`** Pure Decode at `C=16` (`1,978.0 E2E`, `TTFT 6.9 ms`, `parity=16/16`), and **`6,670.9 / 6,435.4 / 5,607.4 tok/s`** Pure Prefill (`4K / 16K / 32K`).
  - **[`BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ)** (`Pure NVFP4`, `16.10 GiB`): **`44.82 tok/s`** Pure AR, **`500.54 tok/s`** KO / **`448.78 tok/s`** EN `DFlash` (`C=1`, `code 399.01`), **`1,224.97 tok/s`** Pure Decode at `C=16` (`1,131.4 E2E`, `TTFT 18.0 ms`, `parity=16/16`, `+39.7%` vs RTX 3090), and **`2,841.0 / 2,609.7 / 2,254.4 tok/s`** Pure Prefill (`4K / 16K / 32K`).
- **1× GeForce RTX 4060 Ti 16GB (`sm_89`, 34 SMs, 32 MB L2, Budget Consumer Tier, 100% Full-VRAM)**:
  - **`Muse-30B-Win16G` (`12.48 GiB`)**: **`19.74 tok/s`** Pure AR, **`227.29` (KO) / `226.74 tok/s` (EN)** `DFlash-2` (`C=1`), **`521.86 tok/s`** Pure Decode at `C=16` (`parity=16/16`), and **`962.9 / 941.2 / 905.9 tok/s`** Pure Prefill (`4K / 16K / 32K`).
  - **`Gemma-4-12B NVFP4` (`6.24 GiB`)**: **`33.77 tok/s`** Pure AR and **`1,512.0 / 799.6 / 478.5 tok/s`** Pure Prefill (`4K / 16K / 32K`).

**Jump to:** [Model Hub](#pre-quantized-ada-compatible-model-hub) · [Quick Start](#quick-start) · [Ada-Dual-8 Architecture](#ada-dual-8-architecture--telemetry-driven-design) · [Ada Hardware Matrix](#target-ada-hardware-matrix-telemetry-driven) · [Benchmarks (RTX 4090 & 4060 Ti)](#verified-physical-benchmarks-sparkdash-en--sparkdash-ko) · [License](#license)

---

## Pre-Quantized Ada-Compatible Model Hub

**Zero duplicate quantization**: AdaXceed natively accelerates existing **`BX-*` (`NVFP4` / `NVFP4+VTQ`)**, **`AX-*` (`FITQ`)**, and **`VX-*` (`VTQ`)** checkpoints at full `Ada-Dual-8` speed. For models that previously had no pre-converted `Pure QAT NVFP4` GGUF on HuggingFace (`Muse-Glimmer-1.5-30B` Official & Uncensored), dedicated bit-exact `AX-*` repositories are published below.

### 1. Primary Ada Consumer & Flagship Suite (`NVFP4` & `NVFP4+VTQ`)

| Model Family | Variant | Weight Recipe | HuggingFace Repository | Size / VRAM | Recommended Ada GPU Tier |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Muse-Glimmer-1.5-30B** *(New)* | Official Original | **Pure QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | **`14.61 GiB`** (`13.89G` VRAM) | **RTX 4090 24GB / RTX 6000 Ada / L40S** (100% bit-exact Meta QAT + DF2 + 50L Vision) |
| **Muse-Glimmer-1.5-30B** *(New)* | Uncensored | **Pure QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | **`14.61 GiB`** (`13.89G` VRAM) | **RTX 4090 24GB / RTX 6000 Ada / L40S** (bit-exact Uncensored QAT + DF2 + 50L Vision) |
| **Muse-Glimmer-1.5-30B** ⭐ | Official / Uncensored | **`Win16G`** (`NVFP4`+`VTQ_T3P5`, `3.85 bpw`) | [`Official`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | **RTX 4060 Ti / 4070 Ti Super / 4080 Super 16GB** & **RTX 4090** (0% offload + DF2) |
| **Muse-Glimmer-1.5-30B** | Official / Uncensored | **`Win12G`** (`NVFP4`+`VTQ`, `2.94–3.22 bpw`) | [`Official`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | **RTX 4070 / 4070 Super 12GB** (Full-VRAM + DF2 `VTQ_T3`) |
| **Gemma 4 12B** ⭐ | Official / Uncensored | **Pure `NVFP4`** (`4.50 bpw`) | [`Official`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | **`6.25 GiB`** | **RTX 4060 8GB / 4070 12GB / 4060 Ti 16GB / 4090** (+`DFlash NVFP4` `390 MiB`) |
| **Gemma 4 31B** | Official / Uncensored | **Pure `NVFP4`** & `Win16G` | [`Official`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | **`16.10`** / `13.98 GiB` | **RTX 4090 24GB** (`NVFP4`) & **16 GB** (`Win16G`) + `DFlash` |
| **Gemma 4 31B** ⭐ | Official (`16G` / `12G`) | **`Win16G-DFlash`** / **`Win12G-DFlash`** | [`Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`Win12G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`11.95`** / **`10.24 GiB`** | **16 GB Consumer (0% Offload)** & **12 GB** (+DFlash + 27L Vision `F16`) |
| **Qwen3-32B** | Official / Uncensored | **Pure `NVFP4`** & `Win16G` | [`Official`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | **`17.17`** / **`13.14 GiB`** | **RTX 4090 24GB** (`NVFP4`) & **16 GB** (`Win16G`) + `DFlash` & `0.6B` Companion |
| **Llama-3.3-70B** | Official / Uncensored | **Pure `NVFP4`** & `Win32G` | [`Official`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | `36.97` / **`27.95 GiB`** | **RTX 6000 Ada / L40S 48GB** Full-VRAM · **RTX 4090 24GB** 3-Way Hybrid |

- **All 30 Standard GGML GGUF Formats & Official `FITQ 1.0` (`.fitq`)**: Drop in any standard GGUF (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `MXFP4`, `GGML_NVFP4`, `BF16`, ...) or Official `.fitq` checkpoint (such as [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) and [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)) directly — no conversion required.

---

## Quick Start

### 1. Build & Verify (Linux & Windows)

Requires **CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, and a **C++20 compiler** (GCC 13+ / Clang 16+ or MSVC 2022).
Standalone `AdaXceed-Dense` automatically activates `fork/profile.cmake` (`AdaXceed-Dense v0.1.0`, `sm_89` native SASS, `adx` binary alias).

#### Linux (`x86_64`, RTX 40xx / RTX 6000 Ada / L40S)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# Verify version, runtime telemetry policy, CTest suite, and sm_89 kernel parity (0 failures)
./build-cuda/adx --version
./build-cuda/adx arch-matrix
ctest --test-dir build-cuda --output-on-failure
./build-cuda/adx kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell, RTX 40xx WDDM)

```powershell
# Option A: Prebuilt Windows x64 Ada sm_89 binary (v0.1.0)
curl.exe -fL https://github.com/wjsghk7664/AdaXceed-Dense/releases/download/v0.1.0/adx-win64-sm89.exe -o adx.exe
.\adx.exe --version
.\adx.exe kcheck --device 0

# Option B: Build from source
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# Verify version, runtime telemetry policy, CTest suite, and sm_89 kernel parity (0 failures)
.\build-cuda\adx.exe --version
.\build-cuda\adx.exe arch-matrix
ctest --test-dir build-cuda --output-on-failure
.\build-cuda\adx.exe kcheck --device 0
```

### 2. Download a Pre-Quantized Model Bundle

```bash
# Example A — RTX 4090 24GB / 48GB (Pure QAT NVFP4 + DFlash-2 + 50L Vision)
hf download karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/muse_nvfp4

# Example B — 16 GB Consumer Ada (RTX 4060 Ti / 4070 Ti Super / 4080 Super)
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models/muse_win16g

# Example C — 8 GB..24 GB All-Rounder (Gemma 4 12B Pure NVFP4 + DFlash)
hf download karwin7664/BX-Gemma-4-12B-it-NVFP4 --local-dir ./models/gemma4_12b
```

### 3. Run Pure Decode, Pure Prefill, Batch Benchmarks & OpenAI Server

> On Windows PowerShell, replace `./build-cuda/adx` with `.\build-cuda\adx.exe` and `\` with `` ` ``.

```bash
# 1. Pure AR Decode (M=1, no drafter, Best-of-3 on standard sparkDash prompt)
./build-cuda/adx run \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 2. Lossless Single-Request Speculative Pure Decode (DFlash-2, T=0.0 or T=0.7)
./build-cuda/adx run \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 3. Pure Prefill separated from TTFT (4K / 16K / 32K, Best-of-3)
./build-cuda/adx vx-prefill \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --ctx 32832 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 4. Multi-Request Pure Decode & Continuous Batching (sparkDash C=1..16, Bit-Exact Parity)
./build-cuda/adx bench-serve \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --paged-kv-tokens 16384 \
  --ctx 4096 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity --device 0

# 5. OpenAI HTTP/SSE Server + Web UI (Paged Radix KV, Vision, Tool Calling, FP4-KV)
./build-cuda/adx serve \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./models/muse_nvfp4/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode int8 \
  --host 127.0.0.1 --port 8080 --ctx 16384 --no-relax --device 0

# 6. Interactive Terminal REPL (`adx chat`)
./build-cuda/adx chat \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 8192 --device 0
```

---

## `Ada-Dual-8` Architecture & Telemetry-Driven Design

Every scheduling, tile, L2, and accumulation decision in `AdaXceed-Dense` is derived **at runtime from live per-device CUDA telemetry** (`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM vs TCC driver mode, and a **30 us 4-warp live `FP8 f32/f16` MMA cycle-ratio probe**) — **zero GPU card-name string matching**:

1. **Adaptive FP8 Accumulation (`F16Block128` vs `F32Direct`)**:
   - Consumer GeForce RTX 40-Series GPUs throttle `FP8×FP8->FP32` Tensor Core throughput to `0.5×` while running `FP8×FP8->FP16` at **`2×` full rate** (`660.6 TFLOPS` on RTX 4090).
   - At initialization, a 30 us micro-probe measures actual `f32/f16` MMA latency (`1.71×` on RTX 4090). When `>= 1.35`, AdaXceed automatically selects **`F16Block128`** (exact per-128-K-block FP16 accumulation promoted to FP32 with exact block `amax` scaling); on Workstation/Datacenter Ada (`L40S`, `RTX 6000 Ada`), it automatically selects **`F32Direct`**.
2. **Zero-Scratch Fused & L2-Resident `NVFP4 -> FP8 E4M3/128` QMMA (`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`)**:
   - **Batched Decode (`M = 32..511`, `C = 2..16`)**: `k_ada_nvfp4_fused_fp8_gemm_sm89` fuses coalesced `[8×64]` `NVFP4-SP` loads, 1-cycle `PRMT` LUT unpack, `cvt.rn.f16x2.e4m3x2`, `__hmul2`, exact block-128 E2M1 `amax` normalization, and native `sm_89` `cvt.rn.satfinite.e4m3x2.f16x2` directly inside the FP8 Tensor Core mainloop (**`0 B` weight scratch**, **zero strip splits**, **zero register spills** — `94` regs at `64×64`, `128` regs at `128×64`).
   - **Long Prefill (`M >= 512`, `4K..32K`)**: Automatically engages the L2-resident 2-pass `64×128` pipeline (`305 TFLOPS`, `0` spills) whenever `>= 32 MiB` scratch is available, amortizing weight dequantization across `8..16` M-tiles (and falling back seamlessly to Zero-Scratch Fused if VRAM is constrained).
3. **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**:
   - Zero-SMEM, zero-shuffle, zero-`xsum` symmetric `s8` (`m ^ 0x80`) `mma.m16n8k32` INT8 Tensor Core across all 6 `VTQ 1.0` tiers (`64..69`), with `M=1` 2-super-tile/warp (`64 rows/CTA`), adaptive Split-K, and bank-conflict-free SMEM-staged `VTQ -> E4M3/128` prefill.
4. **Full-VRAM Batched CUDA Graphs, Batched Prefill & Adaptive L2 (`src/arch/ada/ada_l2_policy.cuh`, `hybrid_engine.cu`)**:
   - Single-pass `prefill_batch()` across all concurrent prompts, batched Full-VRAM CUDA Graph capture with strict OOM-only eager fallback, `float4`-vectorized 3-in-1 `k_postnorm_res_rmsnorm_f16`, and adaptive L2 strip/persistence windows (`<= 62.5%` L2, `50%` WDDM / `70%` Linux-TCC) across `24 MB..96 MB` Ada L2 caches.
5. **Gemma 4 `head_dim=512` Tensor Core FlashPrefill & Zero-D2H GPU SpecInfer**:
   - `80.5 KiB` `mma.m16n8k16` FlashAttention-2 prefill for Gemma 4 Global layers (`9.74×` faster `FlashAttn_Glob`), GPU Dense Residual SpecInfer (`T=0.7`), and GPU Masked Greedy Argmax (`T=0.0` Grammar-Guided).

---

## Target Ada Hardware Matrix (Telemetry-Driven)

| SKU / Tier | Arch | SMs | VRAM | L2 Cache | Peak BW | FP8 (`f16`-acc) / INT8 | Recommended Recipe |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B NVFP4` + 3-Way Hybrid Offload |
| **RTX 4060 Ti 16GB** *(Verified)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) & `Gemma-4-12B NVFP4` Full-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` Full-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` Full-VRAM |
| **RTX 4090 24GB** *(Verified)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | Full-VRAM `AX-Muse-30B-NVFP4` / `Win16G` / `Gemma-4-12B & 31B` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(full-rate `f32`)* | `Llama-3.3-70B` / `Gemma-4-31B` Full-VRAM (auto `F32Direct`) |

---

## Verified Physical Benchmarks (`sparkDash EN` + `sparkDash-KO`)

All results below were measured on physical **`sm_89`** GPUs (**1× RTX 4090 24GB** full 450 W TDP & **1× RTX 4060 Ti 16GB** full 165 W TDP) with **zero environment variable overrides** (default AUTO), **Best-of-3 excluding warmup (`--reps 3`)**, **`--no-relax` (`lossless=yes`)**, and standardized **`sparkDash (EN)` + `sparkDash-KO`** prompts.

### 1. Pure AR Decode (`M=1`, `T=0.0`, `E[τ]=1.00`) & Pure Prefill (`adx vx-prefill`, `INT8 KV`)

| GPU | Model & Codec | VRAM | Pure AR (`code` / `structured`) | `4K` Prefill | `16K` Prefill | `32K` Prefill |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | `6.24 GiB` | **`33.77 tok/s`** | **`1,512.0`** | **`799.6`** | **`478.5`** |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | `12.48 GiB` | **`19.74 tok/s`** | **`962.9`** | **`941.2`** | **`905.9`** |
| **1× RTX 4090 24GB** | **`Gemma-4-12B` (`NVFP4`)** | `6.24 GiB` | **`106.06` / `108.40 tok/s`** *(99.5% roofline)* | **`6,670.9`** | **`6,435.4`** | **`5,607.4`** |
| **1× RTX 4090 24GB** | **`Muse-30B-Win16G` (`NVFP4+VTQ`)** | `12.48 GiB` | **`62.71` / `62.70 tok/s`** | **`3,896.6`** | **`4,108.5`** | **`3,984.5`** |
| **1× RTX 4090 24GB** | **`AX-Muse-30B-NVFP4` (`Pure QAT NVFP4`)** | `13.89 GiB` | **`55.32` / `55.37 tok/s`** | **`3,755.2`** | **`3,961.4`** | **`3,847.5`** |
| **1× RTX 4090 24GB** | **`Gemma-4-31B` (`Pure NVFP4`)** | `16.10 GiB` | **`44.16` / `44.82 tok/s`** | **`2,841.0`** | **`2,609.7`** | **`2,254.4`** |

### 2. Single-Request Lossless Pure Speculative Decode (`C=1`, `T=0.0` & `T=0.7`, `lossless=yes`)

Free JSON (`json_c1`) and JSON Schema Grammar-Guided (`json_guided_c1`) are measured and reported separately. Values shown as **`tok/s (E[τ])`**.

#### A. 1× RTX 4090 24GB — `Gemma-4-12B` (`NVFP4`) & `Gemma-4-31B` (`NVFP4`) (`DFlash B=16`)

| Suite / Prompt | `Gemma-4-12B` `T=0.0` | `Gemma-4-12B` `T=0.7` | `Gemma-4-31B` `T=0.0` | `Gemma-4-31B` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | **`688.96 (8.50)`** | **`714.52 (9.11)`** | **`448.78 (12.75)`** | **`422.35 (12.14)`** |
| **EN** `code_c1` (`binary_search`) | **`701.34 (8.79)`** | **`679.19 (8.79)`** | **`342.85 (9.81)`** | **`364.24 (10.62)`** |
| **EN** `prose_c1` (hash-map) | `255.75 (3.19)` | `230.17 (2.93)` | `109.00 (3.11)` | `111.00 (3.23)` |
| **EN** `json_c1` (**Free JSON**) | `400.86 (5.00)` | `415.09 (5.31)` | `241.20 (6.89)` | `237.08 (6.89)` |
| **EN** `json_guided_c1` (**Grammar-Guided**) | **`599.05 (8.23)`** | **`561.04 (7.97)`** | `225.07 (6.71)` | `238.92 (7.29)` |
| **KO** `structured_c1` (`1→200`) | **`759.25 (9.44)`** | **`796.94 (10.20)`** | **`500.54 (14.17)`** | **`466.59 (13.42)`** |
| **KO** `code_c1` (`binary_search`) | **`644.67 (8.23)`** | **`664.16 (8.79)`** | **`399.01 (11.59)`** | **`360.91 (10.62)`** |
| **KO** `prose_c1` (hash-map) | `152.38 (1.89)` | `143.67 (1.85)` | `74.55 (2.12)` | `72.00 (2.09)` |
| **KO** `json_c1` (**Free JSON**) | `479.30 (6.07)` | `511.58 (6.71)` | `231.39 (6.71)` | `263.04 (7.73)` |
| **KO** `json_guided_c1` (**Grammar-Guided**) | **`572.63 (7.97)`** | **`634.07 (9.11)`** | `247.92 (7.50)` | `264.58 (8.23)` |

#### B. 1× RTX 4090 24GB & 1× RTX 4060 Ti 16GB — `Muse-30B-Win16G` & `AX-Muse-30B-NVFP4` (`DFlash-2 B=16`)

| Suite / Prompt | 4060 Ti `Win16G` `T=0.0` | 4090 `Win16G` `T=0.0` | 4090 `Win16G` `T=0.7` | 4090 `AX-NVFP4` `T=0.0` | 4090 `AX-NVFP4` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | `226.74 (15.94)` | **`746.99 (15.94)`** | **`739.59 (15.94)`** | **`672.66 (15.94)`** | **`666.81 (15.94)`** |
| **EN** `code_c1` (`binary_search`) | `205.73 (14.50)` | **`664.50 (14.50)`** | **`658.28 (14.50)`** | `504.70 (11.59)` | `528.43 (12.71)` |
| **EN** `prose_c1` (hash-map) | `57.20 (3.98)` | `187.90 (3.98)` | `194.94 (4.18)` | `192.53 (4.55)` | `222.22 (5.31)` |
| **EN** `json_c1` (**Free JSON**) | `108.68 (7.50)` | `357.88 (7.50)` | `436.00 (9.11)` | `313.81 (7.29)` | `389.08 (9.11)` |
| **EN** `json_guided_c1` (**Grammar**) | `113.20 (7.97)` | `382.46 (8.23)` | `405.81 (8.79)` | `355.51 (8.50)` | `365.76 (8.79)` |
| **KO** `structured_c1` (`1→200`) | `227.29 (15.94)` | **`744.36 (15.94)`** | **`738.44 (15.94)`** | **`669.97 (15.94)`** | **`666.75 (15.94)`** |
| **KO** `code_c1` (`binary_search`) | `176.87 (12.43)` | `570.95 (12.43)` | **`656.65 (14.50)`** | **`607.44 (14.50)`** | **`602.77 (14.50)`** |
| **KO** `prose_c1` (hash-map) | `44.16 (3.07)` | `145.89 (3.11)` | `131.85 (2.77)` | `129.82 (3.07)` | `127.02 (2.97)` |
| **KO** `json_c1` (**Free JSON**) | `123.32 (8.50)` | `405.27 (8.50)` | **`462.04 (9.81)`** | `332.34 (7.73)` | **`493.22 (11.59)`** |
| **KO** `json_guided_c1` (**Grammar**) | `112.79 (7.97)` | `357.46 (7.73)` | `418.36 (9.11)` | `321.81 (7.73)` | **`480.40 (11.59)`** |

### 3. Multi-Request Pure Decode Scaling (`C=1..16`, `DFlash`/`DFlash-2` Lossless, `T=0.0`, Best-of-3)

Primary metric is **Pure Decode (`tok/s`)**; `E2E agg` (including prompt prefill) and `TTFT` are reported in parentheses.

| Model & Codec | Workload | GPU | `C=1` Pure Dec | `C=4` Pure Dec | `C=8` Pure Dec | `C=16` Pure Dec (`E2E agg`) | `E[τ]` / `parity` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`AX-Muse-30B-NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `665.46` | **`1,516.04`** | **`2,282.17`** | **`2,664.43 tok/s`** *(`1,798.7`, TTFT `45.9 ms`)* | `15.94` / **`16/16`** |
| **`AX-Muse-30B-NVFP4`** | **`code_c16`** | **1× RTX 4090** | `535.47` | **`828.40`** | **`1,221.76`** | **`1,519.90 tok/s`** *(`1,093.4`)* | `10.92` / `10/16` |
| **`Muse-30B-Win16G`** | **`structured_c16`** | **1× RTX 4090** | `734.86` | **`1,801.86`** | **`2,185.89`** | **`2,483.10 tok/s`** *(`1,741.6`)* | `15.94` / **`16/16`** |
| **`Muse-30B-Win16G`** | **`code_c16`** | **1× RTX 4090** | `636.73` | **`751.58`** | **`1,036.54`** | **`1,289.26 tok/s`** *(`985.2`)* | `9.71` / `9/16` |
| **`Muse-30B-Win16G`** | **`structured_c16`** | 1× RTX 4060 Ti 16G | `224.56` | `349.26` | `408.57` | **`521.86 tok/s`** | `15.94` / **`16/16`** |
| **`Gemma-4-12B NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `641.27` | **`1,226.73`** | **`1,801.08`** | **`2,081.28 tok/s`** *(`1,978.0`, TTFT `6.9 ms`)* | `9.29` / **`16/16`** |
| **`Gemma-4-12B NVFP4`** | **`code_c16`** | **1× RTX 4090** | `587.20` | **`753.79`** | **`1,052.24`** | **`1,050.09 tok/s`** *(`1,006.2`)* | `5.82` / `6/16` |
| **`Gemma-4-31B NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `432.14` | **`837.71`** | **`1,107.84`** | **`1,224.97 tok/s`** *(`1,131.4`, TTFT `18.0 ms`)* | `13.25` / **`16/16`** |
| **`Gemma-4-31B NVFP4`** | **`code_c16`** | **1× RTX 4090** | `306.17` | **`455.38`** | **`576.80`** | **`481.92 tok/s`** *(`456.3`)* | `6.34` / `5/16` |

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Part of the **CUDAXceed** family alongside [`AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) (`sm_80`/`sm_86`) and [`BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) (`sm_120a`/`sm_121a`).
