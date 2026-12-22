# CUDAXceed

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="#architecture--model-support-matrix"><img src="https://img.shields.io/badge/GPUs-Pascal..Blackwell%20sm__61..sm__121a-76B900.svg" alt="GPUs: sm_61..sm_121a" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#the-xceed-ecosystem-hub-and-spoke-architecture"><img src="https://img.shields.io/badge/Scope-MoE%2FHybrid%20%2B%20Universal%20Dense%2FVLM-0D9488.svg" alt="MoE/Hybrid + Universal Dense/VLM" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Platforms-Linux%20x64%2FARM64%20%7C%20Windows%20x64-6366F1.svg" alt="Platforms" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>The unified C++20/CUDA upstream inference engine for the entire Xceed ecosystem — spanning NVIDIA Pascal (<code>sm_61</code>) through Blackwell (<code>sm_121a</code>), and both Frontier MoE/Hybrid and Universal Dense/VLM models under one canonical <code>vx</code> suite.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#architecture--model-support-matrix">Support Matrix</a> &nbsp;·&nbsp;
  <a href="#the-xceed-ecosystem-hub-and-spoke-architecture">Ecosystem</a> &nbsp;·&nbsp;
  <a href="#unified-engine-capabilities">Capabilities</a> &nbsp;·&nbsp;
  <a href="#verified-multi-architecture-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#pre-quantized-companion-model-hub">Model Hub</a> &nbsp;·&nbsp;
  <a href="#documentation-map">Docs</a>
</p>

---

**CUDAXceed** is the central upstream hub where all specialized **`*Xceed`** (full MoE + Dense) and **`*Xceed-Dense`** (Dense/VLM-only) engines are profiled, built, and merged back.

- **One Canonical Binary Suite (`vx`)**:
  - `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, and `vx-tier` inspect, plan, chat, serve, and benchmark **MoE/Hybrid** (`qwen4exp`, `mistral5`, `gemma4`, `ds41`).
  - Also routes **Universal Dense/VLM** (`Muse-Glimmer`, `Gemma 2/3/4 Dense`, `Llama 3/3.3`, `Qwen 2.5/3`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`).
  - Lightweight `*-Dense` fork profiles exclude all MoE translation units and emit `vx` alongside `vxd` / `axd` / `adx` / `bxd` compatibility aliases.
- **Always-Runnable 2-Tier Execution Guarantee**:
  - Multi-architecture packs (`volta`, `ampere`, `ada`, `blackwell`) compile into one fat binary and dispatch at runtime by detected SM.
  - A universal `portable` CUDA pack runs unspecialized models out-of-the-box (`✅ Portable Compat`) until fork kernels merge upstream (`⭐ Native Specialized`).
- **Zero External Runtime Frameworks**:
  - Self-contained C++20/CUDA Tensor Core PTX/SASS (`HMMA.884`, `m16n8k16`/`m16n8k32` `IMMA`, Ada full-rate `FP8 E4M3/128` QMMA, 5th-gen `mxf4nvf4` `NVFP4`) + 3-tier `VRAM ↔ RAM ↔ NVMe SSD` offload.
  - Lossless speculative decoding (`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`Suffix 2.0`) and production OpenAI / Anthropic / Ollama HTTP serving.

> [!NOTE]
> **Scope Boundary**: Video diffusion inference (**[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)** for Wan 2.1/2.2) is intentionally maintained as a standalone repository outside the LLM/VLM core.

---

## Quick Start

### 1. Build

#### Linux (`x86_64`, CUDA 12.8/12.9 or CUDA 13.x, GCC 13+ or Clang 17+)

```bash
# Unified all-architecture hub build (auto-enables all arch packs supported by your nvcc:
# CUDA 12.8/12.9 covers sm_61..sm_121a incl. Volta sm_70; CUDA 13.x covers sm_75..sm_121a)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Fast local-GPU developer build (compiles only for your locally attached GPU)
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON -DVX_WERROR=ON
cmake --build build-native -j

# Build any specialized fork profile (or lightweight Dense-only profile emitting vx + vxd/axd/adx/bxd)
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-dense -j

# Host-only build & full unit test suite (20/20 CTests, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### NVIDIA DGX Spark (`aarch64` / ARM64, GB10 `sm_121a` 128 GB Unified Memory, CUDA 12.9+)

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real -DVX_WERROR=ON
cmake --build build-spark -j
```

#### Windows (`x64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 or 13.x)

```powershell
# Run from "x64 Native Tools Command Prompt for VS 2022" (with nvcc on PATH)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real" -DVX_WERROR=ON
cmake --build build-cuda --parallel 8

# Host-only unit tests (20/20 CTests)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker (Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 Multi-Arch)

```bash
docker build -t cudaxceed:latest .
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080
```

### 2. Verify Support Matrix, Kernels & Prompt Integrity

```bash
# Print compiled Architecture x Model support matrix (add --live for per-GPU routes, or --json -)
./build-cuda/vx arch-matrix --live

# Synthetic GPU kernel self-checks (MoE/Core + Universal Dense/VLM — 0 failures expected)
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Standardized sparkDash / sparkDash-KO prompt checksums (72/72 files)
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. Pull & Run Any Model Family Under `vx`

#### A. MoE & Hybrid Models (`Qwen4-35B`, `Qwen3.8-Flash-Next 125.7B`, `Mistral 5 95B`, `Gemma 4 26B-A4B`)

```bash
# List GPU-VRAM-aware presets & pull Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 drafter
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# Probe local GPUs & inspect VRAM/offload plan + active execution tier
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# Interactive chat (strict lossless greedy)
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama server (Auto Pure-PCIe / NVLink TP+EP + Zero-Copy DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# Pure prefill benchmark (TTFT-separated, f16 KV; opt-in hi-throughput prefill kernels)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# Optional: Explicit kernel opt-in/disable examples (e.g., HOBBIT mixed precision or disabling dense2)
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. Universal Dense & VLM Models (`Muse-Glimmer-30B`, `Gemma 4 12B/31B`, `Qwen3-32B`, `Llama-3.3-70B`)

`vx inspect`, `vx plan`, and `vx serve` automatically detect Dense `.fitq` and `.gguf` models and route them to the integrated `DenseBackend`.

Invoke `vx dense <subcmd>` directly for Dense-specific tools such as `bench-serve`, `quantize`, and `vision-check`:

```bash
# Auto-routed unified OpenAI server (supports .fitq, FITQ-128, VTQ 1.0, Blackwell NVFP4, & standard GGUF)
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# Dedicated Dense CLI: Continuous Batching, 4-bit FP4-KV, Vision VLM, and Multi-GPU
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080
```

#### C. `DeepSeek-V4.1-Flash` (`ds41` CED MoE + Engram + DSpark)

```bash
# Zero-conversion raw HuggingFace SafeTensors directory, VTQ GGUF v3, or .vxds shards
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080

# Optional distributed auxiliary worker node (RDMA / TCP)
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

```powershell
# Windows PowerShell serving example
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve `
  .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## Architecture × Model Support Matrix

Query the exact compiled matrix of your local binary at any time with **`vx arch-matrix`** (or `vx arch-matrix --json -`):

| Model Family (Representative Models) | Volta (`sm_70`: V100 / Titan V) | Ampere (`sm_80/86`: A100 / CMP 170HX / RTX 30) | Ada (`sm_89`: RTX 4060–4090 / L40S / RTX 6000 Ada) | Blackwell (`sm_100a/120a/121a`: RTX 50 / PRO 6000 / DGX Spark) | Turing · Hopper (`sm_75/90a`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Universal Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama 3/3.3 70B, Qwen 2.5/3 32B, Phi-3/4, EXAONE)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, `TP=2`, 50L Vision | ⭐ **Native Specialized**<br>`FITQ 1.0` & `FITQ-128` `IMMA`, 3-Way Hybrid, Batched `DFlash-2` | ⭐ **Native Specialized**<br>`Ada-Dual-8`: `AdaPair-S8` IMMA + Full-Rate `FP8 E4M3/128` + Adaptive L2 | ⭐ **Native Specialized**<br>5th-gen `NVFP4` (`mxf4nvf4`), `W4A4`/`MXFP8`, ARM64 UMA | ✅ **Portable Compat**<br>Universal GGUF & dequant TC/SIMT |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, 3-Tier, `DFlash2`/`MTP` | ⭐ **Native Specialized**<br>`FITQ-128` `IMMA`, PCIe/NVLink `TP+EP`, `1×RAM mmap` | ⭐ **Native Specialized**<br>`Ada-Dual-8`: IMMA `FITQ`/`VTQ` + Adaptive L2 Persistence | ✅ **Portable Compat**<br>🔜 *Sequential `BlackwellXceed` `NVFP4` MoE rollout* | ✅ **Portable Compat**<br>Universal TC / `__dp4a` fallback |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B-A7B-Preview)* | ⭐ **Native Specialized**<br>`VTQ 1.0` `HMMA.884`, Asymmetric `TP(N)+EP(N+K)` | ⭐ **Native Specialized**<br>`FITQ 1.0` `128×128 IMMA`, `LL128-F16` Host-Ring | ⭐ **Native Specialized**<br>IMMA `FITQ 1.0` + Adaptive L2 Persistence | ✅ **Portable Compat**<br>🔜 *Sequential `BlackwellXceed` `NVFP4` rollout* | ✅ **Portable Compat**<br>Universal FP16/dequant fallback |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ✅ **Portable Compat**<br>🔜 *Sequential `VoltaXceed` `VTQ` rollout* | ⭐ **Native Specialized**<br>Native `sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ⭐ **Native Specialized**<br>Native `sm_89` SWA+Global `K==V` + `DFlash B=16` + Adaptive L2 | ✅ **Portable Compat**<br>🔜 *Sequential `BlackwellXceed` `NVFP4` rollout* | ✅ **Portable Compat**<br>Universal FP16/dequant fallback |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **Native Specialized**<br>`HMMA.884` Reg-FP8/MXFP4, Zero-Serial Multi-GPU | ✅ **Portable Compat**<br>🔜 *Sequential `AmpereXceed` `IMMA`/FP4 rollout* | ✅ **Portable Compat**<br>Universal CUDA fallback | ✅ **Portable Compat**<br>🔜 *Sequential `BlackwellXceed` Native `MXFP4` rollout* | ✅ **Portable Compat**<br>Universal CUDA fallback |

- **⭐ `Native Specialized` (`native_specialized`)**:
  - Dedicated Tensor Core PTX/SASS (`HMMA.884` Volta, `m16n8k16`/`m16n8k32` `IMMA` + `cp.async` Ampere, `Ada-Dual-8` `AdaPair-S8` IMMA + full-rate `FP8 E4M3/128` QMMA Ada, 5th-gen `kind::mxf4nvf4` `NVFP4` Blackwell).
  - Paired with hardware-matched codecs (`VTQ 1.0` / `FITQ 1.0` / `FITQ-128` / `NVFP4`).
- **✅ `Portable Compat` (`portable_compat`)**:
  - Runs out-of-the-box (`vx inspect`, `vx plan`, `vx chat`, `vx serve`, `vx bench`) via `src/arch/portable/` universal CUDA kernels and warp-shuffle fallbacks.
  - Dedicated SM specializations roll out sequentially per fork and merge upstream; startup logs and `vx plan --notice` report the active tier transparently.

---

## The Xceed Ecosystem: Hub-and-Spoke Architecture

Every specialized fork builds directly from this upstream source tree via two orthogonal CMake axes: **`CX_ARCH_PACKS`** (microarchitecture packs) × **`CX_MODEL_SCOPE`** (`all` vs `dense`).

Select any profile with `-DCX_FORK_PROFILE=<name>` or a 5-line `fork/profile.cmake`; fork kernel optimizations merge directly back into `src/arch/<pack>/` with zero conflicts.

```mermaid
flowchart TD
  HUB["CUDAXceed — Upstream Hub\nsm_61..sm_121a · MoE/Hybrid + Dense/VLM\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["Full MoE + Dense Fork Profiles (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · VTQ 1.0 · HMMA.884"]
    AX["AmpereXceed\nsm_80/86 · FITQ · IMMA"]
    ADX_M["AdaXceed Profile\nsm_89 · Ada-Dual-8 (IMMA+FP8)"]
    BX["BlackwellXceed Profile\nsm_100a/120a/121a · NVFP4"]
  end

  subgraph DENSE["Lightweight Dense/VLM Fork Profiles (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vx + vxd)\nsm_70 · VTQ 1.0 · 50L VLM"]
    AXD["AmpereXceed-Dense (vx + axd)\nsm_80/86 · FITQ 1.0 · 3-Way Hybrid"]
    ADXD["AdaXceed-Dense (vx + adx)\nsm_89 · Ada-Dual-8 · Adaptive L2"]
    BXD["BlackwellXceed-Dense (vx + bxd)\nsm_120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["Companion Quantization & Tuning Ecosystem"]
    T1["VTQ · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & AX & ADX_M & BX
  HUB --> VXD & AXD & ADXD & BXD
  VX -. "kernel merge-back" .-> HUB
  AX -. "kernel merge-back" .-> HUB
  ADX_M -. "kernel merge-back" .-> HUB
  BX -. "kernel merge-back" .-> HUB
  VXD & AXD & ADXD & BXD -. "src/dense/ sync" .-> HUB
  T1 --- HUB
```

### Ecosystem Repositories & Built-In Fork Profiles

| Project / Fork Profile | Public Repository | Target GPU Architecture | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | Emitted Binaries |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *(default hub)* | [`wjsghk7664/CUDAXceed`](https://github.com/wjsghk7664/CUDAXceed) | All nvcc-supported SMs (`sm_61..sm_121a`) | `all` *(auto-filtered)* | `all` *(MoE + Dense)* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **`voltaxceed`** | [`wjsghk7664/VoltaXceed`](https://github.com/wjsghk7664/VoltaXceed) | Volta `sm_70` *(V100 / Titan V, CUDA 12.8–12.9)* | `volta;portable` | `all` | `vx` *(+ suite)* |
| **`amperexceed`** | [`wjsghk7664/AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed) | Ampere `sm_80;sm_86` *(A100 / CMP 170HX / RTX 30)* | `ampere;portable` | `all` | `vx` *(+ suite)* |
| **`adaxceed`** | Built-in profile (`-DCX_FORK_PROFILE=adaxceed`) | Ada `sm_89` *(RTX 4060–4090 / L40S / RTX 6000 Ada)* | `ada;ampere;portable` | `all` | `vx` *(+ suite)* |
| **`blackwellxceed`** | Built-in profile (`-DCX_FORK_PROFILE=blackwellxceed`) | Blackwell `sm_100a;sm_120a;sm_121a` *(B200 / RTX 50 / Spark)* | `blackwell;ampere;portable` | `all` | `vx` *(+ suite)* |
| **`voltaxceed-dense`** | [`wjsghk7664/VoltaXceed-Dense`](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta `sm_70` *(Dense/VLM only)* | `volta;portable` | `dense` *(no MoE TUs)* | `vx` + `vxd` alias |
| **`amperexceed-dense`** | [`wjsghk7664/AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere `sm_80;sm_86` *(Dense/VLM only)* | `ampere;portable` | `dense` *(no MoE TUs)* | `vx` + `axd` alias |
| **`adaxceed-dense`** | Built-in profile (`-DCX_FORK_PROFILE=adaxceed-dense`) | Ada `sm_89` *(Dense/VLM only)* | `ada;ampere;portable` | `dense` *(no MoE TUs)* | `vx` + `adx` alias |
| **`blackwellxceed-dense`** | [`wjsghk7664/BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell `sm_120a;sm_121a` *(Dense/VLM only)* | `blackwell;ampere;portable` | `dense` *(no MoE TUs)* | `vx` + `bxd` alias |

**Companion Tooling**:

- [`VTQ`](https://github.com/wjsghk7664/VTQ) (Volta Quadpair codec & encoder) · [`fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) (`FITQ 1.0` `.fitq` quantizer)
- [`fitq-engram-assembler`](https://github.com/wjsghk7664/fitq-engram-assembler) (Engram table assembler) · [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) (V100 clock/TDP utility)
- [`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion) *(independent video diffusion engine)*

---

## Unified Engine Capabilities

| Pillar | Summary of Built-In Capabilities |
| :--- | :--- |
| **44+ Weight Formats & Native Codecs** | Volta `VTQ 1.0`, Official `FITQ 1.0`, `FITQ-128`, Blackwell `NVFP4`/`MXFP4`/`MXFP8`, `NL3`/`NL4`, 30+ GGUF, raw SafeTensors |
| **Lossless Speculative Decoding & Quality** | Lossless default (`--mode default`), `DFlash`/`DFlash-2`/`DMTP`/`MTP`/`DSpark`/`Suffix 2.0`, Grammar Jump-Forward, `--lang-guard` |
| **3-Tier Memory, KV Cache & Multi-GPU** | `VRAM ↔ RAM ↔ NVMe`, 3-Way Hybrid, 1× `mmap`, PCIe/NVLink `TP+EP`/`PP`/`Hybrid`, 7 KV modes, Paged FP4 KV, `HiCache` |
| **Production Serving & Multimodal VLM** | OpenAI / Anthropic / Ollama / Prometheus APIs, 32-slot Batching, 27L/50L Vision, Runtime LoRA, Live Hot-Swap |

- **44+ Weight Formats & Native Codecs**:
  - **Volta `VTQ 1.0`** (`VTQ_T2..T5`, GGML `64..69`), **Official `FITQ 1.0`** (`.fitq` zero-swizzle), **`FITQ-128`** (`58..63`), and **`NL3`/`NL4`**.
  - **Blackwell 5th-gen `NVFP4` (`mxf4nvf4`) / `MXFP4` / `MXFP8`**, **30+ standard GGUF K/IQ quants** (`Q2_K`..`Q8_0`, `IQ1_S`..`IQ4_XS`, `F16`, `BF16`, `F32`).
  - **0-conversion raw HuggingFace SafeTensors** plus `.vxds` for `ds41`.
- **Lossless Speculative Decoding & Quality**:
  - **100% lossless default** (`--mode default`, `relax=0.0`) with **`DFlash` / `DFlash-2` (`B=16`)**, **`DMTP` (`B=16`)**, **Native `MTP`**, and **`DSpark` (`ds41`)**.
  - **Suffix Decoding 2.0** (`0 MB` drafter VRAM) and **Lossless Grammar Jump-Forward** (`+22–24%` Guided JSON).
  - Optional 5-domain adaptive relax (`--mode fast`), prompt-aware **`--lang-guard`** (`auto`/`auto-en`/`auto-ko-only`), **`--ko-en-penalty`**, `Top-N-Sigma`, `XTC`, and `DRY`.
- **3-Tier Memory, KV Cache & Multi-GPU**:
  - **3-Tier Moving Market** (`VRAM ↔ Pinned/mmap RAM ↔ NVMe SSD`) and **3-Way Dense Hybrid** (`Static VRAM || Async PCIe DMA || Multi-NUMA AVX2`).
  - **1× RAM zero-copy `mmap` offload (`VX_MMAP_OFFLOAD=auto`)** and persistent requant cache (**`VX_RQ_CACHE=1`**).
  - Multi-GPU: **Pure-PCIe & NVLink `TP+EP`**, **Asymmetric `TP(N)+EP(N+K)`**, **`PP`**, and **`Hybrid`**.
  - KV Cache: **7 KV modes** (`f32`/`f16`/`k32`/`k16v8`/`i8`/`k8v4`/`q4+1-bit QJL`), **Dynamic Paged Radix KV + 4-bit `NVFP4+FWHT-32` KV**, and **`HiCache` L2 RAM / L3 NVMe**.
- **Production Serving & Multimodal VLM**:
  - **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/lora`, `/v1/models/swap`) and **Anthropic** (`/v1/messages`, `/count_tokens`).
  - **Ollama** (`/api/chat`, `/api/generate`, `/api/tags`) and **Prometheus** (`/metrics`).
  - **32-slot Continuous Batching**, **Multimodal Vision** (`27L` Gemma 4 SigLIP, `50L` Muse Vision, `mmproj`), **Runtime LoRA**, and **Live Hot-Swap**.
  - Native reasoning and tool dialects across Qwen, Mistral Tekken v15, Gemma 4, and DeepSeek.

---

## Heterogeneous Multi-GPU Execution (Intra-Arch & Cross-Arch)

CUDAXceed runs **mixed-GPU rigs** without ever downgrading newer or faster cards to the lowest common denominator:

- **Supported Mixed-GPU Rigs**:
  - **Same-Generation Mixes**: `RTX 3090 + RTX 3060`, `A100 + RTX 3090`, `V100 32 GB + 16 GB`.
  - **Cross-Generation Mixes**: `RTX 5090 sm_120a + RTX 3090 sm_86`, `A100 sm_80 + V100 sm_70`, `RTX 4090 + RTX 3060`.
- **Independent Per-GPU Optimal Routing (`RankRoute` + `PerDeviceOnce`)**:
  - Every GPU independently resolves its own compiled arch pack (`blackwell` / `ada` / `ampere` / `volta` / `portable`), Tensor Core MMA path, and `cp.async` stage depth.
  - Configures per-SM opt-in shared memory (`164 KB` `sm_80`, `100 KB` `sm_86`, `99 KB` `sm_120a`, `96 KB` `sm_70`) with zero shared static caches (CI lint `vx-no-global-cuda-static`).
- **Four Heterogeneous Execution Topologies (`--gpu-mode` / `--parallel` + `--gpu-share`)**:
  - **`peer` (Primary + Peer Expert Tier)**: Keeps Dense layers, KV cache, LM head, `DFlash2` drafter, and hottest MoE experts on the Primary GPU.
    - Dedicates `100%` of secondary GPU VRAM to warm experts with zero-hit skip — auto-selected on strongly asymmetric mixes (`RTX 5090 + RTX 3060`, `A100 + T4`).
  - **`tp_ep` (Asymmetric EP + TP)**: Water-fills MoE experts proportionally across each GPU's post-dense VRAM and speed (or `--gpu-share 70:30` / `VX_GPU_SHARE`).
    - Achieves `100%` VRAM residency on asymmetric pairs (`24 GB + 12 GB`) where uniform `50/50` overflows the smaller card.
  - **`pp` / `split` (Heterogeneous Pipeline Parallelism)**: Independent per-GPU VRAM budgets and 2-pass `VRAM × BW` DP balance layer latency over portable pinned async bounce buffers.
    - Example (`Llama-3.3-70B`): `RTX 5090` 55L @ `12.2 ms` + `RTX 3090` 25L @ `12.3 ms`.
  - **`hybrid`**: Combines PCIe prefix stages with an NVLink `TP+EP` island (`RTX 3090 PCIe + 2× V100 NVLink`).
- **Cross-Arch & IOMMU-Safe Interconnect (`PeerLinkPolicy`)**:
  - Restricts direct BAR1 P2P to verified same-arch native-atomic NVLink cliques.
  - Routes cross-arch and PCIe IOMMU pairs through zero-sync mapped host rings with safe IEEE `FP16`/`FP32` wire types.

```bash
# Inspect live per-GPU independent arch-pack routes & pairwise link policy
./build-cuda/vx arch-matrix --live

# Dry-run heterogeneous Dense planning across any preset card mix (even on CPU-only hosts)
./build-cuda/vx dense plan --preset llama3-70b --card rtx5090-32g,rtx3090-24g --ctx 8192 --drafter-mib 0

# Serve MoE across a mixed rig (auto-picks Peer / Asymmetric TP+EP / Hybrid / PP, or force mode & share)
./build-cuda/vx serve /path/to/model.gguf --stages 0,1 --gpu-mode peer --gpu-share 75:25 --port 8080

# Serve Universal Dense across mixed GPUs with explicit workload share
./build-cuda/vx dense serve --model /path/to/model.fitq --devices 0,1 --gpu-share 70:30 --port 8080
```

---

## Verified Multi-Architecture Benchmarks

All decode numbers are measured on physical, full-TDP hardware with the standardized **`sparkDash` (EN) + `sparkDash-KO`** suites ([`benchmarks/prompts/`](benchmarks/prompts/README.md)).

- **Decode**: Reported as **Best-of-3 excluding warmup** with **`100%` lossless verification** (`--no-relax`, `invariance_mismatches = 0`) unless labeled relaxed.
- **Pure Prefill**: Measured TTFT-separated via `vx-prefill`.

### Cross-Architecture Flagship Highlights (At a Glance)

| Architecture & Hardware | Model & Codec | Lossless Decode (`T=0.0`) | `T=0.7` / Multi-User Highlight | Pure Prefill (`4K / 16K / 32K`) |
| :--- | :--- | ---: | :--- | ---: |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Muse-Glimmer-1.5-30B`<br>*Pure `NVFP4` (`14.61 GiB`)* | **`1,034.5 tok/s`**<br>*(`DFlash-2` lossless)* | `DGX Spark GB10` (`sm_121a`): **`172.6 tok/s`** | Full-VRAM 5th-gen `NVFP4` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Gemma 4 31B Dense`<br>*Pure `NVFP4` (`16.10 GiB`)* | **`776.3 tok/s`**<br>*(`DFlash` lossless, `256K`)* | `16GB` `Win16G`: **`261.0`** · `12GB` `Win12G`: **`228.4 tok/s`** | Full-VRAM 5th-gen `NVFP4` |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB` | `Muse-Glimmer-1.5-30B`<br>*`Win16G` `NVFP4+VTQ` (`Ada-Dual-8`)* | **`744.7 tok/s`**<br>*(EN/KO `744.2`, AR **`61.9`**)* | `C=16` pure decode **`1,463.9 tok/s`** *(R3 `1,467.4`, `16/16` parity)* · `T=0.7` **`737.5`** | **`3,723 / 3,957 / 3,835`** |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB` | `Gemma-4-12B-it`<br>*Pure `NVFP4` (`6.24 GiB`, `D=512` TC)* | **`676.3 tok/s`** *(Code)*<br>*(Guided JSON **`535.2`**, AR **`101.6`**)* | `T=0.7` GPU SpecInfer: Code **`656.1`** (`4.11×`) · Free JSON **`509.2`** (`4.59×`) | **`6,519 / 6,374 / 5,566`** |
| **Ada `sm_89`**<br>`1× RTX 4060 Ti 16GB` | `Muse-30B-Win16G` &<br>`Gemma-4-12B NVFP4` *(Budget Ada)* | **`227.3 tok/s`** *(Muse KO, AR `19.7`)*<br>**`230.2 tok/s`** *(Gemma, AR `33.8`)* | `C=16` pure decode **`521.9 tok/s`** (`16/16` parity) · `T=0.7` Muse KO **`225.6`** | **`963 / 941 / 906`** *(30B)*<br>**`1,512 / 800 / 479`** *(12B)* |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw` (`DFlash2`/`DMTP`)* | **`799.8 tok/s`**<br>*(`E[τ]=9.85`, 1× `697.1`)* | `C=8` **`1,314 tok/s`** · `T=0.7` Code **`698.3 tok/s`** | **`18,237 / 18,952 / 18,809`** |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen3.8-Flash-Next 125.7B`<br>*`FITQ-4.2bpw` (`DFlash2`)* | **`552.5 tok/s`**<br>*(`E[τ]=13.5`, 1× `453.7`)* | `C=8` **`819.6 tok/s`** · `T=0.7` Code **`475.6 tok/s`** | **`10,421 / 11,888 / 11,811`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw` (`100%` VRAM)* | **`639.3 tok/s`**<br>*(KO Struct, EN `636.6`)* | `C=8` **`905.6`** *(ov `1,074.8`)* · `T=0.7` **`526.3 tok/s`** | **`8,947 / 7,957 / 7,674`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Muse-Glimmer-1.5-30B`<br>*Official `FITQ 1.0` (`4.5bpw`)* | **`527.6 tok/s`**<br>*(EN, KO `525.4`, AR `45.6`)* | **`C=16` `1,305.3` E2E / `1,929.7` pure dec** (`16/16` parity) | **`2,527 / 2,376 / 2,223`** |
| **Ampere `sm_86`**<br>`2× RTX 3090 24GB` *(PCIe)* | `Mistral 5 95B`<br>*Official `FITQ 1.0` (`4.0bpw`)* | **`222.8 tok/s`**<br>*(10-prompt avg `162.5`)* | `T=0.7` 10-prompt avg **`140.7 tok/s`** *(no NVLink)* | **`4,248 / 4,112 / 3,649`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *(Win)* | `Qwen4-35B` (`4.2bpw`) &<br>`Muse-30B` (`4.5bpw` Hybrid) | **`256.3 tok/s`** *(MoE)*<br>**`80.7 tok/s`** *(30B Dense)* | `C=8` (`2.2bpw` MoE): **`1,032.3 tok/s`** on 12 GB! | **`2,843 / 2,658`** *(MoE)*<br>**`535–599`** *(30B Dense)* |
| **Volta `sm_70`**<br>`4× V100-16GB NVL2` *(Stock)* | `Qwen4-35B-A3B`<br>*`VTQ 1.0` (`5.1bpw`)* | **`742.0 tok/s`**<br>*(`E[τ]=9.33`, 1× `391.6`)* | `6× V100` `4+2` (300W TDP tuned): **`886.3`** lossless / **`1,002.3`** relax | **`14,531 / 13,756 / 13,525`** |
| **Volta `sm_70`**<br>`4× / 6× V100-16GB` *(Stock)* | `Flash-Next 120B` (`3.4bpw`) &<br>`Mistral 5 95B` (`5.1bpw`) | **`405.1 tok/s`** *(120B)*<br>**`267.8 tok/s`** *(95B 6×)* | `T=0.7` **`382.6`** *(120B)* · **`223.0`** *(95B 5× Asym)* | **`6,702 / 6,534 / 6,178`**<br>**`5,242 / 4,827 / 4,603`** |
| **Volta `sm_70`**<br>`1× / 2× V100-16GB` *(Stock)* | `Muse-30B` (`4.1bpw`) · `Gemma 4`<br>`12B`/`31B` · `Llama-3.3-70B` | **`362.9`** *(1× Muse)*<br>**`482`** *(2× NVL TP=2)* | `2×` Batch **`962`** · `Gemma 12B` **`490.6`** · `31B` **`247.7`** · `70B` **`63.4`** | Native `VTQ` `HMMA.884` |

<details>
<summary><b>Deep Dive 1 — Ampere (<code>sm_80</code> A100 · <code>sm_86</code> RTX 3090 &amp; RTX 3060) Detailed Tables</b></summary>

#### A. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, All-HBM)

| Model & Codec | Workload (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) |
| :--- | :--- | ---: | ---: |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | EN / KO Struct (`T=0.0`, lossless) | **799.8** / **796.0 tok/s** | **697.1** / 667.1 tok/s |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | EN / KO Code (`T=0.0`, lossless) | **788.2** / **764.9 tok/s** | **710.2** / 641.1 tok/s |
| **`Qwen4-35B-A3B`** (`DMTP B=16`) | EN Code / EN Prose (`T=0.7`, lossless) | **698.3** / **370.8 tok/s** | **590.9** / **305.6 tok/s** |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | Multi-User `C8` Struct (8 users) | **1,314 / 1,275 tok/s** | **946.9 / 913.2 tok/s** |
| **`Qwen4-35B-A3B`** (`vx-prefill`) | Pure Prefill `4K / 16K / 32K` (`pf_hi,pf_far`) | **18,237 / 18,952 / 18,809** | **13,247 / 14,028 / 14,176** |
| **`Flash-Next 125.7B`** (`FITQ-128`) | EN / KO Struct (`T=0.0`, lossless) | 530.1 / **552.5 tok/s** | 429.1 / **453.7 tok/s** |
| **`Flash-Next 125.7B`** (`FITQ-128`) | Multi-User `C8` Struct (8 users) | **819.6 / 782.8 tok/s** | **531.0 tok/s** *(4.2bpw)* |
| **`Flash-Next 125.7B`** (`vx-prefill`) | Pure Prefill `4K / 16K / 32K` (`4.2bpw`) | **10,421 / 11,888 / 11,811** | **7,106 / 8,261 / 8,361** |

#### B. Consumer & Workstation Ampere (`1× / 2× RTX 3090 24GB` & `1× RTX 3060 12GB` Windows WDDM)

- **`1× RTX 3090 24GB` — `Qwen4-35B-A3B FITQ-4.2bpw` (`100%` VRAM, Strict Lossless)**:
  - `T=0.0` Decode: EN/KO Struct **`636.6 / 639.3`**, EN/KO Code **`493.6 / 605.0`**, EN/KO Prose **`222.9 / 230.8`**, Free/Guided JSON **`393.2 / 370.2 tok/s`**.
  - `T=0.7` & Batch: DMTP EN/KO Code **`462.3 / 526.3 tok/s`** · `C=8` Multi-User **`905.55 tok/s`** *(overlap `1,074.83`)*.
  - `v0.5.1` IMMA Pure Prefill (`F16 KV`): `4K/16K/32K` **`8,947.0 / 7,957.1 / 7,674.1 tok/s`**.
- **`1× RTX 3090 24GB` — `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw` (`15.70 GiB` Full-VRAM, Universal Dense)**:
  - `C=1` Lossless `DFlash-2`: **`527.56` EN / `525.42` KO tok/s** · Pure AR **`45.62 tok/s`** (`85.9%` DRAM roofline).
  - Continuous Batching `C=16`: **`1,305.26 tok/s` E2E / `1,929.65 tok/s` pure decode** (`parity=16/16`).
  - 4-bit `NVFP4+FWHT-32` Paged Radix KV (`243.1 MiB` @ 16K): `C=8` **`716.98 tok/s`** · Pure Prefill `4K/16K/32K` **`2,527.2 / 2,375.8 / 2,223.2 tok/s`**.
- **`2×` / `1× RTX 3090` — `Mistral 5 95B FITQ 1.0 4.0bpw` (Pure-PCIe `TP+EP`, Zero NVLink)**:
  - `2×` Pure Prefill `4K/16K/32K`: **`4,247.5 / 4,111.9 / 3,649.3 tok/s`**.
  - `2×` Lossless MTP: `T=0.0` 10-prompt avg **`162.5 tok/s`** (peak **`222.8`** EN / **`211.0`** KO Struct, `E[τ]=5.08`); `T=0.7` avg **`140.7 tok/s`**.
  - `1×` (40% VRAM + AVX2): `4K/16K/32K` **`3,143.0 / 3,092.9 / 2,979.7 tok/s`** · MTP `T=0.0` peak **`176.4 tok/s`**.
- **`1× RTX 3060 12GB` (Windows WDDM Offload, Strict Lossless)**:
  - `Qwen4-35B FITQ-4.2bpw` (`T=0.0`): EN/KO Struct **`255.0 / 256.3`**, Code **`157.8 / 218.7`**, Prose **`99.8 / 83.5`**, Guided JSON **`151.6 / 167.0 tok/s`**.
  - `Qwen4-35B` (`T=0.7` / Prefill / Batch): Single-user KO Prose `T=0.7` **`70–84 tok/s`** · `4K/16K` **`2,843.1 / 2,658.4`** · `C=8` (`FITQ-2.2bpw`) **`1,032.3 tok/s`**.
  - `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw` (27.85B Dense 3-Way Hybrid): **`80.68` EN / `78.76` KO tok/s** lossless `DFlash-2`.
    - Pure AR **`11.39–12.72 tok/s`** · `4K–32K` Prefill **`534.6–598.8 tok/s`**.

</details>

<details>
<summary><b>Deep Dive 2 — Volta (<code>sm_70</code> Tesla V100-SXM2 / PCIe 16–32GB) Detailed Tables</b></summary>

#### A. Six Canonical Pure Factory-Stock `qwen4exp` Topologies (`300 W` / `250 W` Stock Clocks, `ECC DBE = 0`)

| Model (`VTQ 1.0`) | V100 Topology (Stock) | Parallelism & Drafter | Lossless `T=0.0` (`Peak` · `Code` · `E[τ]`) | Lossless `T=0.7` (`Peak` · `Code`) | Pure Prefill `4K / 16K / 32K` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | `1× V100-16GB` *(PCIe+RAM)* | Single `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`4,246.9 / 4,720.6 / 4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | `2× V100-16GB` *(Pure PCIe)* | `TP-EP-2` (`0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`5,622.7 / 5,574.7 / 5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | `4× V100-16GB` *(NVLink 2.0)* | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`14,530.9 / 13,755.8 / 13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `1× V100-16GB` *(PCIe+RAM)* | Single `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`1,147.9 / 1,914.8 / 1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `2× V100-16GB` *(Pure PCIe)* | `PP-2` + AVX2 `i8`, `mtp.vxd` | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`1,503.0 / 2,541.3 / 2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `4× V100-16GB` *(NVLink 2.0)* | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`6,702.4 / 6,533.6 / 6,178.0`** |

- **`6× V100-SXM2-16GB` (`4+2` Dual-Drafter Showcase, `Qwen4-35B VTQ-5.1bpw`)**:
  - Pure factory stock reaches **`748.34 tok/s`** strict lossless (`797.67` relaxed).
  - Clock-tuned within factory `300 W` TDP (`volta-doctor`): **`886.28 tok/s`** strict lossless (`804.50` at `T=0.7`), **`1,002.26 tok/s`** relaxed (`E[τ]=11.59`, `4K` prefill **`10,148.6 tok/s`**).
- **`Mistral 5 95B` (`VTQ 1.0`, Stock V100)**:
  - Lossless MTP: `1×` **`101.85`** · `2× PCIe` **`163.86`** · `4× NVL2` **`263.95`** · `6× Hybrid Asym TP4-NVL+EP6` (`5.1bpw`) **`267.79 tok/s`**.
  - Pure Prefill (`4.2bpw`): `4K/16K/32K` **`5,242.3 / 4,827.3 / 4,602.9 tok/s`**.
- **Universal Dense `VTQ 1.0` on V100 (Lossless `T=0.0`)**:
  - `Muse-Glimmer-30B 4.1bpw`: **`362.9 tok/s`** (`1× 16GB`, `0%` offload) · **`482` solo / `962` batch tok/s** (`2× NVL TP=2`).
  - `Gemma 4 12B` **`434.1–490.6 tok/s`** · `Gemma 4 31B` **`236.1–247.7 tok/s`** (`1× 16GB`) · `Qwen3-32B` **`184.4–221.8 tok/s`**.
  - `Llama-3.3-70B VTQ_T3` (`1× V100 32GB`, `0%` spill): **`63.36 tok/s`** (`T=0.7` EN Code **`48.50 tok/s`**).

</details>

<details>
<summary><b>Deep Dive 3 — Ada Lovelace (<code>sm_89</code> RTX 4090 24GB &amp; RTX 4060 Ti 16GB, <code>Ada-Dual-8</code>) Pure Decode &amp; Prefill</b></summary>

Full tables and telemetry breakdown: **[`profiles/ada/README.md`](profiles/ada/README.md)**.

- **`1× RTX 4090 24GB` (`sm_89`, `72 MB` L2, `128` SMs, `f32/f16 = 1.71×` -> auto `F16Block128` `660 TFLOPS`)**:
  - **`Gemma-4-12B-it NVFP4`**: Pure Prefill `4K/16K/32K` **`6,518.6 / 6,374.0 / 5,566.1 tok/s`** (`1.77× / 2.79× / 3.80×` vs v1 Legacy); Pure AR **`101.63 tok/s`**; `DFlash T=0.0` Code **`676.3`**, Struct **`668.4`**, Prose **`259.0`**, Free JSON **`389.2`**, Grammar-Guided JSON **`535.2 tok/s`** (`+33.6%`); `T=0.7` GPU SpecInfer Code **`656.1`** (`4.11×`), Struct **`645.7`** (R2 `721.8`, `4.19×`), Prose **`240.5`** (`3.62×`), Free JSON **`509.2`** (`4.59×`), Grammar-Guided **`488.8 tok/s`** (`2.82×`).
  - **`Muse-30B-Win16G` (`NVFP4+VTQ_T3P5`, `12.48 GiB`)**: Pure Prefill `4K/16K/32K` **`3,722.5 / 3,957.2 / 3,834.7 tok/s`** (`+35.8%..+39.4%` vs OFF); Pure AR **`61.91 tok/s`** (`+23.4%` vs v1 OFF, `88.1%` GDDR6X roofline); `DFlash-2` EN/KO `T=0.0` Struct **`744.7 / 744.2`**, Code **`671.8 / 576.1`**, Free JSON **`355.1 / 392.7`**, Grammar JSON **`356.5 / 365.6`**; `T=0.7` EN/KO Struct **`737.5 / 735.4`**, Code **`664.6 / 662.5`**, Free JSON **`461.6 / 475.6`**, Grammar JSON **`388.2 / 483.2 tok/s`**.
  - **Multi-Request Pure Decode (`C=1..16`, `Muse-30B-Win16G` `T=0.0`)**: `structured_c16` **`710.5 / 969.4 / 1,150.7 / 1,463.9 tok/s`** (`parity=16/16`); `code_c16` **`626.9 / 595.2 / 766.6 / 784.3 tok/s`** (`parity=14/16`).
- **`1× RTX 4060 Ti 16GB` (`sm_89`, `32 MB` L2, `34` SMs — Budget Lower-Tier Consumer Ada)**:
  - **`Gemma-4-12B-it NVFP4`**: Pure Prefill `4K/16K/32K` **`1,512.0 / 799.6 / 478.5 tok/s`** (`+36.6%` at 4K vs Legacy); Pure AR **`33.77 tok/s`**; `DFlash T=0.0` Code **`230.2`**, Struct **`224.2`**, Grammar JSON **`172.1 tok/s`**.
  - **`Muse-30B-Win16G`**: Pure Prefill `4K/16K/32K` **`962.9 / 941.2 / 905.9 tok/s`** (`+14.8%` vs OFF); Pure AR **`19.74 tok/s`** (`99%` GDDR6 roofline); `DFlash-2` EN/KO `T=0.0` Struct **`226.7 / 227.3`**, `T=0.7` **`225.0 / 225.6 tok/s`**; `C=1..16` Pure Decode `structured_c16` **`224.6 / 349.3 / 408.6 / 521.9 tok/s`** (`parity=16/16`).

</details>

<details>
<summary><b>Deep Dive 4 — Blackwell (<code>sm_120a</code> RTX 50-Series &amp; <code>sm_121a</code> DGX Spark ARM64) Dense/VLM Highlights</b></summary>

| Model & Blackwell Recipe | Size | Hardware Target | Lossless `DFlash` / `DFlash-2` Highlights |
| :--- | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** — Pure `NVFP4` (`4.50 bpw`) | `14.61 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`1,034.5 tok/s`** *(RTX 5090)* · **`172.6 tok/s`** *(DGX Spark `sm_121a`)* |
| **`Gemma 4 31B Dense`** — Pure `NVFP4` (`4.50 bpw`) | `16.10 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`776.3 tok/s`** lossless (`256K` ctx Full-VRAM) |
| **`Gemma 4 31B Dense`** — `Win16G-DFlash` (`NVFP4+VTQ`) | `11.95 GiB` | `16 GB` Consumer (`RTX 5060 Ti / 5080`) | **`261.0 tok/s`** (`0%` offload + DFlash + 27L Vision `F16`) |
| **`Gemma 4 31B Dense`** — `Win12G-DFlash` (`NVFP4+VTQ`) | `10.24 GiB` | `12 GB` Consumer (`RTX 5070`) | **`228.4 tok/s`** (+ DFlash `VTQ_T3` + 27L Vision `F16`) |
| **`Llama-3.3-70B`** — `Win32G-NVFP4-VTQ` (`Constant-RMS`) | `27.95 GiB` | `1× RTX 5090 32GB` | **100% Full-VRAM** on a single 32 GB GPU (`+ Llama-3.2-1B NVFP4`) |

</details>

<details>
<summary><b>Deep Dive 5 — Optimal Multi-GPU Topology, Drafter &amp; Quality Cheat-Sheet</b></summary>

| Hardware Tier | Recommended MoE Setup | Recommended Universal Dense Setup | Key Tip |
| :--- | :--- | :--- | :--- |
| **`1× 8 GB`** (`RTX 3070`) | `qwen4-2.2bpw` / `Gemma 4 26B Q4_K_M` | `Gemma 4 12B FITQ_T4` (`5.73 GiB`) | OOB `1×8192` + `KvTier::Ram` rescue; `VX_MMAP_OFFLOAD=1` keeps RAM `1×` |
| **`1× 12 GB`** (`RTX 3060 / 5070`) | `qwen4-4.2bpw` + `DFlash2` (`VX_RQ_CACHE=1`) | `Gemma 4 12B` (`NVFP4`/`FITQ`) · `Win12G` 31B (`5070`) | OOB `1×16384`; pair `--lang-guard auto` in chat UIs |
| **`1× 16 GB`** (`V100-16G / 5060 Ti / 5080`) | `V100`: `qwen4-vtq-5.1bpw` (`VR`) | `V100`: `Muse-30B VTQ 4.1bpw` · `50xx`: `Win16G` | Stay `0`-miss Full-VRAM whenever possible |
| **`1× 24–32 GB`** (`3090 / V100-32G / 5090`) | `3090`: `qwen4-4.2bpw` · `V100-32G`: `vtq-5.1bpw` | `3090`: `Muse FITQ 4.5bpw` · `5090`: `Pure NVFP4` / `Llama 70B Win32G` | Zero-Copy same-GPU `DFlash2` / `DMTP` |
| **`2× 12–24 GB PCIe`** (`2× 3060 / 3090 / V100`) | **Pure-PCIe `TP+EP`** (`--stages auto`) + `DFlash2` | `TP=2` NVLink (`V100`) / Pipeline (`--devices 0,1`) | **Prefer `TP+EP` + `DFlash2` over `PP`** (`+47–80%` up to `2×+`) |
| **`4×–6× V100` / `1×–2× A100 80GB`** | `A100`: `qwen4`/`flash` `FITQ-4.2/5.1` · `V100`: `VTQ-3.4/5.1` | `Llama-3.3-70B FITQ` / `VTQ` Full-VRAM | `2× A100` `799.8 tok/s` · `6× V100` `4+2` `1,002 tok/s` |

- **Drafter Selection**:
  - **`DFlash2 B=16`** (`qwen4-dflash2-b16` / `flash-dflash2`): Best for `T=0.0`, coding, structured JSON, and `C8` batching.
  - **`DMTP B=16`** (`qwen4-dmtp-b16` / `flash-dmtp-b16`): Best for `T=0.7` creative prose (`+16–35%`).
  - **Minimal VRAM**: Omit `VX_DFLASH2_MODEL` to fall back to `@embedded` / `mtp.vxd` or `0 MB` Suffix Decoding 2.0.
- **Language & Reasoning Quality** ([docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)):
  - `--lang-guard auto-ko-only` for pure-Korean chat (auto-disarms on code/EN); `--lang-guard auto-en` for English-only (64K EN draft vocab).
  - `--max-think-tokens <N>` or `reasoning_budget_tokens` caps long reasoning chains.

</details>

---

## Pre-Quantized Companion Model Hub

Curated, SHA-256-verified bundles with bundled speculative drafters live on Hugging Face under **[`karwin7664`](https://huggingface.co/karwin7664)** (see **[docs/MODELS.md](docs/MODELS.md)** for the full ladder & KL tables):

- **MoE — `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next 125.7B`** *(also pullable via `vx pull --list`)*:
  - **Ampere `FITQ-128`**: [`Qwen4 FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [`FITQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) · [`Flash-Next 125.7B FITQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [`FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw)
  - **Volta `VTQ 1.0`**: [`Qwen4 VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [`VTQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · [`Flash-Next 120B VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)
  - **Block-16 Speculative Drafters**: [`Qwen4 DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [`Qwen4 DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) · [`Flash-Next DFlash2-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [`Flash-Next DMTP-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)
- **Universal Dense & VLM (`Muse-Glimmer-30B`, `Gemma 4 12B/31B`, `Qwen3-32B`, `Llama-3.3-70B`)**:
  - **Blackwell `NVFP4` & `NVFP4+VTQ`**: [`BX-Gemma-4-31B-Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`BX-Gemma-4-12B-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`BX-Muse-30B-Win16G`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`BX-Llama-3.3-70B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ)
  - **Ampere `FITQ 1.0` & `FITQ-128`**: [`Muse-30B FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`AX-Gemma-4-12B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) · [`AX-Gemma-4-31B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) · [`AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) · [`AX-Llama-3.3-70B-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)
  - **Volta `VTQ 1.0`**: [`VX-Muse-30B VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [`VX-Gemma-4-12B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) · [`VX-Gemma-4-31B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) · [`VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) · [`VX-Llama-3.3-70B-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | Two-axis `CX_ARCH_PACKS × CX_MODEL_SCOPE` system, 8 fork profiles, and zero-conflict upstream merge workflow |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | End-to-end execution pipeline, 3-tier moving market, window track hooks, and directory map |
| **[docs/MODELS.md](docs/MODELS.md)** | Full MoE, Dense/VLM, and `DFlash2`/`DMTP` catalog, quant tiers, KL tables, and memory regimes |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, strict vs relax guarantees, and `--opt-in` / `--disable` rules |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** · **[한국어](docs/QUALITY_GUIDE.ko.md)** | Foreign-script leak prevention, `--lang-guard`, `--ko-en-penalty`, and recommended sampling recipes |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Complete CLI reference, HTTP serving controls, and public `VX_*` environment variable catalog |
| **[profiles/ada/README.md](profiles/ada/README.md)** · **[profiles/ampere/README.md](profiles/ampere/README.md)** · **[profiles/volta/README.md](profiles/volta/README.md)** | Per-architecture hardware profiles, VRAM budgets, and topology benchmarks |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | Standardized `sparkDash` / `sparkDash-KO` prompt suites & `SHA256SUMS.txt` |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | Release history, contributor verification gates, and security policy |

---

## License

**MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Companion Hugging Face checkpoints follow each upstream model's license (bundled in every model repository).
