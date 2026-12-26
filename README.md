# AdaXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **Unified Hub `v1.0.0` is Live:** Built from **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** (all 5 NVIDIA architectures `sm_70..sm_121a` + `sm_61`, MoE + Dense + Mixed-GPU). Star & Watch **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** · [Interactive Setup Hub & Simulator](https://wjsghk7664.github.io/CUDAXceed/) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [Sponsor](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.0.0-10B981.svg" alt="Version: v1.0.0" />
  <img src="https://img.shields.io/badge/Arch-Ada%20(sm_89)-76B900.svg" alt="Ada sm_89" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.0.0-2563EB.svg" alt="Upstream CUDAXceed v1.0.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

Specialized derivative repository deterministically exported from upstream **[CUDAXceed v1.0.0](https://github.com/wjsghk7664/CUDAXceed)** (`CX_ARCH_PACKS=ada;ampere;portable`, `CX_MODEL_SCOPE=dense`).

> [!NOTE]
> **Upcoming `v1.1` Quantization Roadmap**: Dedicated **`FITQ 2.0`** quantization format support is scheduled for the upcoming **`v1.1`** patch/minor release across `CUDAXceed` and all 10 architecture forks. `v1.0.0` ships with verified Ada-Dual-8 (`AdaPair-S8` + Full-Rate `FP8 E4M3/128` QMMA), NVFP4, FITQ 1.0, VTQ 1.0.

---

## Key Architecture Highlights

- **Lean Standalone Ada `sm_89` Dense/VLM Engine**: Zero MoE compilation units (~178 files), emitting `adx` alongside the canonical `vx` alias.
- **Zero-Scratch `NVFP4 -> FP8` QMMA, `AdaPair-S8` & `D=512` FlashPrefill**: RTX 4090 24GB achieves `9,258.1 tok/s` 4K prefill, `603.87 / 916.40 tok/s` lossless `DFlash2`, and `C=16` `2,916.33 / 3,087.22 tok/s` on `Gemma-4-12B` (`404.29 / 687.88 tok/s` on `Muse-30B`).
- **Full-VRAM 16GB Consumer Support & Zero-D2H SpecInfer**: Runs `Gemma-4-12B`, `Muse-30B`, and `Gemma-4-31B` 100% in VRAM on RTX 4060 Ti 16GB with OpenAI / Anthropic / Responses / Ollama serving.

---

## Repository Profile

| Property | Value |
| :--- | :--- |
| **Release Version** | **`v1.0.0`** (synced from `CUDAXceed v1.0.0` SSOT) |
| **Target Architecture** | **Ada (`sm_89`)** — RTX 4090 / 4080 / 4070 / 4060 Ti (16GB/24GB), L40S, RTX 6000 Ada |
| **Model Scope** | **Lean Standalone Universal Dense/VLM Only** (zero MoE compilation units; `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.3`, `Qwen 2.5/3`, `Phi-3/4`, `EXAONE`, Vision VLM) |
| **CMake Axes** | `CX_ARCH_PACKS=ada;ampere;portable` · `CX_MODEL_SCOPE=dense` |
| **Emitted Binaries** | `adx` + `vx` alias |
| **CUDA Toolkit** | CUDA 12.8 / 12.9 / 13.x |
| **Companion Sibling Fork** | **AdaXceed** |
| **Quantization Codecs (`v1.0.0`)** | Ada-Dual-8 (`AdaPair-S8` + Full-Rate `FP8 E4M3/128` QMMA), NVFP4, FITQ 1.0, VTQ 1.0 *(`FITQ 2.0` scheduled for `v1.1`)* |

---

## Quick Start

### 1. Build & Test

```bash
# CUDA build (sm_89, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DADX_CUDA=ON -DADX_CUDA_ARCH="89-real" -DADX_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DADX_CUDA=OFF -DADX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. Run & Serve

```bash
# Synthetic GPU kernel self-check (0 failures expected)
./build-cuda/adx kcheck

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless DFlash-2 + Vision + FP4 KV)
./build-cuda/adx serve \
  --model ./models/model.fitq \
  --drafter ./models/drafter_dflash2.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode fp4 --no-relax \
  --host 127.0.0.1 --port 8080

# Canonical vx alias is also installed alongside adx:
./build-cuda/vx serve ./models/model.fitq --drafter ./models/drafter_dflash2.gguf --port 8080
```

---

## Verified Physical Benchmarks (`v1.0.0`)

All figures below are verified verbatim on full-TDP physical **Ada (`sm_89`)** hardware from the frozen `CUDAXceed v1.0.0` campaign using TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO), TTFT-separated `vx-prefill`, Best-of-3 excluding warmup (`--reps 4`), and strict lossless verification (`--no-relax`).

### Ada (`sm_89`) — 1x RTX 4060 Ti 16GB (165W, 256.1 GB/s GDDR6)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `2,615.7` / 16K: `2,192.8` / 32K: `1,802.8` | mean `37.26` / max `37.43` (10p) | DFlash2 (Lossless): mean `218.97` / max `312.34`, E[τ] mean 7.65 / max 10.62 | C=16 agg `987.41` / pure `1,054.13` (E[τ]=9.29) | 4K PF `2,369.0→2,615.7` (1.10×) |
| **`Muse-Glimmer-1.5-30B`** | Win16G NVFP4/VTQ (100% Full-VRAM) | 4K: `1,316.2` / 16K: `1,252.3` / 32K: `1,183.8` | mean `19.53` / max `19.54` (5p) | DFlash2 (Lossless): mean `150.38` / max `238.36`, E[τ] mean 10.26 / max 15.94 | C=8 agg `513.83` / pure `760.89` (E[τ]=15.94) | 4K PF `1,248.2→1,316.2` (1.05×); Spec `145.38→150.38` (1.03×) |
| **`Gemma-4-31B-IT`** | Win16G VTQ 3.34 bpw (100% Full-VRAM C=1) | 4K: `927.8` / 16K: `783.9` / 32K: `655.5` | mean `18.29` / max `18.36` (5p) | DFlash2 (Lossless): mean `124.34` / max `221.18`, E[τ] mean 8.33 / max 14.17 | — | — |

### Ada (`sm_89`) — 1x RTX 4090 24GB (450W, 919.8 GB/s GDDR6X, 72 MiB L2)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma-4-12B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `9,258.1` / 16K: `7,825.8` / 32K: `6,544.4` | mean `111.58` / max `112.39` (10p) | DFlash2 (Lossless): mean `603.87` / max `916.40`, E[τ] mean 7.41 / max 10.62 | C=16 agg `2,916.33` / pure `3,087.22` (E[τ]=9.13) | — |
| **`Muse-Glimmer-1.5-30B`** | Ada-NVFP4 (100% Full-VRAM) | 4K: `4,837.3` / 16K: `4,549.2` / 32K: `4,329.1` | mean `55.67` / max `55.76` (10p) | DFlash2 (Lossless): mean `404.29` / max `687.88`, E[τ] mean 9.54 / max 15.94 | C=16 agg `1,888.63` / pure `2,591.13` (E[τ]=15.94) | 4K PF `4,323.2→4,837.3` (1.12×); Spec `429.17→404.29` (0.94×) |
| **`Gemma-4-31B-IT`** | NVFP4 (100% Full-VRAM) | 4K: `3,675.6` / 16K: `3,100.9` / 32K: `2,592.7` | — | DFlash2 (Lossless): mean `317.32` / max `563.67`, E[τ] mean 8.29 / max 14.17 | C=8 agg `908.50` / pure `1,106.28` (E[τ]=12.44) | 4K PF `3,277.9→3,675.6` (1.12×); Spec `297.76→317.32` (1.07×) |

---

## Verification & Release Gate Summary

| Verification Gate | Verified Result |
| :--- | :--- |
| **Upstream 6-Arch Linux CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels (`0` >64 KiB static SMEM) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **3-Lane Real-World E2E QA (`0 failed`)** | **178/178 passed**: Lane A Mock (`39/39`), Lane B Live V100 (`48/48` + `44/44`), Lane C Live Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 3 bounded rounds + final 5 P1 closures & Self-Audit → **`P0=0 / P1=0`** |
| **License & Attribution** | **MIT License** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + banned-license scan **0 hits** |

---

## License

**MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
