# AdaXceed-Dense (`adx`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/AdaXceed-Dense/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-2563EB.svg" alt="版本 v0.1.0" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Ada%20Lovelace%20sm__89-76B900.svg" alt="CUDA Ada Lovelace sm_89" /></a>
  <a href="#pre-quantized-ada-compatible-model-hub"><img src="https://img.shields.io/badge/Formats-Ada--Dual--8%20%7C%20NVFP4%20%7C%20VTQ%20%7C%20FITQ%20%7C%2030%20GGUF-F59E0B.svg" alt="量化格式" /></a>
  <a href="#verified-physical-benchmarks-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204090-747%20C%3D1%20%7C%202,664%20C%3D16%20Pure%20Dec-059669.svg" alt="RTX 4090 纯解码" /></a>
  <a href="#verified-physical-benchmarks-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204060%20Ti%2016GB-227%20C%3D1%20%7C%20522%20C%3D16%20Pure%20Dec-0284C7.svg" alt="RTX 4060 Ti 16GB 纯解码" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="许可证：MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 生态统一收敛（`AdaXceed-Dense` · `adx` (+ unified `vx` alias)）** — 面向 NVIDIA Ada Lovelace（`sm_89`: RTX 4060 Ti–4090、L40S、RTX 6000 Ada） 由 `CUDAXceed v1.0.0` SSOT 同步生成。
> - 由原有 658 文件单体分支精简为 **CUDAXceed v1.0.0 SSOT** 独立导出的 **178 文件轻量 Dense/VLM 引擎**（**零 MoE 冗余**，独立 `CMakeLists.txt` v1.0.0 `-DADX_CUDA_ARCH=89-real` + 统一 GitHub Actions CI + `audit_ptxas_spills.py`）。
> - 100% 保留 **`Ada-Dual-8`**（`sm_89` 零额外缓存融合 `NVFP4->FP8` QMMA、`AdaPair-S8` Direct-IMMA、`D=512` TC FlashPrefill、零 D2H GPU SpecInfer、RAII `ScopedStreamCapture` 与非均匀 SWA KV 步幅）。
> - 合入全生态 Dense v1.0.0 升级（**TP=2/TP=4 Extreme Collectives**、**Split-K Flash-Decoding**、**Pipeline Parallelism `pp_engine.cu`**、`kv_page_pool`、`gguf_writer`、`fitq1_tp2_backend.cu`、`lora_adapter`、**Hyper-W3** 策略与三语 WebUI）。
> - 已通过 Linux GCC 13.3 `-Werror` **4/4 CTest PASS**（0 警告）；正式打标发布 `v1.0.0` 前将完成低显存/高显存 Vast.ai 实机基准测试。
<!-- XCEED_V1_CONVERGENCE_END -->

**AdaXceed-Dense (`adx`)** 是一款专为 **NVIDIA Ada Lovelace (`sm_89`)** GPU 打造的原生 C++20/CUDA 推理引擎 — 优先面向**消费级 GeForce RTX 40 系列**显卡（Windows WDDM 与 Linux 平台下的 `RTX 4060 8GB`、`RTX 4060 Ti 16GB`、`RTX 4070 / 4070 Super 12GB`、`RTX 4070 Ti Super / 4080 Super 16GB`、`RTX 4090 24GB`），同时兼顾**工作站 / 数据中心 Ada**（`RTX 6000 Ada`、`L40S`），且实现**零 GPU 型号名称硬编码**。

引擎围绕 **`Ada-Dual-8`** 微架构构建（面向 `VTQ`/`FITQ` 的 **`AdaPair-S8` Direct-IMMA** + **零临时缓冲融合与 L2 常驻 `NVFP4 -> FP8 E4M3/128` QMMA**），可在**通用 Dense 与视觉-语言 Transformer**（`Muse-Glimmer-1.5-30B`、`Gemma 2/3/4 12B & 31B`、`Llama 3/3.1/3.2/3.3/4`、`Qwen 2/2.5/3`、`Mistral`/`Ministral`/`Devstral`/`Codestral`、`Phi-3/4`、`DeepSeek-R1-Distill`、`EXAONE`）上原生运行 **`NVFP4`**、**`NVFP4+VTQ`**、**官方 `FITQ 1.0` (`.fitq`)**、**`FITQ-128` / `VTQ-128`** 以及**全部 30 种 GGML GGUF 格式**，并支持 **100% 无损 `DFlash`/`DFlash-2` 投机解码**、**原生视觉与工具调用**、**Paged Radix KV / 4-bit FP4-KV** 以及 **3-Way 混合卸载**。

### 核心亮点（纯解码与纯预填充 · `sparkDash EN + KO` · Best-of-3 · `lossless=yes` · 默认 Auto）

- **1× GeForce RTX 4090 24GB（`sm_89`，128 SMs，72 MB L2，100% 全显存）**：
  - **[`AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4)**（`Pure QAT NVFP4`，`13.89 GiB` 显存）：**`55.37 tok/s`** 纯 AR，**`672.66` (EN) / `669.97 tok/s` (KO)** `DFlash-2`（`C=1`，`T=0.0`，`E[τ]=15.94`），**`493.22 tok/s`** KO 自由 JSON（`T=0.7`），**`2,664.43 tok/s`** `C=16` 纯解码（`1,798.7 E2E`，`TTFT 45.9 ms`，`parity=16/16` — 超越 `1× RTX 3090` `+38%` 并超过 `2× RTX 3090 TP=2`），以及 **`3,755.2 / 3,961.4 / 3,847.5 tok/s`** 纯预填充（`4K / 16K / 32K`）。
  - **[`BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ)**（`3.85 bpw`，`12.48 GiB`）：**`62.71 tok/s`** 纯 AR，**`746.99` (EN) / `744.36 tok/s` (KO)** `DFlash-2`（`C=1`，`code 664.50`），**`2,483.10 tok/s`** `C=16` 纯解码（`parity=16/16`），以及 **`3,896.6 / 4,108.5 / 3,984.5 tok/s`** 纯预填充（`4K / 16K / 32K`）。
  - **[`BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4)**（`Pure NVFP4`，`6.24 GiB`）：**`108.40 tok/s`** 纯 AR（**`99.5%`** DRAM 带宽上限），**`796.94 tok/s`** KO / **`714.52 tok/s`** EN `DFlash`（`C=1`，`code 701.34`，`json_guided 634.07`），**`2,081.28 tok/s`** `C=16` 纯解码（`1,978.0 E2E`，`TTFT 6.9 ms`，`parity=16/16`），以及 **`6,670.9 / 6,435.4 / 5,607.4 tok/s`** 纯预填充（`4K / 16K / 32K`）。
  - **[`BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ)**（`Pure NVFP4`，`16.10 GiB`）：**`44.82 tok/s`** 纯 AR，**`500.54 tok/s`** KO / **`448.78 tok/s`** EN `DFlash`（`C=1`，`code 399.01`），**`1,224.97 tok/s`** `C=16` 纯解码（`1,131.4 E2E`，`TTFT 18.0 ms`，`parity=16/16`，相比 RTX 3090 `+39.7%`），以及 **`2,841.0 / 2,609.7 / 2,254.4 tok/s`** 纯预填充（`4K / 16K / 32K`）。
- **1× GeForce RTX 4060 Ti 16GB（`sm_89`，34 SMs，32 MB L2，消费级高性价比档位，100% 全显存）**：
  - **`Muse-30B-Win16G`（`12.48 GiB`）**：**`19.74 tok/s`** 纯 AR，**`227.29` (KO) / `226.74 tok/s` (EN)** `DFlash-2`（`C=1`），**`521.86 tok/s`** `C=16` 纯解码（`parity=16/16`），以及 **`962.9 / 941.2 / 905.9 tok/s`** 纯预填充（`4K / 16K / 32K`）。
  - **`Gemma-4-12B NVFP4`（`6.24 GiB`）**：**`33.77 tok/s`** 纯 AR，以及 **`1,512.0 / 799.6 / 478.5 tok/s`** 纯预填充（`4K / 16K / 32K`）。

**快速跳转：** [模型中心](#pre-quantized-ada-compatible-model-hub) · [快速开始](#quick-start) · [Ada-Dual-8 架构](#ada-dual-8-architecture--telemetry-driven-design) · [Ada 硬件矩阵](#target-ada-hardware-matrix-telemetry-driven) · [基准测试（RTX 4090 & 4060 Ti）](#verified-physical-benchmarks-sparkdash-en--sparkdash-ko) · [许可证](#license)

---

<a id="pre-quantized-ada-compatible-model-hub"></a>

## 兼容 Ada 的预量化模型中心

**零重复量化**：AdaXceed 可直接以全速 `Ada-Dual-8` 路径原生加速现有的 **`BX-*`（`NVFP4` / `NVFP4+VTQ`）**、**`AX-*`（`FITQ`）** 以及 **`VX-*`（`VTQ`）** 权重检查点。对于此前在 HuggingFace 上尚无预转换 `Pure QAT NVFP4` GGUF 的模型（`Muse-Glimmer-1.5-30B` 官方原版与无审查版），下方已发布专用的逐比特精确 `AX-*` 仓库。

### 1. 主力 Ada 消费级与旗舰模型套件（`NVFP4` 与 `NVFP4+VTQ`）

| 模型家族 | 变体 | 权重方案 | HuggingFace 仓库 | 大小 / 显存 | 推荐 Ada GPU 档位 |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Muse-Glimmer-1.5-30B** *（新增）* | 官方原版 | **Pure QAT `NVFP4`**（`4.50 bpw`） | [`karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | **`14.61 GiB`**（`13.89G` 显存） | **RTX 4090 24GB / RTX 6000 Ada / L40S**（100% 逐比特精确 Meta QAT + DF2 + 50L 视觉） |
| **Muse-Glimmer-1.5-30B** *（新增）* | 无审查版 | **Pure QAT `NVFP4`**（`4.50 bpw`） | [`karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | **`14.61 GiB`**（`13.89G` 显存） | **RTX 4090 24GB / RTX 6000 Ada / L40S**（逐比特精确无审查版 QAT + DF2 + 50L 视觉） |
| **Muse-Glimmer-1.5-30B** ⭐ | 官方 / 无审查版 | **`Win16G`**（`NVFP4`+`VTQ_T3P5`，`3.85 bpw`） | [`官方版`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`无审查版`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | **RTX 4060 Ti / 4070 Ti Super / 4080 Super 16GB** 与 **RTX 4090**（0% 卸载 + DF2） |
| **Muse-Glimmer-1.5-30B** | 官方 / 无审查版 | **`Win12G`**（`NVFP4`+`VTQ`，`2.94–3.22 bpw`） | [`官方版`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) · [`无审查版`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | **RTX 4070 / 4070 Super 12GB**（全显存 + DF2 `VTQ_T3`） |
| **Gemma 4 12B** ⭐ | 官方 / 无审查版 | **Pure `NVFP4`**（`4.50 bpw`） | [`官方版`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`无审查版`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | **`6.25 GiB`** | **RTX 4060 8GB / 4070 12GB / 4060 Ti 16GB / 4090**（+`DFlash NVFP4` `390 MiB`） |
| **Gemma 4 31B** | 官方 / 无审查版 | **Pure `NVFP4`** 与 `Win16G` | [`官方版`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [`无审查版`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | **`16.10`** / `13.98 GiB` | **RTX 4090 24GB**（`NVFP4`）与 **16 GB**（`Win16G`）+ `DFlash` |
| **Gemma 4 31B** ⭐ | 官方（`16G` / `12G`） | **`Win16G-DFlash`** / **`Win12G-DFlash`** | [`Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`Win12G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`11.95`** / **`10.24 GiB`** | **16 GB 消费级（0% 卸载）** 与 **12 GB**（+DFlash + 27L 视觉 `F16`） |
| **Qwen3-32B** | 官方 / 无审查版 | **Pure `NVFP4`** 与 `Win16G` | [`官方版`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`无审查版`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | **`17.17`** / **`13.14 GiB`** | **RTX 4090 24GB**（`NVFP4`）与 **16 GB**（`Win16G`）+ `DFlash` 与 `0.6B` 伴生模型 |
| **Llama-3.3-70B** | 官方 / 无审查版 | **Pure `NVFP4`** 与 `Win32G` | [`官方版`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [`无审查版`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | `36.97` / **`27.95 GiB`** | **RTX 6000 Ada / L40S 48GB** 全显存 · **RTX 4090 24GB** 3-Way 混合卸载 |

- **全部 30 种标准 GGML GGUF 格式与官方 `FITQ 1.0`（`.fitq`）**：直接加载任意标准 GGUF（`Q4_K_M`、`Q5_K_M`、`Q6_K`、`Q8_0`、`IQ4_XS`、`MXFP4`、`GGML_NVFP4`、`BF16` 等）或官方 `.fitq` 权重（如 [`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) 与 [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)），无需任何格式转换。

---

<a id="quick-start"></a>

## 快速开始

### 1. 构建与验证（Linux 与 Windows）

需要 **CUDA Toolkit 12.x / 13.x**、**CMake 3.24+**、**Ninja** 以及 **C++20 编译器**（GCC 13+ / Clang 16+ 或 MSVC 2022）。
独立版 `AdaXceed-Dense` 会自动启用 `fork/profile.cmake`（`AdaXceed-Dense v0.1.0`、`sm_89` 原生 SASS、`adx` 可执行文件别名）。

#### Linux（`x86_64`，RTX 40xx / RTX 6000 Ada / L40S）

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# Verify version, runtime telemetry policy, CTest suite, and sm_89 kernel parity (0 failures)
./build-cuda/adx --version
./build-cuda/adx arch-matrix
ctest --test-dir build-cuda --output-on-failure
./build-cuda/adx kcheck --device 0
```

#### Windows（`x64`，VS 2022 Native Tools PowerShell，RTX 40xx WDDM）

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

### 2. 下载预量化模型包

```bash
# Example A — RTX 4090 24GB / 48GB (Pure QAT NVFP4 + DFlash-2 + 50L Vision)
hf download karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/muse_nvfp4

# Example B — 16 GB Consumer Ada (RTX 4060 Ti / 4070 Ti Super / 4080 Super)
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models/muse_win16g

# Example C — 8 GB..24 GB All-Rounder (Gemma 4 12B Pure NVFP4 + DFlash)
hf download karwin7664/BX-Gemma-4-12B-it-NVFP4 --local-dir ./models/gemma4_12b
```

### 3. 运行纯解码、纯预填充、并发批处理基准与 OpenAI 服务

> 在 Windows PowerShell 中，请将 `./build-cuda/adx` 替换为 `.\build-cuda\adx.exe`，并将行尾续行符 `\` 替换为 `` ` ``。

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

<a id="ada-dual-8-architecture--telemetry-driven-design"></a>

## `Ada-Dual-8` 架构与遥测驱动设计

`AdaXceed-Dense` 中的所有调度、分块（tile）、L2 缓存与累加策略，均**在运行时依据每张设备的实时 CUDA 遥测数据动态推导**（`sm_count`、`l2_bytes`、`max_persisting_l2_bytes`、`optin_smem_bytes`、WDDM 与 TCC 驱动模式，以及一项 **30 us 4-warp 实时 `FP8 f32/f16` MMA 周期比探测**）— **零 GPU 显卡名称字符串匹配**：

1. **自适应 FP8 累加策略（`F16Block128` vs `F32Direct`）**：
   - 消费级 GeForce RTX 40 系列 GPU 将 `FP8×FP8->FP32` Tensor Core 吞吐限制为 `0.5×`，而 `FP8×FP8->FP16` 则以 **`2×` 全速**运行（RTX 4090 上为 `660.6 TFLOPS`）。
   - 初始化阶段的 30 us 微探测会实测 `f32/f16` MMA 延迟比（RTX 4090 上为 `1.71×`）。当比值 `>= 1.35` 时，AdaXceed 自动选择 **`F16Block128`**（按每 128-K 块精确执行 FP16 累加，再结合精确块级 `amax` 缩放提升至 FP32）；而在工作站/数据中心 Ada（`L40S`、`RTX 6000 Ada`）上则自动选择 **`F32Direct`**。
2. **零临时缓冲融合与 L2 常驻 `NVFP4 -> FP8 E4M3/128` QMMA（`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`）**：
   - **批处理解码（`M = 32..511`，`C = 2..16`）**：`k_ada_nvfp4_fused_fp8_gemm_sm89` 将合并访存的 `[8×64]` `NVFP4-SP` 加载、1 周期 `PRMT` LUT 解包、`cvt.rn.f16x2.e4m3x2`、`__hmul2`、精确块级-128 E2M1 `amax` 归一化以及 `sm_89` 原生 `cvt.rn.satfinite.e4m3x2.f16x2` 直接融合进 FP8 Tensor Core 主循环内（**`0 B` 权重临时缓冲**、**零条带切分**、**零寄存器溢出** — `64×64` 仅占 `94` 个寄存器，`128×64` 仅占 `128` 个寄存器）。
   - **长上下文预填充（`M >= 512`，`4K..32K`）**：只要可用临时缓冲 `>= 32 MiB`，即自动启用 L2 常驻两阶段 `64×128` 流水线（`305 TFLOPS`，`0` 溢出），将权重反量化开销均摊到 `8..16` 个 M-tile 上（当显存受限时无缝回退至零临时缓冲融合路径）。
3. **`AdaPair-S8` Direct-IMMA（`src/arch/ada/adapair_s8_imma_sm89.cuh`）**：
   - 覆盖全部 6 个 `VTQ 1.0` 档位（`64..69`）的零 SMEM、零 shuffle、零 `xsum` 对称 `s8`（`m ^ 0x80`）`mma.m16n8k32` INT8 Tensor Core 路径，支持 `M=1` 双超块/warp（`64 rows/CTA`）、自适应 Split-K，以及无 bank 冲突的 SMEM 分阶段 `VTQ -> E4M3/128` 预填充。
4. **全显存批处理 CUDA Graph、批处理预填充与自适应 L2（`src/arch/ada/ada_l2_policy.cuh`、`hybrid_engine.cu`）**：
   - 跨全部并发请求的单遍 `prefill_batch()`、仅在 OOM 时严格回退 eager 模式的批处理全显存 CUDA Graph 捕获、`float4` 向量化三合一 `k_postnorm_res_rmsnorm_f16`，以及面向 `24 MB..96 MB` Ada L2 缓存的自适应 L2 条带/持久化窗口（`<= 62.5%` L2，`50%` WDDM / `70%` Linux-TCC）。
5. **Gemma 4 `head_dim=512` Tensor Core FlashPrefill 与零 D2H GPU SpecInfer**：
   - 针对 Gemma 4 全局层的 `80.5 KiB` `mma.m16n8k16` FlashAttention-2 预填充（`FlashAttn_Glob` 加速 **`9.74×`**）、GPU 稠密残差 SpecInfer（`T=0.7`）以及 GPU 掩码贪心 Argmax（`T=0.0` 语法约束）。

---

<a id="target-ada-hardware-matrix-telemetry-driven"></a>

## 目标 Ada 硬件矩阵（遥测驱动）

| 型号 / 档位 | 架构 | SM 数 | 显存 | L2 缓存 | 峰值带宽 | FP8（`f16` 累加）/ INT8 | 推荐方案 |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B NVFP4` + 3-Way 混合卸载 |
| **RTX 4060 Ti 16GB** *（已实测）* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G`（`12.48 GiB`）与 `Gemma-4-12B NVFP4` 全显存 |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` 全显存 · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G`（`100%` 显存 + `DFlash-2`） |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` 全显存 |
| **RTX 4090 24GB** *（已实测）* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | 全显存 `AX-Muse-30B-NVFP4` / `Win16G` / `Gemma-4-12B & 31B` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *（全速 `f32`）* | `Llama-3.3-70B` / `Gemma-4-31B` 全显存（自动 `F32Direct`） |

---

<a id="verified-physical-benchmarks-sparkdash-en--sparkdash-ko"></a>

## 实机验证基准测试（`sparkDash EN` + `sparkDash-KO`）

以下全部结果均在物理 **`sm_89`** GPU（**1× RTX 4090 24GB** 满血 450 W TDP 与 **1× RTX 4060 Ti 16GB** 满血 165 W TDP）上实测，全程**零环境变量覆盖**（默认 AUTO）、**剔除预热后三次取优（`--reps 3`）**、**`--no-relax`（`lossless=yes`）**，并采用标准化 **`sparkDash (EN)` + `sparkDash-KO`** 提示词集。

### 1. 纯 AR 解码（`M=1`，`T=0.0`，`E[τ]=1.00`）与纯预填充（`adx vx-prefill`，`INT8 KV`）

| GPU | 模型与编码格式 | 显存占用 | 纯 AR（`code` / `structured`） | `4K` 预填充 | `16K` 预填充 | `32K` 预填充 |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B`（`NVFP4`） | `6.24 GiB` | **`33.77 tok/s`** | **`1,512.0`** | **`799.6`** | **`478.5`** |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G`（`NVFP4+VTQ`） | `12.48 GiB` | **`19.74 tok/s`** | **`962.9`** | **`941.2`** | **`905.9`** |
| **1× RTX 4090 24GB** | **`Gemma-4-12B`（`NVFP4`）** | `6.24 GiB` | **`106.06` / `108.40 tok/s`** *（99.5% 带宽上限）* | **`6,670.9`** | **`6,435.4`** | **`5,607.4`** |
| **1× RTX 4090 24GB** | **`Muse-30B-Win16G`（`NVFP4+VTQ`）** | `12.48 GiB` | **`62.71` / `62.70 tok/s`** | **`3,896.6`** | **`4,108.5`** | **`3,984.5`** |
| **1× RTX 4090 24GB** | **`AX-Muse-30B-NVFP4`（`Pure QAT NVFP4`）** | `13.89 GiB` | **`55.32` / `55.37 tok/s`** | **`3,755.2`** | **`3,961.4`** | **`3,847.5`** |
| **1× RTX 4090 24GB** | **`Gemma-4-31B`（`Pure NVFP4`）** | `16.10 GiB` | **`44.16` / `44.82 tok/s`** | **`2,841.0`** | **`2,609.7`** | **`2,254.4`** |

### 2. 单请求无损纯投机解码（`C=1`，`T=0.0` 与 `T=0.7`，`lossless=yes`）

自由 JSON（`json_c1`）与 JSON Schema 语法约束（`json_guided_c1`）分开测量并独立报告。表中数值格式为 **`tok/s (E[τ])`**。

#### A. 1× RTX 4090 24GB — `Gemma-4-12B`（`NVFP4`）与 `Gemma-4-31B`（`NVFP4`）（`DFlash B=16`）

| 测试集 / 提示词 | `Gemma-4-12B` `T=0.0` | `Gemma-4-12B` `T=0.7` | `Gemma-4-31B` `T=0.0` | `Gemma-4-31B` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1`（`1→200`） | **`688.96 (8.50)`** | **`714.52 (9.11)`** | **`448.78 (12.75)`** | **`422.35 (12.14)`** |
| **EN** `code_c1`（`binary_search`） | **`701.34 (8.79)`** | **`679.19 (8.79)`** | **`342.85 (9.81)`** | **`364.24 (10.62)`** |
| **EN** `prose_c1`（hash-map） | `255.75 (3.19)` | `230.17 (2.93)` | `109.00 (3.11)` | `111.00 (3.23)` |
| **EN** `json_c1`（**自由 JSON**） | `400.86 (5.00)` | `415.09 (5.31)` | `241.20 (6.89)` | `237.08 (6.89)` |
| **EN** `json_guided_c1`（**语法约束**） | **`599.05 (8.23)`** | **`561.04 (7.97)`** | `225.07 (6.71)` | `238.92 (7.29)` |
| **KO** `structured_c1`（`1→200`） | **`759.25 (9.44)`** | **`796.94 (10.20)`** | **`500.54 (14.17)`** | **`466.59 (13.42)`** |
| **KO** `code_c1`（`binary_search`） | **`644.67 (8.23)`** | **`664.16 (8.79)`** | **`399.01 (11.59)`** | **`360.91 (10.62)`** |
| **KO** `prose_c1`（hash-map） | `152.38 (1.89)` | `143.67 (1.85)` | `74.55 (2.12)` | `72.00 (2.09)` |
| **KO** `json_c1`（**自由 JSON**） | `479.30 (6.07)` | `511.58 (6.71)` | `231.39 (6.71)` | `263.04 (7.73)` |
| **KO** `json_guided_c1`（**语法约束**） | **`572.63 (7.97)`** | **`634.07 (9.11)`** | `247.92 (7.50)` | `264.58 (8.23)` |

#### B. 1× RTX 4090 24GB 与 1× RTX 4060 Ti 16GB — `Muse-30B-Win16G` 与 `AX-Muse-30B-NVFP4`（`DFlash-2 B=16`）

| 测试集 / 提示词 | 4060 Ti `Win16G` `T=0.0` | 4090 `Win16G` `T=0.0` | 4090 `Win16G` `T=0.7` | 4090 `AX-NVFP4` `T=0.0` | 4090 `AX-NVFP4` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN** `structured_c1`（`1→200`） | `226.74 (15.94)` | **`746.99 (15.94)`** | **`739.59 (15.94)`** | **`672.66 (15.94)`** | **`666.81 (15.94)`** |
| **EN** `code_c1`（`binary_search`） | `205.73 (14.50)` | **`664.50 (14.50)`** | **`658.28 (14.50)`** | `504.70 (11.59)` | `528.43 (12.71)` |
| **EN** `prose_c1`（hash-map） | `57.20 (3.98)` | `187.90 (3.98)` | `194.94 (4.18)` | `192.53 (4.55)` | `222.22 (5.31)` |
| **EN** `json_c1`（**自由 JSON**） | `108.68 (7.50)` | `357.88 (7.50)` | `436.00 (9.11)` | `313.81 (7.29)` | `389.08 (9.11)` |
| **EN** `json_guided_c1`（**语法约束**） | `113.20 (7.97)` | `382.46 (8.23)` | `405.81 (8.79)` | `355.51 (8.50)` | `365.76 (8.79)` |
| **KO** `structured_c1`（`1→200`） | `227.29 (15.94)` | **`744.36 (15.94)`** | **`738.44 (15.94)`** | **`669.97 (15.94)`** | **`666.75 (15.94)`** |
| **KO** `code_c1`（`binary_search`） | `176.87 (12.43)` | `570.95 (12.43)` | **`656.65 (14.50)`** | **`607.44 (14.50)`** | **`602.77 (14.50)`** |
| **KO** `prose_c1`（hash-map） | `44.16 (3.07)` | `145.89 (3.11)` | `131.85 (2.77)` | `129.82 (3.07)` | `127.02 (2.97)` |
| **KO** `json_c1`（**自由 JSON**） | `123.32 (8.50)` | `405.27 (8.50)` | **`462.04 (9.81)`** | `332.34 (7.73)` | **`493.22 (11.59)`** |
| **KO** `json_guided_c1`（**语法约束**） | `112.79 (7.97)` | `357.46 (7.73)` | `418.36 (9.11)` | `321.81 (7.73)` | **`480.40 (11.59)`** |

### 3. 多请求纯解码并发扩展性（`C=1..16`，`DFlash`/`DFlash-2` 无损，`T=0.0`，Best-of-3）

主指标为**纯解码吞吐量（`tok/s`）**；括号内附带 `E2E agg`（含提示词预填充）与 `TTFT`。

| 模型与编码格式 | 工作负载 | GPU | `C=1` 纯解码 | `C=4` 纯解码 | `C=8` 纯解码 | `C=16` 纯解码（`E2E agg`） | `E[τ]` / `parity` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`AX-Muse-30B-NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `665.46` | **`1,516.04`** | **`2,282.17`** | **`2,664.43 tok/s`** *（`1,798.7`，TTFT `45.9 ms`）* | `15.94` / **`16/16`** |
| **`AX-Muse-30B-NVFP4`** | **`code_c16`** | **1× RTX 4090** | `535.47` | **`828.40`** | **`1,221.76`** | **`1,519.90 tok/s`** *（`1,093.4`）* | `10.92` / `10/16` |
| **`Muse-30B-Win16G`** | **`structured_c16`** | **1× RTX 4090** | `734.86` | **`1,801.86`** | **`2,185.89`** | **`2,483.10 tok/s`** *（`1,741.6`）* | `15.94` / **`16/16`** |
| **`Muse-30B-Win16G`** | **`code_c16`** | **1× RTX 4090** | `636.73` | **`751.58`** | **`1,036.54`** | **`1,289.26 tok/s`** *（`985.2`）* | `9.71` / `9/16` |
| **`Muse-30B-Win16G`** | **`structured_c16`** | 1× RTX 4060 Ti 16G | `224.56` | `349.26` | `408.57` | **`521.86 tok/s`** | `15.94` / **`16/16`** |
| **`Gemma-4-12B NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `641.27` | **`1,226.73`** | **`1,801.08`** | **`2,081.28 tok/s`** *（`1,978.0`，TTFT `6.9 ms`）* | `9.29` / **`16/16`** |
| **`Gemma-4-12B NVFP4`** | **`code_c16`** | **1× RTX 4090** | `587.20` | **`753.79`** | **`1,052.24`** | **`1,050.09 tok/s`** *（`1,006.2`）* | `5.82` / `6/16` |
| **`Gemma-4-31B NVFP4`** | **`structured_c16`** | **1× RTX 4090** | `432.14` | **`837.71`** | **`1,107.84`** | **`1,224.97 tok/s`** *（`1,131.4`，TTFT `18.0 ms`）* | `13.25` / **`16/16`** |
| **`Gemma-4-31B NVFP4`** | **`code_c16`** | **1× RTX 4090** | `306.17` | **`455.38`** | **`576.80`** | **`481.92 tok/s`** *（`456.3`）* | `6.34` / `5/16` |

---

<a id="license"></a>

## 许可证

MIT 许可证 — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
隶属于 **CUDAXceed** 家族，与 [`AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense)（`sm_80`/`sm_86`）和 [`BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense)（`sm_120a`/`sm_121a`）并行。
