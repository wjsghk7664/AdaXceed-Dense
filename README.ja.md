# AdaXceed-Dense (`adx`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/AdaXceed-Dense/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-2563EB.svg" alt="Release v0.1.0" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-Ada%20Lovelace%20sm__89-76B900.svg" alt="CUDA Ada Lovelace sm_89" /></a>
  <a href="#事前量子化済み-ada-対応モデルハブ"><img src="https://img.shields.io/badge/Formats-Ada--Dual--8%20%7C%20NVFP4%20%7C%20VTQ%20%7C%20FITQ%20%7C%2030%20GGUF-F59E0B.svg" alt="Quant Formats" /></a>
  <a href="#実機検証ベンチマーク-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204090-747%20C%3D1%20%7C%202,664%20C%3D16%20Pure%20Dec-059669.svg" alt="RTX 4090 Pure Decode" /></a>
  <a href="#実機検証ベンチマーク-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204060%20Ti%2016GB-227%20C%3D1%20%7C%20522%20C%3D16%20Pure%20Dec-0284C7.svg" alt="RTX 4060 Ti 16GB Pure Decode" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**AdaXceed-Dense (`adx`)** は、**NVIDIA Ada Lovelace (`sm_89`)** GPU 専用に設計されたネイティブ C++20/CUDA 推論エンジンです。**GPU モデル名のハードコーディングを一切行わず**、**コンシューマー向け GeForce RTX 40 シリーズ**（`RTX 4060 8GB`、`RTX 4060 Ti 16GB`、`RTX 4070 / 4070 Super 12GB`、`RTX 4070 Ti Super / 4080 Super 16GB`、`RTX 4090 24GB`、Windows WDDM および Linux 対応）を最優先しつつ、**ワークステーション / データセンター向け Ada**（`RTX 6000 Ada`、`L40S`）もサポートします。

**`Ada-Dual-8`** マイクロアーキテクチャ（`VTQ`/`FITQ` 向け **`AdaPair-S8` Direct-IMMA** + **ゼロスクラッチ融合 & L2 常駐 `NVFP4 -> FP8 E4M3/128` QMMA**）を中核に、**汎用 Dense および Vision-Language Transformer**（`Muse-Glimmer-1.5-30B`、`Gemma 2/3/4 12B & 31B`、`Llama 3/3.1/3.2/3.3/4`、`Qwen 2/2.5/3`、`Mistral`/`Ministral`/`Devstral`/`Codestral`、`Phi-3/4`、`DeepSeek-R1-Distill`、`EXAONE`）上で **`NVFP4`**、**`NVFP4+VTQ`**、**公式 `FITQ 1.0` (`.fitq`)**、**`FITQ-128` / `VTQ-128`**、および **全 30 種の GGML GGUF フォーマット**をネイティブ実行します。さらに、**100% ロスレスの `DFlash`/`DFlash-2` 投機的デコーディング**、**ネイティブ Vision & ツール呼び出し (Tool Calling)**、**Paged Radix KV / 4-bit FP4-KV**、および **3-Way ハイブリッドオフロード**を備えています。

### ハイライト (Pure Decode & Pure Prefill · `sparkDash EN + KO` · Best-of-3 · `lossless=yes` · デフォルト Auto)

- **1× GeForce RTX 4090 24GB (`sm_89`, 128 SMs, 72 MB L2, 100% Full-VRAM)**:
  - **[`AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4)** (`Pure QAT NVFP4`, `13.89 GiB` VRAM): Pure AR **`55.37 tok/s`**、`DFlash-2` **`672.66` (EN) / `669.97 tok/s` (KO)** (`C=1`, `T=0.0`, `E[τ]=15.94`)、KO 自由 JSON **`493.22 tok/s`** (`T=0.7`)、`C=16` Pure Decode **`2,664.43 tok/s`** (`1,798.7 E2E`, `TTFT 45.9 ms`, `parity=16/16`、`1× RTX 3090` 比 `+38%`、`2× RTX 3090 TP=2` を上回る性能)、Pure Prefill **`3,755.2 / 3,961.4 / 3,847.5 tok/s`** (`4K / 16K / 32K`)。
  - **[`BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ)** (`3.85 bpw`, `12.48 GiB`): Pure AR **`62.71 tok/s`**、`DFlash-2` **`746.99` (EN) / `744.36 tok/s` (KO)** (`C=1`, `code 664.50`)、`C=16` Pure Decode **`2,483.10 tok/s`** (`parity=16/16`)、Pure Prefill **`3,896.6 / 4,108.5 / 3,984.5 tok/s`** (`4K / 16K / 32K`)。
  - **[`BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4)** (`Pure NVFP4`, `6.24 GiB`): Pure AR **`108.40 tok/s`**（DRAM ルーフライン **`99.5%`**）、`DFlash` KO **`796.94 tok/s`** / EN **`714.52 tok/s`** (`C=1`, `code 701.34`, `json_guided 634.07`)、`C=16` Pure Decode **`2,081.28 tok/s`** (`1,978.0 E2E`, `TTFT 6.9 ms`, `parity=16/16`)、Pure Prefill **`6,670.9 / 6,435.4 / 5,607.4 tok/s`** (`4K / 16K / 32K`)。
  - **[`BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ)** (`Pure NVFP4`, `16.10 GiB`): Pure AR **`44.82 tok/s`**、`DFlash` KO **`500.54 tok/s`** / EN **`448.78 tok/s`** (`C=1`, `code 399.01`)、`C=16` Pure Decode **`1,224.97 tok/s`** (`1,131.4 E2E`, `TTFT 18.0 ms`, `parity=16/16`, RTX 3090 比 `+39.7%`)、Pure Prefill **`2,841.0 / 2,609.7 / 2,254.4 tok/s`** (`4K / 16K / 32K`)。
- **1× GeForce RTX 4060 Ti 16GB (`sm_89`, 34 SMs, 32 MB L2, コスト重視コンシューマー帯, 100% Full-VRAM)**:
  - **`Muse-30B-Win16G` (`12.48 GiB`)**: Pure AR **`19.74 tok/s`**、`DFlash-2` **`227.29` (KO) / `226.74 tok/s` (EN)** (`C=1`)、`C=16` Pure Decode **`521.86 tok/s`** (`parity=16/16`)、Pure Prefill **`962.9 / 941.2 / 905.9 tok/s`** (`4K / 16K / 32K`)。
  - **`Gemma-4-12B NVFP4` (`6.24 GiB`)**: Pure AR **`33.77 tok/s`**、Pure Prefill **`1,512.0 / 799.6 / 478.5 tok/s`** (`4K / 16K / 32K`)。

**目次:** [モデルハブ](#事前量子化済み-ada-対応モデルハブ) · [クイックスタート](#クイックスタート) · [Ada-Dual-8 アーキテクチャ](#ada-dual-8-アーキテクチャとテレメトリ駆動設計) · [Ada ハードウェアマトリクス](#対象-ada-ハードウェアマトリクス-テレメトリ駆動) · [ベンチマーク (RTX 4090 & 4060 Ti)](#実機検証ベンチマーク-sparkdash-en--sparkdash-ko) · [ライセンス](#ライセンス)

---

## 事前量子化済み Ada 対応モデルハブ

**重複量子化ゼロ**: AdaXceed は既存の **`BX-*` (`NVFP4` / `NVFP4+VTQ`)**、**`AX-*` (`FITQ`)**、および **`VX-*` (`VTQ`)** チェックポイントをそのまま `Ada-Dual-8` のフルスピードでネイティブ高速化します。これまで HuggingFace 上に事前変換済みの `Pure QAT NVFP4` GGUF が存在しなかったモデル（`Muse-Glimmer-1.5-30B` 公式版および Uncensored 版）については、専用のビット完全一致 `AX-*` リポジトリを以下に公開しています。

### 1. 主要 Ada コンシューマー & フラッグシップスイート (`NVFP4` & `NVFP4+VTQ`)

| モデルファミリー | バリアント | 重みレシピ | HuggingFace リポジトリ | サイズ / VRAM | 推奨 Ada GPU 帯 |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Muse-Glimmer-1.5-30B** *(新着)* | 公式オリジナル | **Pure QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | **`14.61 GiB`** (`13.89G` VRAM) | **RTX 4090 24GB / RTX 6000 Ada / L40S** (100% ビット完全一致 Meta QAT + DF2 + 50L Vision) |
| **Muse-Glimmer-1.5-30B** *(新着)* | Uncensored | **Pure QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | **`14.61 GiB`** (`13.89G` VRAM) | **RTX 4090 24GB / RTX 6000 Ada / L40S** (ビット完全一致 Uncensored QAT + DF2 + 50L Vision) |
| **Muse-Glimmer-1.5-30B** ⭐ | 公式 / Uncensored | **`Win16G`** (`NVFP4`+`VTQ_T3P5`, `3.85 bpw`) | [`公式`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | **RTX 4060 Ti / 4070 Ti Super / 4080 Super 16GB** & **RTX 4090** (オフロード 0% + DF2) |
| **Muse-Glimmer-1.5-30B** | 公式 / Uncensored | **`Win12G`** (`NVFP4`+`VTQ`, `2.94–3.22 bpw`) | [`公式`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | **RTX 4070 / 4070 Super 12GB** (Full-VRAM + DF2 `VTQ_T3`) |
| **Gemma 4 12B** ⭐ | 公式 / Uncensored | **Pure `NVFP4`** (`4.50 bpw`) | [`公式`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | **`6.25 GiB`** | **RTX 4060 8GB / 4070 12GB / 4060 Ti 16GB / 4090** (+`DFlash NVFP4` `390 MiB`) |
| **Gemma 4 31B** | 公式 / Uncensored | **Pure `NVFP4`** & `Win16G` | [`公式`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | **`16.10`** / `13.98 GiB` | **RTX 4090 24GB** (`NVFP4`) & **16 GB** (`Win16G`) + `DFlash` |
| **Gemma 4 31B** ⭐ | 公式 (`16G` / `12G`) | **`Win16G-DFlash`** / **`Win12G-DFlash`** | [`Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`Win12G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`11.95`** / **`10.24 GiB`** | **16 GB コンシューマー (オフロード 0%)** & **12 GB** (+DFlash + 27L Vision `F16`) |
| **Qwen3-32B** | 公式 / Uncensored | **Pure `NVFP4`** & `Win16G` | [`公式`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | **`17.17`** / **`13.14 GiB`** | **RTX 4090 24GB** (`NVFP4`) & **16 GB** (`Win16G`) + `DFlash` & `0.6B` Companion |
| **Llama-3.3-70B** | 公式 / Uncensored | **Pure `NVFP4`** & `Win32G` | [`公式`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [`Uncensored`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | `36.97` / **`27.95 GiB`** | **RTX 6000 Ada / L40S 48GB** Full-VRAM · **RTX 4090 24GB** 3-Way ハイブリッド |

- **全 30 種の標準 GGML GGUF フォーマット & 公式 `FITQ 1.0` (`.fitq`)**: 標準 GGUF（`Q4_K_M`、`Q5_K_M`、`Q6_K`、`Q8_0`、`IQ4_XS`、`MXFP4`、`GGML_NVFP4`、`BF16` など）や公式 `.fitq` チェックポイント（[`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) や [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) など）を変換なしでそのまま直接読み込めます。

---

## クイックスタート

### 1. ビルドと検証 (Linux & Windows)

**CUDA Toolkit 12.x / 13.x**、**CMake 3.24+**、**Ninja**、および **C++20 コンパイラ**（GCC 13+ / Clang 16+ または MSVC 2022）が必要です。
スタンドアロンの `AdaXceed-Dense` は `fork/profile.cmake`（`AdaXceed-Dense v0.1.0`、`sm_89` ネイティブ SASS、`adx` バイナリエイリアス）を自動的に有効化します。

#### Linux (`x86_64`, RTX 40xx / RTX 6000 Ada / L40S)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# バージョン、ランタイムテレメトリポリシー、CTest スイート、および sm_89 カーネルパリティを確認 (失敗 0 件)
./build-cuda/adx --version
./build-cuda/adx arch-matrix
ctest --test-dir build-cuda --output-on-failure
./build-cuda/adx kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell, RTX 40xx WDDM)

```powershell
# オプション A: ビルド済み Windows x64 Ada sm_89 バイナリ (v0.1.0)
curl.exe -fL https://github.com/wjsghk7664/AdaXceed-Dense/releases/download/v0.1.0/adx-win64-sm89.exe -o adx.exe
.\adx.exe --version
.\adx.exe kcheck --device 0

# オプション B: ソースからビルド
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# バージョン、ランタイムテレメトリポリシー、CTest スイート、および sm_89 カーネルパリティを確認 (失敗 0 件)
.\build-cuda\adx.exe --version
.\build-cuda\adx.exe arch-matrix
ctest --test-dir build-cuda --output-on-failure
.\build-cuda\adx.exe kcheck --device 0
```

### 2. 事前量子化済みモデルバンドルのダウンロード

```bash
# 例 A — RTX 4090 24GB / 48GB (Pure QAT NVFP4 + DFlash-2 + 50L Vision)
hf download karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/muse_nvfp4

# 例 B — 16 GB コンシューマー Ada (RTX 4060 Ti / 4070 Ti Super / 4080 Super)
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models/muse_win16g

# 例 C — 8 GB..24 GB オールラウンダー (Gemma 4 12B Pure NVFP4 + DFlash)
hf download karwin7664/BX-Gemma-4-12B-it-NVFP4 --local-dir ./models/gemma4_12b
```

### 3. Pure Decode・Pure Prefill・バッチベンチマーク & OpenAI サーバーの実行

> Windows PowerShell では、`./build-cuda/adx` を `.\build-cuda\adx.exe` に、行継続文字 `\` を `` ` `` に置き換えてください。

```bash
# 1. Pure AR Decode (M=1、ドラフターなし、標準 sparkDash プロンプトで Best-of-3)
./build-cuda/adx run \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 2. ロスレス単一リクエスト投機的 Pure Decode (DFlash-2、T=0.0 または T=0.7)
./build-cuda/adx run \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 3. TTFT から分離した Pure Prefill (4K / 16K / 32K、Best-of-3)
./build-cuda/adx vx-prefill \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --ctx 32832 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 4. マルチリクエスト Pure Decode & 連続バッチング (sparkDash C=1..16、ビット完全一致パリティ)
./build-cuda/adx bench-serve \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --paged-kv-tokens 16384 \
  --ctx 4096 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity --device 0

# 5. OpenAI HTTP/SSE サーバー + Web UI (Paged Radix KV、Vision、ツール呼び出し、FP4-KV)
./build-cuda/adx serve \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./models/muse_nvfp4/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode int8 \
  --host 127.0.0.1 --port 8080 --ctx 16384 --no-relax --device 0

# 6. 対話型ターミナル REPL (`adx chat`)
./build-cuda/adx chat \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 8192 --device 0
```

---

## `Ada-Dual-8` アーキテクチャとテレメトリ駆動設計

`AdaXceed-Dense` におけるスケジューリング、タイル分割、L2 キャッシュ、および累算方式のすべての判断は、**デバイスごとの実測 CUDA テレメトリ**（`sm_count`、`l2_bytes`、`max_persisting_l2_bytes`、`optin_smem_bytes`、WDDM / TCC ドライバーモード、および **30 us・4 ワープのリアルタイム `FP8 f32/f16` MMA サイクル比プローブ**）から**実行時に導出**され、**GPU カード名の文字列マッチングは一切行いません**。

1. **適応型 FP8 累算 (`F16Block128` vs `F32Direct`)**:
   - コンシューマー向け GeForce RTX 40 シリーズ GPU では、`FP8×FP8->FP32` Tensor Core のスループットが `0.5×` に制限される一方、`FP8×FP8->FP16` は **`2×` フルレート**（RTX 4090 で `660.6 TFLOPS`）で動作します。
   - 初期化時に 30 us のマイクロプローブで実際の `f32/f16` MMA レイテンシ比を計測します（RTX 4090 では `1.71×`）。この比率が `>= 1.35` の場合、AdaXceed は自動的に **`F16Block128`**（128-K ブロック単位の厳密な FP16 累算に正確なブロック `amax` スケーリングを適用して FP32 へ昇格）を選択し、ワークステーション / データセンター向け Ada（`L40S`、`RTX 6000 Ada`）では自動的に **`F32Direct`** を選択します。
2. **ゼロスクラッチ融合 & L2 常駐 `NVFP4 -> FP8 E4M3/128` QMMA (`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`)**:
   - **バッチ Decode (`M = 32..511`, `C = 2..16`)**: `k_ada_nvfp4_fused_fp8_gemm_sm89` は、コアレスされた `[8×64]` `NVFP4-SP` ロード、1 サイクル `PRMT` LUT アンパック、`cvt.rn.f16x2.e4m3x2`、`__hmul2`、厳密な block-128 E2M1 `amax` 正規化、および `sm_89` ネイティブの `cvt.rn.satfinite.e4m3x2.f16x2` を FP8 Tensor Core メインループ内に直接融合します（**重みスクラッチ `0 B`**、**ストリップ分割ゼロ**、**レジスタスピルゼロ**: `64×64` で `94` レジスタ、`128×64` で `128` レジスタ）。
   - **長文 Prefill (`M >= 512`, `4K..32K`)**: `>= 32 MiB` のスクラッチ領域が利用可能な場合は常に L2 常駐 2 パス `64×128` パイプライン（`305 TFLOPS`、スピル `0`）を自動的に有効化し、重みの逆量子化コストを `8..16` 個の M タイルに分散します（VRAM が逼迫している場合はシームレスにゼロスクラッチ融合パスへフォールバック）。
3. **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**:
   - 全 6 段階の `VTQ 1.0` ティア（`64..69`）に対応する、ゼロ SMEM・ゼロシャッフル・ゼロ `xsum` の対称 `s8`（`m ^ 0x80`）`mma.m16n8k32` INT8 Tensor Core カーネルです。`M=1` の 2 スーパータイル/ワープ（`64 rows/CTA`）、適応型 Split-K、およびバンクコンフリクトフリーの SMEM ステージング `VTQ -> E4M3/128` プリフィルを備えています。
4. **Full-VRAM バッチ CUDA Graph、バッチ Prefill & 適応型 L2 (`src/arch/ada/ada_l2_policy.cuh`, `hybrid_engine.cu`)**:
   - すべての同時プロンプトを単一パスで処理する `prefill_batch()`、OOM 時のみ Eager 実行へフォールバックする厳格なバッチ Full-VRAM CUDA Graph キャプチャ、`float4` ベクトル化 3-in-1 カーネル `k_postnorm_res_rmsnorm_f16`、および `24 MB..96 MB` の Ada L2 キャッシュ全体に対応する適応型 L2 ストリップ / 永続化ウィンドウ（`<= 62.5%` L2、WDDM で `50%` / Linux-TCC で `70%`）を搭載しています。
5. **Gemma 4 `head_dim=512` Tensor Core FlashPrefill & ゼロ D2H GPU SpecInfer**:
   - Gemma 4 Global レイヤー向け `80.5 KiB` `mma.m16n8k16` FlashAttention-2 プリフィル（`FlashAttn_Glob` を `9.74×` 高速化）、GPU Dense 残差 SpecInfer (`T=0.7`)、および GPU マスク付き Greedy Argmax（`T=0.0` 文法制約付き）を実装しています。

---

## 対象 Ada ハードウェアマトリクス (テレメトリ駆動)

| SKU / ティア | Arch | SMs | VRAM | L2 キャッシュ | ピーク帯域幅 | FP8 (`f16`-acc) / INT8 | 推奨レシピ |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B NVFP4` + 3-Way ハイブリッドオフロード |
| **RTX 4060 Ti 16GB** *(検証済み)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) & `Gemma-4-12B NVFP4` Full-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` Full-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` Full-VRAM |
| **RTX 4090 24GB** *(検証済み)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | Full-VRAM `AX-Muse-30B-NVFP4` / `Win16G` / `Gemma-4-12B & 31B` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(フルレート `f32`)* | `Llama-3.3-70B` / `Gemma-4-31B` Full-VRAM (`F32Direct` 自動選択) |

---

## 実機検証ベンチマーク (`sparkDash EN` + `sparkDash-KO`)

以下の結果はすべて **`sm_89`** 実機 GPU（**1× RTX 4090 24GB** 定格 450 W TDP および **1× RTX 4060 Ti 16GB** 定格 165 W TDP）上にて、**環境変数のオーバーライドなし**（デフォルト AUTO）、**ウォームアップ除外の Best-of-3 (`--reps 3`)**、**`--no-relax` (`lossless=yes`)**、および標準 **`sparkDash (EN)` + `sparkDash-KO`** プロンプトで実測した値です。

### 1. Pure AR Decode (`M=1`, `T=0.0`, `E[τ]=1.00`) & Pure Prefill (`adx vx-prefill`, `INT8 KV`)

| GPU | モデル & コーデック | VRAM | Pure AR (`code` / `structured`) | `4K` Prefill | `16K` Prefill | `32K` Prefill |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | `6.24 GiB` | **`33.77 tok/s`** | **`1,512.0`** | **`799.6`** | **`478.5`** |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | `12.48 GiB` | **`19.74 tok/s`** | **`962.9`** | **`941.2`** | **`905.9`** |
| **1× RTX 4090 24GB** | **`Gemma-4-12B` (`NVFP4`)** | `6.24 GiB` | **`106.06` / `108.40 tok/s`** *(ルーフライン 99.5%)* | **`6,670.9`** | **`6,435.4`** | **`5,607.4`** |
| **1× RTX 4090 24GB** | **`Muse-30B-Win16G` (`NVFP4+VTQ`)** | `12.48 GiB` | **`62.71` / `62.70 tok/s`** | **`3,896.6`** | **`4,108.5`** | **`3,984.5`** |
| **1× RTX 4090 24GB** | **`AX-Muse-30B-NVFP4` (`Pure QAT NVFP4`)** | `13.89 GiB` | **`55.32` / `55.37 tok/s`** | **`3,755.2`** | **`3,961.4`** | **`3,847.5`** |
| **1× RTX 4090 24GB** | **`Gemma-4-31B` (`Pure NVFP4`)** | `16.10 GiB` | **`44.16` / `44.82 tok/s`** | **`2,841.0`** | **`2,609.7`** | **`2,254.4`** |

### 2. 単一リクエスト・ロスレス投機的 Pure Decode (`C=1`, `T=0.0` & `T=0.7`, `lossless=yes`)

自由 JSON (`json_c1`) と JSON Schema 文法制約付き (`json_guided_c1`) は個別に計測・報告しています。各値は **`tok/s (E[τ])`** 形式で表記しています。

#### A. 1× RTX 4090 24GB — `Gemma-4-12B` (`NVFP4`) & `Gemma-4-31B` (`NVFP4`) (`DFlash B=16`)

| スイート / プロンプト | `Gemma-4-12B` `T=0.0` | `Gemma-4-12B` `T=0.7` | `Gemma-4-31B` `T=0.0` | `Gemma-4-31B` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | **`688.96 (8.50)`** | **`714.52 (9.11)`** | **`448.78 (12.75)`** | **`422.35 (12.14)`** |
| **EN** `code_c1` (`binary_search`) | **`701.34 (8.79)`** | **`679.19 (8.79)`** | **`342.85 (9.81)`** | **`364.24 (10.62)`** |
| **EN** `prose_c1` (hash-map) | `255.75 (3.19)` | `230.17 (2.93)` | `109.00 (3.11)` | `111.00 (3.23)` |
| **EN** `json_c1` (**自由 JSON**) | `400.86 (5.00)` | `415.09 (5.31)` | `241.20 (6.89)` | `237.08 (6.89)` |
| **EN** `json_guided_c1` (**文法制約付き**) | **`599.05 (8.23)`** | **`561.04 (7.97)`** | `225.07 (6.71)` | `238.92 (7.29)` |
| **KO** `structured_c1` (`1→200`) | **`759.25 (9.44)`** | **`796.94 (10.20)`** | **`500.54 (14.17)`** | **`466.59 (13.42)`** |
| **KO** `code_c1` (`binary_search`) | **`644.67 (8.23)`** | **`664.16 (8.79)`** | **`399.01 (11.59)`** | **`360.91 (10.62)`** |
| **KO** `prose_c1` (hash-map) | `152.38 (1.89)` | `143.67 (1.85)` | `74.55 (2.12)` | `72.00 (2.09)` |
| **KO** `json_c1` (**自由 JSON**) | `479.30 (6.07)` | `511.58 (6.71)` | `231.39 (6.71)` | `263.04 (7.73)` |
| **KO** `json_guided_c1` (**文法制約付き**) | **`572.63 (7.97)`** | **`634.07 (9.11)`** | `247.92 (7.50)` | `264.58 (8.23)` |

#### B. 1× RTX 4090 24GB & 1× RTX 4060 Ti 16GB — `Muse-30B-Win16G` & `AX-Muse-30B-NVFP4` (`DFlash-2 B=16`)

| スイート / プロンプト | 4060 Ti `Win16G` `T=0.0` | 4090 `Win16G` `T=0.0` | 4090 `Win16G` `T=0.7` | 4090 `AX-NVFP4` `T=0.0` | 4090 `AX-NVFP4` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | `226.74 (15.94)` | **`746.99 (15.94)`** | **`739.59 (15.94)`** | **`672.66 (15.94)`** | **`666.81 (15.94)`** |
| **EN** `code_c1` (`binary_search`) | `205.73 (14.50)` | **`664.50 (14.50)`** | **`658.28 (14.50)`** | `504.70 (11.59)` | `528.43 (12.71)` |
| **EN** `prose_c1` (hash-map) | `57.20 (3.98)` | `187.90 (3.98)` | `194.94 (4.18)` | `192.53 (4.55)` | `222.22 (5.31)` |
| **EN** `json_c1` (**自由 JSON**) | `108.68 (7.50)` | `357.88 (7.50)` | `436.00 (9.11)` | `313.81 (7.29)` | `389.08 (9.11)` |
| **EN** `json_guided_c1` (**文法制約**) | `113.20 (7.97)` | `382.46 (8.23)` | `405.81 (8.79)` | `355.51 (8.50)` | `365.76 (8.79)` |
| **KO** `structured_c1` (`1→200`) | `227.29 (15.94)` | **`744.36 (15.94)`** | **`738.44 (15.94)`** | **`669.97 (15.94)`** | **`666.75 (15.94)`** |
| **KO** `code_c1` (`binary_search`) | `176.87 (12.43)` | `570.95 (12.43)` | **`656.65 (14.50)`** | **`607.44 (14.50)`** | **`602.77 (14.50)`** |
| **KO** `prose_c1` (hash-map) | `44.16 (3.07)` | `145.89 (3.11)` | `131.85 (2.77)` | `129.82 (3.07)` | `127.02 (2.97)` |
| **KO** `json_c1` (**自由 JSON**) | `123.32 (8.50)` | `405.27 (8.50)` | **`462.04 (9.81)`** | `332.34 (7.73)` | **`493.22 (11.59)`** |
| **KO** `json_guided_c1` (**文法制約**) | `112.79 (7.97)` | `357.46 (7.73)` | `418.36 (9.11)` | `321.81 (7.73)` | **`480.40 (11.59)`** |

### 3. マルチリクエスト Pure Decode スケーリング (`C=1..16`, `DFlash`/`DFlash-2` ロスレス, `T=0.0`, Best-of-3)

主要指標は **Pure Decode (`tok/s`)** です。カッコ内には `E2E agg`（プロンプトのプリフィル時間を含む合計スループット）および `TTFT` を併記しています。

| モデル & コーデック | ワークロード | GPU | `C=1` Pure Dec | `C=4` Pure Dec | `C=8` Pure Dec | `C=16` Pure Dec (`E2E agg`) | `E[τ]` / `parity` |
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

## ライセンス

MIT ライセンスです。詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
[`AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) (`sm_80`/`sm_86`) および [`BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) (`sm_120a`/`sm_121a`) とともに、**CUDAXceed** ファミリーの一員です。
