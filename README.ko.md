# AdaXceed-Dense (`adx`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/AdaXceed-Dense/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-2563EB.svg" alt="Release v0.1.0" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-Ada%20Lovelace%20sm__89-76B900.svg" alt="CUDA Ada Lovelace sm_89" /></a>
  <a href="#ada-호환-사전-양자화-모델-허브"><img src="https://img.shields.io/badge/Formats-Ada--Dual--8%20%7C%20NVFP4%20%7C%20VTQ%20%7C%20FITQ%20%7C%2030%20GGUF-F59E0B.svg" alt="양자화 포맷" /></a>
  <a href="#실기-검증-벤치마크-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204090-747%20C%3D1%20%7C%202,664%20C%3D16%20순수%20디코딩-059669.svg" alt="RTX 4090 순수 디코딩" /></a>
  <a href="#실기-검증-벤치마크-sparkdash-en--sparkdash-ko"><img src="https://img.shields.io/badge/RTX%204060%20Ti%2016GB-227%20C%3D1%20%7C%20522%20C%3D16%20순수%20디코딩-0284C7.svg" alt="RTX 4060 Ti 16GB 순수 디코딩" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 생태계 통합 수렴 (`AdaXceed-Dense` · `adx` (+ unified `vx` alias))** — NVIDIA Ada Lovelace (`sm_89`: RTX 4060 Ti–4090, L40S, RTX 6000 Ada) 전용으로 `CUDAXceed v1.0.0` SSOT에서 동기화되었습니다.
> - 기존 658개 파일 모노레포 포크에서 **CUDAXceed v1.0.0 SSOT** 기반 **경량 178개 파일 독립 Dense/VLM 저장소**로 다이어트 완료(**MoE 데드웨이트 0%**, `-DADX_CUDA_ARCH=89-real` 독립 `CMakeLists.txt` v1.0.0 + 통합 GitHub Actions CI + `audit_ptxas_spills.py`).
> - **`Ada-Dual-8`** 핵심 최적화(`sm_89` 제로-스크래치 퓨즈드 `NVFP4->FP8` QMMA, `AdaPair-S8` Direct-IMMA, `D=512` TC FlashPrefill, 제로-D2H GPU SpecInfer + masked greedy argmax, RAII `ScopedStreamCapture`, 비균일 SWA KV stride)를 100% 보존했습니다.
> - 생태계 통합 Dense v1.0.0 업그레이드(**TP=2/TP=4 Extreme Collectives**, **Split-K Flash-Decoding**, **Pipeline Parallelism `pp_engine.cu`**, `kv_page_pool`, `gguf_writer`, `fitq1_tp2_backend.cu`, `lora_adapter`, **Hyper-W3** 정책, 통합 `vx::KvInvalidatedError`, 3개국어 WebUI)를 반영했습니다.
> - Linux GCC 13.3 `-Werror` **4/4 CTest PASS**(경고 0건)를 통과했으며, 정식 `v1.0.0` 태그·배포 전 저용량/고용량 Vast.ai 실측 벤치마크를 진행할 예정입니다.
<!-- XCEED_V1_CONVERGENCE_END -->

**AdaXceed-Dense (`adx`)**는 **NVIDIA Ada Lovelace (`sm_89`)** GPU 전용 네이티브 C++20/CUDA 추론 엔진입니다. **GPU 카드명 하드코딩 0%** 원칙하에 **소비자 주력 GeForce RTX 40 시리즈**(`RTX 4060 8GB`, `RTX 4060 Ti 16GB`, `RTX 4070 / 4070 Super 12GB`, `RTX 4070 Ti Super / 4080 Super 16GB`, `RTX 4090 24GB` — Windows WDDM 및 Linux)를 최우선으로 최적화하며 **워크스테이션·데이터센터 Ada**(`RTX 6000 Ada`, `L40S`)까지 하나의 런타임 적응형 경로로 지원합니다.

핵심 **`Ada-Dual-8`** 마이크로아키텍처(**`AdaPair-S8` Direct-IMMA** + **Zero-Scratch Fused 및 L2 상주 `NVFP4 -> FP8 E4M3/128` QMMA**)를 기반으로 **`NVFP4`**, **`NVFP4+VTQ`**, **공식 `FITQ 1.0` (`.fitq`)**, **`FITQ-128` / `VTQ-128`**, 그리고 **30종 전체 GGML GGUF 포맷**을 **범용 Dense 및 비전-언어 트랜스포머**(`Muse-Glimmer-1.5-30B`, `Gemma 2/3/4 12B & 31B`, `Llama 3/3.1/3.2/3.3/4`, `Qwen 2/2.5/3`, `Mistral`/`Ministral`/`Devstral`/`Codestral`, `Phi-3/4`, `DeepSeek-R1-Distill`, `EXAONE`)에서 **100% 무손실 `DFlash`/`DFlash-2` 투기 디코딩**, **네이티브 비전·툴콜링**, **Paged Radix KV / 4비트 FP4-KV**, **3-Way 하이브리드 오프로딩**과 함께 실행합니다.

### 핵심 성과 (순수 디코딩 및 순수 프리필 · `sparkDash EN + KO` · Best-of-3 · `lossless=yes` · 기본 AUTO)

- **1× GeForce RTX 4090 24GB (`sm_89`, 128 SMs, 72 MB L2, 100% 풀-VRAM)**:
  - **[`AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4)** (`순수 QAT NVFP4`, `13.89 GiB` VRAM): 순수 AR **`55.37 tok/s`**, `DFlash-2` `C=1` **`672.66` (EN) / `669.97 tok/s` (KO)** (`T=0.0`, `E[τ]=15.94`), 한국어 자유 JSON **`493.22 tok/s`** (`T=0.7`), `C=16` 순수 디코딩 **`2,664.43 tok/s`** (`1,798.7 E2E`, `TTFT 45.9 ms`, `parity=16/16` — `1× RTX 3090` 대비 `+38%` 및 `2× RTX 3090 TP=2` 상회), 순수 프리필 **`3,755.2 / 3,961.4 / 3,847.5 tok/s`** (`4K / 16K / 32K`).
  - **[`BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ)** (`3.85 bpw`, `12.48 GiB`): 순수 AR **`62.71 tok/s`**, `DFlash-2` `C=1` **`746.99` (EN) / `744.36 tok/s` (KO)** (`code 664.50`), `C=16` 순수 디코딩 **`2,483.10 tok/s`** (`parity=16/16`), 순수 프리필 **`3,896.6 / 4,108.5 / 3,984.5 tok/s`** (`4K / 16K / 32K`).
  - **[`BX-Gemma-4-12B-it-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4)** (`순수 NVFP4`, `6.24 GiB`): 순수 AR **`108.40 tok/s`** (**DRAM 루프라인 `99.5%`**), `DFlash` `C=1` 한국어 **`796.94 tok/s`** / 영문 **`714.52 tok/s`** (`code 701.34`, `json_guided 634.07`), `C=16` 순수 디코딩 **`2,081.28 tok/s`** (`1,978.0 E2E`, `TTFT 6.9 ms`, `parity=16/16`), 순수 프리필 **`6,670.9 / 6,435.4 / 5,607.4 tok/s`** (`4K / 16K / 32K`).
  - **[`BX-Gemma-4-31B-it-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ)** (`순수 NVFP4`, `16.10 GiB`): 순수 AR **`44.82 tok/s`**, `DFlash` `C=1` 한국어 **`500.54 tok/s`** / 영문 **`448.78 tok/s`** (`code 399.01`), `C=16` 순수 디코딩 **`1,224.97 tok/s`** (`1,131.4 E2E`, `TTFT 18.0 ms`, `parity=16/16`, RTX 3090 대비 `+39.7%`), 순수 프리필 **`2,841.0 / 2,609.7 / 2,254.4 tok/s`** (`4K / 16K / 32K`).
- **1× GeForce RTX 4060 Ti 16GB (`sm_89`, 34 SMs, 32 MB L2, 가성비 소비자 티어, 100% 풀-VRAM)**:
  - **`Muse-30B-Win16G` (`12.48 GiB`)**: 순수 AR **`19.74 tok/s`**, `DFlash-2` `C=1` **`227.29` (KO) / `226.74 tok/s` (EN)**, `C=16` 순수 디코딩 **`521.86 tok/s`** (`parity=16/16`), 순수 프리필 **`962.9 / 941.2 / 905.9 tok/s`** (`4K / 16K / 32K`).
  - **`Gemma-4-12B NVFP4` (`6.24 GiB`)**: 순수 AR **`33.77 tok/s`**, 순수 프리필 **`1,512.0 / 799.6 / 478.5 tok/s`** (`4K / 16K / 32K`).

**빠른 이동:** [모델 허브](#ada-호환-사전-양자화-모델-허브) · [빠른 시작](#빠른-시작) · [Ada-Dual-8 아키텍처](#ada-dual-8-아키텍처-및-텔레메트리-기반-설계) · [Ada 하드웨어 매트릭스](#타깃-ada-하드웨어-매트릭스-텔레메트리-자동-적응) · [실기 벤치마크 (RTX 4090 · 4060 Ti)](#실기-검증-벤치마크-sparkdash-en--sparkdash-ko) · [라이선스](#라이선스)

---

## Ada 호환 사전 양자화 모델 허브

**중복 양자화 0건**: AdaXceed는 기존 **`BX-*` (`NVFP4` / `NVFP4+VTQ`)**, **`AX-*` (`FITQ`)**, **`VX-*` (`VTQ`)** 체크포인트를 별도 재양자화 없이 풀스피드 `Ada-Dual-8` 경로로 네이티브 실행합니다. 기존 HuggingFace 허브에 사전 변환본이 없던 **`Muse-Glimmer-1.5-30B` 순수 QAT `NVFP4`**(공식 원본 및 무검열)만 신규 비트 일치 `AX-*` 저장소로 추가 배포했습니다.

### 1. Ada 소비자 및 플래그십 주력 스위트 (`NVFP4` 및 `NVFP4+VTQ`)

| 모델군 | 변형 | 가중치 레시피 | HuggingFace 저장소 | 용량 / VRAM | 권장 Ada GPU 티어 |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Muse-Glimmer-1.5-30B** *(신규)* | 공식 원본 | **순수 QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | **`14.61 GiB`** (`13.89G` VRAM) | **RTX 4090 24GB / RTX 6000 Ada / L40S** (Meta QAT 100% 비트 일치 + DF2 + 50L 비전) |
| **Muse-Glimmer-1.5-30B** *(신규)* | 무검열 | **순수 QAT `NVFP4`** (`4.50 bpw`) | [`karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4`](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | **`14.61 GiB`** (`13.89G` VRAM) | **RTX 4090 24GB / RTX 6000 Ada / L40S** (무검열 QAT 비트 일치 + DF2 + 50L 비전) |
| **Muse-Glimmer-1.5-30B** ⭐ | 공식 / 무검열 | **`Win16G`** (`NVFP4`+`VTQ_T3P5`, `3.85 bpw`) | [`공식`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`무검열`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | **`12.48 GiB`** | **RTX 4060 Ti / 4070 Ti Super / 4080 Super 16GB** 및 **RTX 4090** (0% 오프로드 + DF2) |
| **Muse-Glimmer-1.5-30B** | 공식 / 무검열 | **`Win12G`** (`NVFP4`+`VTQ`, `2.94–3.22 bpw`) | [`공식`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) · [`무검열`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | **`10.43` / `9.53 GiB`** | **RTX 4070 / 4070 Super 12GB** (풀-VRAM + DF2 `VTQ_T3`) |
| **Gemma 4 12B** ⭐ | 공식 / 무검열 | **순수 `NVFP4`** (`4.50 bpw`) | [`공식`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`무검열`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | **`6.25 GiB`** | **RTX 4060 8GB / 4070 12GB / 4060 Ti 16GB / 4090** (+`DFlash NVFP4` `390 MiB`) |
| **Gemma 4 31B** | 공식 / 무검열 | **순수 `NVFP4`** · `Win16G` | [`공식`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) · [`무검열`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | **`16.10`** / `13.98 GiB` | **RTX 4090 24GB** (`NVFP4`) · **16 GB** (`Win16G`) + `DFlash` |
| **Gemma 4 31B** ⭐ | 공식 (`16G` / `12G`) | **`Win16G-DFlash`** / **`Win12G-DFlash`** | [`Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`Win12G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | **`11.95`** / **`10.24 GiB`** | **16 GB 소비자 (0% 오프로드)** · **12 GB** (+DFlash + 27L 비전 `F16`) |
| **Qwen3-32B** | 공식 / 무검열 | **순수 `NVFP4`** · `Win16G` | [`공식`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`무검열`](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | **`17.17`** / **`13.14 GiB`** | **RTX 4090 24GB** (`NVFP4`) · **16 GB** (`Win16G`) + `DFlash` 및 `0.6B` Companion |
| **Llama-3.3-70B** | 공식 / 무검열 | **순수 `NVFP4`** · `Win32G` | [`공식`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) · [`무검열`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | `36.97` / **`27.95 GiB`** | **RTX 6000 Ada / L40S 48GB** 풀-VRAM · **RTX 4090 24GB** 3-Way 하이브리드 |

- **30종 전체 GGML GGUF 포맷 및 공식 `FITQ 1.0` (`.fitq`) 지원**: 모든 표준 GGUF(`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`, `MXFP4`, `GGML_NVFP4`, `BF16` 등)와 공식 `.fitq` 체크포인트([`Muse-Glimmer-1.5-30B-FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw), [`AX-Gemma-4-31B-it-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) 등)를 변환 없이 바로 실행할 수 있습니다.

---

## 빠른 시작

### 1. 빌드 및 검증 (Linux 및 Windows)

**CUDA Toolkit 12.x / 13.x**, **CMake 3.24+**, **Ninja**, **C++20 컴파일러**(GCC 13+ / Clang 16+ 또는 MSVC 2022)가 필요합니다.
독립 `AdaXceed-Dense` 저장소는 `fork/profile.cmake`(`AdaXceed-Dense v0.1.0`, `sm_89` 네이티브 SASS, `adx` 바이너리 별칭)를 자동으로 활성화합니다.

#### Linux (`x86_64`, RTX 40xx / RTX 6000 Ada / L40S)

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# 버전, 런타임 텔레메트리 정책, CTest, sm_89 커널 정합성(0 failure) 검증
./build-cuda/adx --version
./build-cuda/adx arch-matrix
ctest --test-dir build-cuda --output-on-failure
./build-cuda/adx kcheck --device 0
```

#### Windows (`x64`, VS 2022 Native Tools PowerShell, RTX 40xx WDDM)

```powershell
# 방법 A: Windows x64 Ada sm_89 사전 빌드 바이너리 다운로드 (v0.1.0)
curl.exe -fL https://github.com/wjsghk7664/AdaXceed-Dense/releases/download/v0.1.0/adx-win64-sm89.exe -o adx.exe
.\adx.exe --version
.\adx.exe kcheck --device 0

# 방법 B: 소스 빌드
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda --parallel

# 버전, 런타임 텔레메트리 정책, CTest, sm_89 커널 정합성(0 failure) 검증
.\build-cuda\adx.exe --version
.\build-cuda\adx.exe arch-matrix
ctest --test-dir build-cuda --output-on-failure
.\build-cuda\adx.exe kcheck --device 0
```

### 2. 사전 양자화 모델 번들 다운로드

```bash
# 예시 A — RTX 4090 24GB / 48GB (순수 QAT NVFP4 + DFlash-2 + 50L 비전)
hf download karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4 --local-dir ./models/muse_nvfp4

# 예시 B — 16 GB 소비자 Ada (RTX 4060 Ti / 4070 Ti Super / 4080 Super)
hf download karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ --local-dir ./models/muse_win16g

# 예시 C — 8 GB..24 GB 올라운더 (Gemma 4 12B 순수 NVFP4 + DFlash)
hf download karwin7664/BX-Gemma-4-12B-it-NVFP4 --local-dir ./models/gemma4_12b
```

### 3. 순수 디코딩 · 순수 프리필 · 배치 벤치마크 · OpenAI 서버 실행

> Windows PowerShell에서는 `./build-cuda/adx`를 `.\build-cuda\adx.exe`로, `\`를 `` ` ``로 바꿔 실행하세요.

```bash
# 1. 순수 AR 디코딩 (M=1, 드래프터 없음, 표준 sparkDash 프롬프트 Best-of-3)
./build-cuda/adx run \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 2. 100% 무손실 단일 요청 투기 순수 디코딩 (DFlash-2, T=0.0 또는 T=0.7)
./build-cuda/adx run \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json \
  --ctx 8192 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --device 0

# 3. TTFT와 분리된 순수 프리필 벤치마크 (4K / 16K / 32K, Best-of-3)
./build-cuda/adx vx-prefill \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter none --ctx 32832 \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --device 0

# 4. 다중 요청 순수 디코딩 및 연속 배칭 벤치마크 (sparkDash C=1..16, 비트 일치 검증)
./build-cuda/adx bench-serve \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --prompt-file ./benchmarks/prompts/qwen4_35b/sparkdash/structured_c16.json \
  --concurrency 1,4,8,16 --max-slots 16 --paged-kv-tokens 16384 \
  --ctx 4096 --max-tokens 256 --temp 0.0 --no-relax --reps 3 --verify-parity --device 0

# 5. OpenAI HTTP/SSE 서버 + 웹 UI (Paged Radix KV, 비전, 툴콜링, FP4-KV)
./build-cuda/adx serve \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --mmproj ./models/muse_nvfp4/muse_glimmer_1_5_vision_qat_mxfp8_nvfp4.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode int8 \
  --host 127.0.0.1 --port 8080 --ctx 16384 --no-relax --device 0

# 6. 대화형 터미널 REPL (`adx chat`)
./build-cuda/adx chat \
  --model ./models/muse_nvfp4/muse_glimmer_1_5_30b_blackwell_nvfp4.gguf \
  --drafter ./models/muse_nvfp4/muse_glimmer_1_5_30b_dflash2_nvfp4.gguf \
  --ctx 8192 --device 0
```

---

## `Ada-Dual-8` 아키텍처 및 텔레메트리 기반 설계

`AdaXceed-Dense`의 모든 스케줄링·타일·L2·누적 정책은 **GPU 카드명 문자열 하드코딩 0%**로, 런타임 디바이스별 CUDA 텔레메트리(`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM/TCC 드라이버 모드, 그리고 **30 us 4-워프 실측 `FP8 f32/f16` MMA 사이클 비율 프로브**)에서 동적으로 도출됩니다.

1. **적응형 FP8 누적 모드 (`F16Block128` vs `F32Direct`)**:
   - 소비자용 GeForce RTX 40 시리즈는 `FP8×FP8->FP32` Tensor Core 처리량이 `0.5×`로 제한되지만 `FP8×FP8->FP16`은 **`2×` 풀레이트**(RTX 4090 기준 `660.6 TFLOPS`)로 동작합니다.
   - 초기화 시 30 us 마이크로 프로브로 실제 `f32/f16` MMA 지연 비율(RTX 4090 실측 `1.71×`)을 측정해 `>= 1.35`이면 **`F16Block128`**(정확한 블록-128 `amax` 스케일링 기반 FP16 누적 → FP32 승격)을, 워크스테이션/데이터센터 Ada(`L40S`, `RTX 6000 Ada`)에서는 **`F32Direct`**를 자동 선택합니다.
2. **Zero-Scratch Fused 및 L2 상주 `NVFP4 -> FP8 E4M3/128` QMMA (`src/arch/ada/ada_nvfp4_e4m3_sm89.cuh`)**:
   - **배치 디코딩 (`M = 32..511`, `C = 2..16`)**: `k_ada_nvfp4_fused_fp8_gemm_sm89`가 코얼레스드 `[8×64]` `NVFP4-SP` 로드, 1사이클 `PRMT` LUT 언팩, `cvt.rn.f16x2.e4m3x2`, `__hmul2`, 정확한 블록-128 E2M1 `amax` 정규화, 그리고 네이티브 `sm_89` `cvt.rn.satfinite.e4m3x2.f16x2`를 FP8 Tensor Core 메인루프 안에 직접 융합합니다(**가중치 VRAM 스크래치 `0 B`**, **스트립 분할 `0`**, **레지스터 스필 `0`** — `64×64` `94 regs` / `128×64` `128 regs`).
   - **장문 프리필 (`M >= 512`, `4K..32K`)**: 스크래치가 `32 MiB` 이상이면 L2 상주 2-Pass `64×128` 파이프라인(`305 TFLOPS`, `0` 스필)으로 자동 전환해 가중치 언팩 비용을 `8..16`개 M-타일에 걸쳐 분할 상각합니다(VRAM 여유가 부족하면 자동으로 Zero-Scratch Fused로 폴백).
3. **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**:
   - 6종 `VTQ 1.0` 티어(`64..69`) 전체를 대상으로 Zero-SMEM, Zero-Shuffle, Zero-`xsum` 대칭 `s8` (`m ^ 0x80`) `mma.m16n8k32` INT8 Tensor Core를 구동하며, `M=1` 2-슈퍼타일/워프(`64 rows/CTA`), 적응형 Split-K, 그리고 뱅크 충돌 없는 SMEM 스테이징 `VTQ -> E4M3/128` 프리필을 제공합니다.
4. **풀-VRAM 배치 CUDA Graph · 배치 프리필 · 적응형 L2 (`src/arch/ada/ada_l2_policy.cuh`, `hybrid_engine.cu`)**:
   - 모든 동시 프롬프트를 단일 패스로 처리하는 `prefill_batch()`, OOM 시에만 안전하게 eager로 폴백하는 배치 풀-VRAM CUDA Graph 캡처, `float4` 벡터화 3-in-1 `k_postnorm_res_rmsnorm_f16`, 그리고 `24 MB..96 MB` Ada L2 캐시에 맞춘 적응형 스트립(`<= 62.5%` L2) 및 L2 영속 윈도우(WDDM `50%` / Linux-TCC `70%`)를 제공합니다.
5. **Gemma 4 `head_dim=512` Tensor Core FlashPrefill 및 Zero-D2H GPU SpecInfer**:
   - Gemma 4 Global 레이어용 `80.5 KiB` `mma.m16n8k16` FlashAttention-2 프리필(`FlashAttn_Glob` `9.74×` 가속), GPU Dense 잔차 SpecInfer(`T=0.7`), 및 GPU 마스킹 그리디 Argmax(`T=0.0` Grammar-Guided)를 제공합니다.

---

## 타깃 Ada 하드웨어 매트릭스 (텔레메트리 자동 적응)

| SKU / 티어 | 아키텍처 | SM 수 | VRAM | L2 캐시 | 최대 대역폭 | FP8 (`f16`-acc) / INT8 | 권장 레시피 |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B NVFP4` + 3-Way 하이브리드 오프로드 |
| **RTX 4060 Ti 16GB** *(실기 검증)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) 및 `Gemma-4-12B NVFP4` 풀-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` 풀-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` 풀-VRAM |
| **RTX 4090 24GB** *(실기 검증)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | 풀-VRAM `AX-Muse-30B-NVFP4` / `Win16G` / `Gemma-4-12B & 31B` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(풀레이트 `f32`)* | `Llama-3.3-70B` / `Gemma-4-31B` 풀-VRAM (`F32Direct` 자동 선택) |

---

## 실기 검증 벤치마크 (`sparkDash EN` + `sparkDash-KO`)

아래 모든 수치는 **환경변수 개입 0개(기본 AUTO)**, **워밍업 제외 3회 측정 최고치(`--reps 3` Best-of-3)**, **`--no-relax` (`lossless=yes`)**, 표준 **`sparkDash (EN)` + `sparkDash-KO`** 프롬프트 규약으로 실기 **`sm_89`** GPU(**1× RTX 4090 24GB** 정격 450 W TDP 및 **1× RTX 4060 Ti 16GB** 정격 165 W TDP)에서 측정했습니다.

### 1. 순수 AR 디코딩 (`M=1`, `T=0.0`, `E[τ]=1.00`) 및 순수 프리필 (`adx vx-prefill`, `INT8 KV`)

| GPU | 모델 및 코덱 | VRAM | 순수 AR (`code` / `structured`) | `4K` 프리필 | `16K` 프리필 | `32K` 프리필 |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | `6.24 GiB` | **`33.77 tok/s`** | **`1,512.0`** | **`799.6`** | **`478.5`** |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | `12.48 GiB` | **`19.74 tok/s`** | **`962.9`** | **`941.2`** | **`905.9`** |
| **1× RTX 4090 24GB** | **`Gemma-4-12B` (`NVFP4`)** | `6.24 GiB` | **`106.06` / `108.40 tok/s`** *(루프라인 99.5%)* | **`6,670.9`** | **`6,435.4`** | **`5,607.4`** |
| **1× RTX 4090 24GB** | **`Muse-30B-Win16G` (`NVFP4+VTQ`)** | `12.48 GiB` | **`62.71` / `62.70 tok/s`** | **`3,896.6`** | **`4,108.5`** | **`3,984.5`** |
| **1× RTX 4090 24GB** | **`AX-Muse-30B-NVFP4` (`순수 QAT NVFP4`)** | `13.89 GiB` | **`55.32` / `55.37 tok/s`** | **`3,755.2`** | **`3,961.4`** | **`3,847.5`** |
| **1× RTX 4090 24GB** | **`Gemma-4-31B` (`순수 NVFP4`)** | `16.10 GiB` | **`44.16` / `44.82 tok/s`** | **`2,841.0`** | **`2,609.7`** | **`2,254.4`** |

### 2. 단일 요청 무손실 순수 투기 디코딩 (`C=1`, `T=0.0` 및 `T=0.7`, `lossless=yes`)

자유 JSON(`json_c1`)과 JSON Schema Grammar-Guided(`json_guided_c1`)를 분리 측정·보고합니다. 표기 형식은 **`tok/s (E[τ])`**입니다.

#### A. 1× RTX 4090 24GB — `Gemma-4-12B` (`NVFP4`) 및 `Gemma-4-31B` (`NVFP4`) (`DFlash B=16`)

| 스위트 / 프롬프트 | `Gemma-4-12B` `T=0.0` | `Gemma-4-12B` `T=0.7` | `Gemma-4-31B` `T=0.0` | `Gemma-4-31B` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | **`688.96 (8.50)`** | **`714.52 (9.11)`** | **`448.78 (12.75)`** | **`422.35 (12.14)`** |
| **EN** `code_c1` (`binary_search`) | **`701.34 (8.79)`** | **`679.19 (8.79)`** | **`342.85 (9.81)`** | **`364.24 (10.62)`** |
| **EN** `prose_c1` (hash-map) | `255.75 (3.19)` | `230.17 (2.93)` | `109.00 (3.11)` | `111.00 (3.23)` |
| **EN** `json_c1` (**자유 JSON**) | `400.86 (5.00)` | `415.09 (5.31)` | `241.20 (6.89)` | `237.08 (6.89)` |
| **EN** `json_guided_c1` (**Grammar-Guided**) | **`599.05 (8.23)`** | **`561.04 (7.97)`** | `225.07 (6.71)` | `238.92 (7.29)` |
| **KO** `structured_c1` (`1→200`) | **`759.25 (9.44)`** | **`796.94 (10.20)`** | **`500.54 (14.17)`** | **`466.59 (13.42)`** |
| **KO** `code_c1` (`binary_search`) | **`644.67 (8.23)`** | **`664.16 (8.79)`** | **`399.01 (11.59)`** | **`360.91 (10.62)`** |
| **KO** `prose_c1` (hash-map) | `152.38 (1.89)` | `143.67 (1.85)` | `74.55 (2.12)` | `72.00 (2.09)` |
| **KO** `json_c1` (**자유 JSON**) | `479.30 (6.07)` | `511.58 (6.71)` | `231.39 (6.71)` | `263.04 (7.73)` |
| **KO** `json_guided_c1` (**Grammar-Guided**) | **`572.63 (7.97)`** | **`634.07 (9.11)`** | `247.92 (7.50)` | `264.58 (8.23)` |

#### B. 1× RTX 4090 24GB 및 1× RTX 4060 Ti 16GB — `Muse-30B-Win16G` 및 `AX-Muse-30B-NVFP4` (`DFlash-2 B=16`)

| 스위트 / 프롬프트 | 4060 Ti `Win16G` `T=0.0` | 4090 `Win16G` `T=0.0` | 4090 `Win16G` `T=0.7` | 4090 `AX-NVFP4` `T=0.0` | 4090 `AX-NVFP4` `T=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` (`1→200`) | `226.74 (15.94)` | **`746.99 (15.94)`** | **`739.59 (15.94)`** | **`672.66 (15.94)`** | **`666.81 (15.94)`** |
| **EN** `code_c1` (`binary_search`) | `205.73 (14.50)` | **`664.50 (14.50)`** | **`658.28 (14.50)`** | `504.70 (11.59)` | `528.43 (12.71)` |
| **EN** `prose_c1` (hash-map) | `57.20 (3.98)` | `187.90 (3.98)` | `194.94 (4.18)` | `192.53 (4.55)` | `222.22 (5.31)` |
| **EN** `json_c1` (**자유 JSON**) | `108.68 (7.50)` | `357.88 (7.50)` | `436.00 (9.11)` | `313.81 (7.29)` | `389.08 (9.11)` |
| **EN** `json_guided_c1` (**Grammar**) | `113.20 (7.97)` | `382.46 (8.23)` | `405.81 (8.79)` | `355.51 (8.50)` | `365.76 (8.79)` |
| **KO** `structured_c1` (`1→200`) | `227.29 (15.94)` | **`744.36 (15.94)`** | **`738.44 (15.94)`** | **`669.97 (15.94)`** | **`666.75 (15.94)`** |
| **KO** `code_c1` (`binary_search`) | `176.87 (12.43)` | `570.95 (12.43)` | **`656.65 (14.50)`** | **`607.44 (14.50)`** | **`602.77 (14.50)`** |
| **KO** `prose_c1` (hash-map) | `44.16 (3.07)` | `145.89 (3.11)` | `131.85 (2.77)` | `129.82 (3.07)` | `127.02 (2.97)` |
| **KO** `json_c1` (**자유 JSON**) | `123.32 (8.50)` | `405.27 (8.50)` | **`462.04 (9.81)`** | `332.34 (7.73)` | **`493.22 (11.59)`** |
| **KO** `json_guided_c1` (**Grammar**) | `112.79 (7.97)` | `357.46 (7.73)` | `418.36 (9.11)` | `321.81 (7.73)` | **`480.40 (11.59)`** |

### 3. 다중 요청 순수 디코딩 스케일링 (`C=1..16`, `DFlash`/`DFlash-2` 무손실, `T=0.0`, Best-of-3)

기본 지표는 **순수 디코딩(`tok/s`)**이며, 프롬프트 프리필을 포함한 `E2E agg` 및 `TTFT`는 괄호 안에 병기했습니다.

| 모델 및 코덱 | 워크로드 | GPU | `C=1` 순수 디코딩 | `C=4` 순수 디코딩 | `C=8` 순수 디코딩 | `C=16` 순수 디코딩 (`E2E agg`) | `E[τ]` / `parity` |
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

## 라이선스

MIT License — 자세한 내용은 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
**CUDAXceed** 패밀리의 일원으로 [`AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) (`sm_80`/`sm_86`) 및 [`BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) (`sm_120a`/`sm_121a`)와 함께 제공됩니다.
