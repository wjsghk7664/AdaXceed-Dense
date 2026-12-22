# CUDAXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong>
</p>

<p align="center">
  <a href="#아키텍처--모델-지원-매트릭스"><img src="https://img.shields.io/badge/GPUs-Pascal..Blackwell%20sm__61..sm__121a-76B900.svg" alt="GPUs: sm_61..sm_121a" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/CUDA-12.8%2F12.9%20%7C%2013.x-2563EB.svg" alt="CUDA 12.8/12.9 | 13.x" /></a>
  <a href="#xceed-생태계-허브-앤-스포크-구조"><img src="https://img.shields.io/badge/Scope-MoE%2FHybrid%20%2B%20Universal%20Dense%2FVLM-0D9488.svg" alt="MoE/Hybrid + Universal Dense/VLM" /></a>
  <a href="#빠른-시작"><img src="https://img.shields.io/badge/Platforms-Linux%20x64%2FARM64%20%7C%20Windows%20x64-6366F1.svg" alt="Platforms" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

<p align="center">
  <strong>Xceed 생태계 전체의 중심축이 되는 통합 C++20/CUDA 업스트림 추론 엔진 — NVIDIA Pascal(<code>sm_61</code>)부터 Blackwell(<code>sm_121a</code>)까지 전 아키텍처와 프론티어 MoE/하이브리드 및 범용 Dense/VLM 모델을 단일 표준 <code>vx</code> 바이너리 체계로 구동합니다.</strong>
</p>

<p align="center">
  <a href="#빠른-시작">빠른 시작</a> &nbsp;·&nbsp;
  <a href="#아키텍처--모델-지원-매트릭스">지원 매트릭스</a> &nbsp;·&nbsp;
  <a href="#xceed-생태계-허브-앤-스포크-구조">생태계 구조</a> &nbsp;·&nbsp;
  <a href="#통합-엔진-핵심-기능">핵심 기능</a> &nbsp;·&nbsp;
  <a href="#실측-멀티-아키텍처-벤치마크">벤치마크</a> &nbsp;·&nbsp;
  <a href="#사전-양자화-모델-허브">모델 허브</a> &nbsp;·&nbsp;
  <a href="#문서-안내">문서 안내</a>
</p>

---

**CUDAXceed**는 모든 아키텍처 특화 파생 엔진인 **`*Xceed`**(MoE + Dense 통합)와 **`*Xceed-Dense`**(경량 Dense/VLM 전용)가 분기·빌드되고, 각 세대별 극한 커널 최적화가 다시 합류하는 **공식 업스트림 본체(Canonical Hub)**입니다.

- **단일 표준 바이너리 스위트 (`vx`)**:
  - `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` 하나로 **MoE/하이브리드**(`qwen4exp`, `mistral5`, `gemma4`, `ds41`)를 점검·플래닝·채팅·서빙·벤치마크합니다.
  - **범용 Dense/VLM**(`Muse-Glimmer`, `Gemma 2/3/4 Dense`, `Llama 3/3.3`, `Qwen 2.5/3`, `Phi-3/4`, `EXAONE`, `Mistral`, `Command-R`)도 자동 라우팅합니다.
  - 경량 `*-Dense` 포크 프로필은 모든 MoE 번역 단위를 제외하고 `vx`와 함께 `vxd` / `axd` / `adx` / `bxd` 호환 별칭을 생성합니다.
- **전 모델 상시 실행 2-Tier 보장**:
  - 세대별 최적화 팩(`volta`, `ampere`, `ada`, `blackwell`)이 단일 팻 바이너리에 링크되어 런타임 SM에 따라 자동 디스패치됩니다.
  - 범용 `portable` CUDA 팩으로 미특화 모델도 즉시 실행(`✅ Portable Compat`)되며, 포크 특화 커널 완성 시 업스트림에 합류(`⭐ Native Specialized`)합니다.
- **외부 추론 프레임워크 의존성 제로**:
  - 세대별 Tensor Core PTX/SASS(`HMMA.884`, `m16n8k16`/`m16n8k32` `IMMA`, Ada 풀레이트 `FP8 E4M3/128` QMMA, 5세대 `mxf4nvf4` `NVFP4`)와 3-Tier `VRAM ↔ RAM ↔ NVMe SSD` 오프로딩을 내장했습니다.
  - 무손실 투기적 디코딩(`DFlash`/`DFlash-2`/`DMTP`/`Native MTP`/`DSpark`/`Suffix 2.0`)과 상용 OpenAI / Anthropic / Ollama HTTP 서버를 제공합니다.

> [!NOTE]
> **통합 범위 안내**: 비디오 확산 추론 엔진(**[`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion)**, Wan 2.1/2.2)은 의도적으로 LLM/VLM 통합 코어에서 분리해 독립 저장소로 유지합니다.

---

## 빠른 시작

### 1. 빌드

#### Linux (`x86_64`, CUDA 12.8/12.9 또는 CUDA 13.x, GCC 13+ / Clang 17+)

```bash
# 통합 업스트림 허브 빌드 (설치된 nvcc가 지원하는 모든 아키텍처 팩을 자동 활성화:
# CUDA 12.8/12.9는 Volta sm_70 포함 sm_61..sm_121a, CUDA 13.x는 sm_75..sm_121a 커버)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# 로컬 GPU 전용 고속 개발 빌드
cmake -S . -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_NATIVE_ARCH=ON -DVX_WERROR=ON
cmake --build build-native -j

# 특화 포크 프로필 또는 경량 Dense 전용 프로필 빌드 (vx + vxd/axd/adx/bxd 별칭 생성)
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-dense -j

# GPU 없는 호스트 단위 테스트 빌드 (20/20 CTest)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

#### NVIDIA DGX Spark (`aarch64` / ARM64, GB10 `sm_121a` 128 GB 통합 메모리, CUDA 12.9+)

```bash
cmake -S . -B build-spark -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=blackwellxceed-dense -DVX_CUDA_ARCH=121a-real -DVX_WERROR=ON
cmake --build build-spark -j
```

#### Windows (`x64`, Visual Studio 2022 Build Tools + Ninja + CUDA 12.8/12.9 또는 13.x)

```powershell
# "x64 Native Tools Command Prompt for VS 2022"에서 실행 (nvcc PATH 포함)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DVX_CUDA_ARCH="75-real;86-real;120a-real" -DVX_WERROR=ON
cmake --build build-cuda --parallel 8

# 호스트 단위 테스트 (20/20 CTest)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure
```

#### Docker (Ubuntu 22.04 `glibc <= 2.35` + CUDA 12.9 멀티-아키텍처)

```bash
docker build -t cudaxceed:latest .
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
  cudaxceed:latest serve /models/model.gguf --host 0.0.0.0 --port 8080
```

### 2. 지원 매트릭스·커널·프롬프트 무결성 검증

```bash
# 컴파일된 아키텍처 x 모델 지원 매트릭스 및 로컬 GPU별 독립 루트 확인 (--json - 지원)
./build-cuda/vx arch-matrix --live

# 합성 GPU 커널 자가 검증 (MoE/코어 + 범용 Dense/VLM — 0 failures 필수)
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# 표준 sparkDash / sparkDash-KO 프롬프트 무결성 검증 (72/72 파일)
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```

### 3. 단일 `vx` 명령으로 전 모델 패밀리 다운로드 및 실행

#### A. MoE & 하이브리드 모델 (`Qwen4-35B`, `Qwen3.8-Flash-Next 125.7B`, `Mistral 5 95B`, `Gemma 4 26B-A4B`)

```bash
# GPU VRAM 맞춤 프리셋 조회 및 Qwen4-35B FITQ 4.2bpw + B=16 DFlash2 다운로드
./build-cuda/vx pull --list
./build-cuda/vx pull qwen4-4.2bpw --dir ./models/qwen4-4.2bpw
./build-cuda/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16

# 로컬 GPU 측정 및 VRAM/오프로드 계획·활성 실행 계층 확인
./build-cuda/vx probe
./build-cuda/vx plan \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf --notice

# 터미널 대화형 채팅 (엄격 무손실 그리디)
./build-cuda/vx chat \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI / Anthropic / Ollama HTTP 서버 (자동 PCIe/NVLink TP+EP + 제로카피 DFlash2)
VX_DFLASH2_MODEL=./models/qwen4-dflash2-b16 \
  ./build-cuda/vx serve \
  ./models/qwen4-4.2bpw/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# 순수 프리필 벤치마크 (TTFT 분리, f16 KV)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# 선택: 명시적 커널 opt-in / 비활성화 예시 (HOBBIT 혼합 정밀도, dense2 비활성화)
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

#### B. 범용 Dense & VLM 모델 (`Muse-Glimmer-30B`, `Gemma 4 12B/31B`, `Qwen3-32B`, `Llama-3.3-70B`)

`vx inspect`, `vx plan`, `vx serve`가 Dense `.fitq` 및 `.gguf` 모델을 자동 감지해 내장 `DenseBackend`로 라우팅합니다.

Continuous Batching 벤치마크(`bench-serve`), 양자화(`quantize`), 비전 검증(`vision-check`) 등 Dense 전용 명령은 `vx dense <하위명령>`으로 직접 실행할 수 있습니다.

```bash
# 자동 라우팅 통합 OpenAI 서버 (.fitq, FITQ-128, VTQ 1.0, Blackwell NVFP4, 표준 GGUF 지원)
./build-cuda/vx serve ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf --host 127.0.0.1 --port 8080

# Dense 전용 세부 제어: Continuous Batching, 4-bit FP4-KV, 비전 VLM, 멀티-GPU
./build-cuda/vx dense serve \
  --model ./models/muse_glimmer_fitq/model.fitq \
  --drafter ./models/muse_glimmer_dflash2.gguf \
  --mmproj ./models/muse_vision.gguf --max-slots 16 --paged-kv-tokens 16384 \
  --kv-mode fp4 --no-relax --host 127.0.0.1 --port 8080
```

#### C. `DeepSeek-V4.1-Flash` (`ds41` CED MoE + Engram + DSpark)

```bash
# 무변환 HuggingFace SafeTensors 디렉터리, VTQ GGUF v3, 또는 .vxds 샤드 즉시 로드
./build-cuda/vx inspect /path/to/DeepSeek-V4.1-Flash
./build-cuda/vx serve /path/to/DeepSeek-V4.1-Flash --host 127.0.0.1 --port 8080

# 선택형 분산 보조 워커 노드 (RDMA / TCP)
./build-cuda/vx ds41-aux-worker --bind 0.0.0.0 --port 29410 --gpus 0,1,2
```

```powershell
# Windows PowerShell 서빙 예시
$env:VX_DFLASH2_MODEL = ".\models\qwen4-dflash2-b16"
.\build-cuda\vx.exe serve `
  .\models\qwen4-4.2bpw\VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf `
  --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## 아키텍처 × 모델 지원 매트릭스

로컬 바이너리에 컴파일된 실시간 지원 매트릭스는 **`vx arch-matrix`** (또는 `vx arch-matrix --json -`)로 언제든 확인할 수 있습니다.

| 모델 패밀리 (대표 모델) | Volta (`sm_70`: V100 / Titan V) | Ampere (`sm_80/86`: A100 / CMP 170HX / RTX 30) | Ada (`sm_89`: RTX 4060–4090 / L40S / RTX 6000 Ada) | Blackwell (`sm_100a/120a/121a`: RTX 50 / PRO 6000 / DGX Spark) | Turing · Hopper (`sm_75/90a`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **범용 Dense & VLM**<br>*(Muse-Glimmer-30B, Gemma 2/3/4 12B·31B, Llama 3/3.3 70B, Qwen 2.5/3 32B, Phi-3/4, EXAONE)* | ⭐ **네이티브 특화**<br>`VTQ 1.0` `HMMA.884`, `TP=2`, 50L Vision | ⭐ **네이티브 특화**<br>`FITQ 1.0` & `FITQ-128` `IMMA`, 3-Way 하이브리드, 배치 `DFlash-2` | ⭐ **네이티브 특화**<br>`Ada-Dual-8`: `AdaPair-S8` IMMA + 풀레이트 `FP8 E4M3/128` + 적응형 L2 | ⭐ **네이티브 특화**<br>5세대 `NVFP4` (`mxf4nvf4`), `W4A4`/`MXFP8`, ARM64 UMA | ✅ **포터블 호환**<br>범용 GGUF & 역양자화 TC/SIMT |
| **`qwen4exp` MoE**<br>*(Qwen4-35B-A3B, Qwen3.8-Flash-Next 125.7B)* | ⭐ **네이티브 특화**<br>`VTQ 1.0` `HMMA.884`, 3-Tier, `DFlash2`/`MTP` | ⭐ **네이티브 특화**<br>`FITQ-128` `IMMA`, PCIe/NVLink `TP+EP`, `1×RAM mmap` | ⭐ **네이티브 특화**<br>`Ada-Dual-8`: IMMA `FITQ`/`VTQ` + 적응형 L2 영속성 | ✅ **포터블 호환**<br>🔜 *`BlackwellXceed` `NVFP4` MoE 순차 확대 예정* | ✅ **포터블 호환**<br>범용 TC / `__dp4a` 폴백 |
| **`mistral5` Latent MoE**<br>*(NemoChonk-Nano-95B-A7B-Preview)* | ⭐ **네이티브 특화**<br>`VTQ 1.0` `HMMA.884`, 비대칭 `TP(N)+EP(N+K)` | ⭐ **네이티브 특화**<br>`FITQ 1.0` `128×128 IMMA`, `LL128-F16` 호스트 링 | ⭐ **네이티브 특화**<br>IMMA `FITQ 1.0` + 적응형 L2 영속성 | ✅ **포터블 호환**<br>🔜 *`BlackwellXceed` `NVFP4` 순차 확대 예정* | ✅ **포터블 호환**<br>범용 FP16/역양자화 폴백 |
| **`gemma4` MoE**<br>*(Gemma 4 26B-A4B-it + DFlash B=16)* | ✅ **포터블 호환**<br>🔜 *`VoltaXceed` `VTQ` 순차 확대 예정* | ⭐ **네이티브 특화**<br>`sm_80/86` SWA+Global `K==V` + `DFlash B=16` | ⭐ **네이티브 특화**<br>`sm_89` SWA+Global `K==V` + `DFlash B=16` + 적응형 L2 | ✅ **포터블 호환**<br>🔜 *`BlackwellXceed` `NVFP4` 순차 확대 예정* | ✅ **포터블 호환**<br>범용 FP16/역양자화 폴백 |
| **`ds41` CED MoE + Engram**<br>*(DeepSeek-V4.1-Flash + DSpark)* | ⭐ **네이티브 특화**<br>`HMMA.884` Reg-FP8/MXFP4, Zero-Serial 멀티-GPU | ✅ **포터블 호환**<br>🔜 *`AmpereXceed` `IMMA`/FP4 순차 확대 예정* | ✅ **포터블 호환**<br>범용 CUDA 폴백 | ✅ **포터블 호환**<br>🔜 *`BlackwellXceed` 네이티브 `MXFP4` 순차 확대 예정* | ✅ **포터블 호환**<br>범용 CUDA 폴백 |

- **⭐ 네이티브 특화 (`native_specialized`)**:
  - 세대 전용 Tensor Core PTX/SASS 커널(Volta `HMMA.884`, Ampere `m16n8k16`/`m16n8k32` `IMMA` + `cp.async`, Ada `Ada-Dual-8` `AdaPair-S8` IMMA + 풀레이트 `FP8 E4M3/128` QMMA, Blackwell 5세대 `kind::mxf4nvf4` `NVFP4`).
  - 하드웨어 맞춤 가중치 레이아웃(`VTQ 1.0` / `FITQ 1.0` / `FITQ-128` / `NVFP4`)을 적용한 최고 성능 계층입니다.
- **✅ 포터블 호환 (`portable_compat`)**:
  - 전용 커널 미구현 모델도 `src/arch/portable/` 범용 CUDA 커널·워프 셔플 폴백으로 `vx inspect`/`plan`/`chat`/`serve`/`bench` 전 기능을 즉시 실행합니다.
  - 기동 로그와 `vx plan --notice`에서 현재 활성 실행 계층을 투명하게 표시합니다.

---

## Xceed 생태계: 허브-앤-스포크 구조

모든 특화 파생 엔진은 이 단일 업스트림 소스 트리에서 직교하는 두 CMake 축 — **`CX_ARCH_PACKS`**(하드웨어 아키텍처 팩) × **`CX_MODEL_SCOPE`**(`all` 또는 `dense`) — 으로 정의됩니다.

`-DCX_FORK_PROFILE=<이름>` 플래그 또는 5줄짜리 `fork/profile.cmake`만으로 빌드되며, 파생 저장소의 아키텍처 전용 커널이 `src/arch/<pack>/`로 충돌 없이 업스트림에 머지됩니다.

```mermaid
flowchart TD
  HUB["CUDAXceed — 업스트림 허브\nsm_61..sm_121a · MoE/하이브리드 + Dense/VLM\nvx / vx-serve / vx-prefill / vx-spec / vx-tier"]

  subgraph MOE["MoE + Dense 통합 포크 프로필 (CX_MODEL_SCOPE=all)"]
    VX["VoltaXceed\nsm_70 · VTQ 1.0 · HMMA.884"]
    AX["AmpereXceed\nsm_80/86 · FITQ · IMMA"]
    ADX_M["AdaXceed 프로필\nsm_89 · Ada-Dual-8 (IMMA+FP8)"]
    BX["BlackwellXceed 프로필\nsm_100a/120a/121a · NVFP4"]
  end

  subgraph DENSE["경량 Dense/VLM 전용 포크 프로필 (CX_MODEL_SCOPE=dense)"]
    VXD["VoltaXceed-Dense (vx + vxd)\nsm_70 · VTQ 1.0 · 50L VLM"]
    AXD["AmpereXceed-Dense (vx + axd)\nsm_80/86 · FITQ 1.0 · 3-Way 하이브리드"]
    ADXD["AdaXceed-Dense (vx + adx)\nsm_89 · Ada-Dual-8 · 적응형 L2"]
    BXD["BlackwellXceed-Dense (vx + bxd)\nsm_120a/121a · NVFP4 · DGX Spark"]
  end

  subgraph TOOLS["동반 양자화·튜닝 툴체인"]
    T1["VTQ · fitq-Volta · fitq-engram-assembler · volta-doctor"]
  end

  HUB --> VX & AX & ADX_M & BX
  HUB --> VXD & AXD & ADXD & BXD
  VX -. "특화 커널 업스트림 합류" .-> HUB
  AX -. "특화 커널 업스트림 합류" .-> HUB
  ADX_M -. "특화 커널 업스트림 합류" .-> HUB
  BX -. "특화 커널 업스트림 합류" .-> HUB
  VXD & AXD & ADXD & BXD -. "src/dense/ 동기화" .-> HUB
  T1 --- HUB
```

### 생태계 공개 저장소 및 내장 포크 프로필

| 프로젝트 / 포크 프로필 | 공개 저장소 | 대상 GPU 아키텍처 | `CX_ARCH_PACKS` | `CX_MODEL_SCOPE` | 생성 바이너리 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CUDAXceed** *(기본 허브)* | [`wjsghk7664/CUDAXceed`](https://github.com/wjsghk7664/CUDAXceed) | `nvcc` 지원 전 SM (`sm_61..sm_121a`) | `all` *(자동 필터)* | `all` *(MoE + Dense)* | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **`voltaxceed`** | [`wjsghk7664/VoltaXceed`](https://github.com/wjsghk7664/VoltaXceed) | Volta `sm_70` *(V100 / Titan V, CUDA 12.8–12.9)* | `volta;portable` | `all` | `vx` *(+ 스위트)* |
| **`amperexceed`** | [`wjsghk7664/AmpereXceed`](https://github.com/wjsghk7664/AmpereXceed) | Ampere `sm_80;sm_86` *(A100 / CMP 170HX / RTX 30)* | `ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`adaxceed`** | 내장 프로필 (`-DCX_FORK_PROFILE=adaxceed`) | Ada `sm_89` *(RTX 4060–4090 / L40S / RTX 6000 Ada)* | `ada;ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`blackwellxceed`** | 내장 프로필 (`-DCX_FORK_PROFILE=blackwellxceed`) | Blackwell `sm_100a;sm_120a;sm_121a` *(B200 / RTX 50 / Spark)* | `blackwell;ampere;portable` | `all` | `vx` *(+ 스위트)* |
| **`voltaxceed-dense`** | [`wjsghk7664/VoltaXceed-Dense`](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta `sm_70` *(Dense/VLM 전용)* | `volta;portable` | `dense` *(MoE 제외)* | `vx` + `vxd` 별칭 |
| **`amperexceed-dense`** | [`wjsghk7664/AmpereXceed-Dense`](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere `sm_80;sm_86` *(Dense/VLM 전용)* | `ampere;portable` | `dense` *(MoE 제외)* | `vx` + `axd` 별칭 |
| **`adaxceed-dense`** | 내장 프로필 (`-DCX_FORK_PROFILE=adaxceed-dense`) | Ada `sm_89` *(Dense/VLM 전용)* | `ada;ampere;portable` | `dense` *(MoE 제외)* | `vx` + `adx` 별칭 |
| **`blackwellxceed-dense`** | [`wjsghk7664/BlackwellXceed-Dense`](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell `sm_120a;sm_121a` *(Dense/VLM 전용)* | `blackwell;ampere;portable` | `dense` *(MoE 제외)* | `vx` + `bxd` 별칭 |

**동반 생태계 도구**:

- [`VTQ`](https://github.com/wjsghk7664/VTQ) (Volta Quadpair 코덱·인코더) · [`fitq-Volta`](https://github.com/wjsghk7664/fitq-Volta) (`FITQ 1.0` `.fitq` 양자화기)
- [`fitq-engram-assembler`](https://github.com/wjsghk7664/fitq-engram-assembler) (Engram 테이블 어셈블러) · [`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) (V100 클럭/TDP 유틸리티)
- [`VoltaXceed-Diffusion`](https://github.com/wjsghk7664/VoltaXceed-Diffusion) *(독립 비디오 확산 엔진)*

---

## 통합 엔진 핵심 기능

| 영역 | `CUDAXceed` 내장 기능 요약 |
| :--- | :--- |
| **44종 이상 양자화 포맷 & 네이티브 코덱** | Volta `VTQ 1.0`, 공식 `FITQ 1.0`, `FITQ-128`, Blackwell `NVFP4`/`MXFP4`/`MXFP8`, `NL3`/`NL4`, 표준 GGUF 30종+, SafeTensors |
| **무손실 투기적 디코딩 & 품질 제어** | 무손실 기본(`--mode default`), `DFlash`/`DFlash-2`/`DMTP`/`MTP`/`DSpark`/`Suffix 2.0`, Grammar Jump-Forward, `--lang-guard` |
| **3-Tier 메모리, KV 캐시 & 멀티-GPU** | `VRAM ↔ RAM ↔ NVMe`, 3-Way 하이브리드, 1× `mmap`, PCIe/NVLink `TP+EP`/`PP`/`Hybrid`, 7모드 KV, Paged FP4 KV, `HiCache` |
| **상용 서빙 & 멀티모달 VLM** | OpenAI / Anthropic / Ollama / Prometheus API, 32-슬롯 Continuous Batching, 27L/50L 비전, LoRA 핫로드, 모델 핫스왑 |

- **44종 이상 양자화 포맷 & 네이티브 코덱**:
  - **Volta `VTQ 1.0`** (`VTQ_T2..T5`, GGML `64..69`), **공식 `FITQ 1.0`** (`.fitq` 무재배치), **`FITQ-128`** (`58..63`), **`NL3`/`NL4`**.
  - **Blackwell 5세대 `NVFP4` (`mxf4nvf4`) / `MXFP4` / `MXFP8`**, **표준 GGUF 30종 이상** (`Q2_K`..`Q8_0`, `IQ1_S`..`IQ4_XS`, `F16`, `BF16`, `F32`).
  - `ds41`용 **무변환 HuggingFace SafeTensors** 및 `.vxds` 지원.
- **무손실 투기적 디코딩 & 품질 제어**:
  - **기본값 100% 무손실** (`--mode default`, `relax=0.0`) 기반 **`DFlash` / `DFlash-2` (`B=16`)**, **`DMTP` (`B=16`)**, **네이티브 `MTP`**, **`DSpark` (`ds41`)**.
  - **Suffix Decoding 2.0** (드래프터 VRAM `0 MB`) 및 **무손실 Grammar Jump-Forward** (Guided JSON `+22–24%`).
  - 선택형 5-도메인 적응형 릴랙스(`--mode fast`), 프롬프트 인식 **`--lang-guard`**(`auto`/`auto-en`/`auto-ko-only`), **`--ko-en-penalty`**, `Top-N-Sigma`, `XTC`, `DRY`.
- **3-Tier 메모리, KV 캐시 & 멀티-GPU**:
  - **3-Tier Moving Market** (`VRAM ↔ Pinned/mmap RAM ↔ NVMe SSD`) 및 **3-Way Dense 하이브리드** (`Static VRAM || Async PCIe DMA || Multi-NUMA AVX2`).
  - **1× RAM 제로카피 `mmap` 오프로드 (`VX_MMAP_OFFLOAD=auto`)** 및 영구 재양자화 캐시 (**`VX_RQ_CACHE=1`**).
  - 멀티-GPU: **순수 PCIe & NVLink `TP+EP`**, **비대칭 `TP(N)+EP(N+K)`**, **`PP`**, **`Hybrid`**.
  - KV 캐시: **7모드 KV**(`f32`/`f16`/`k32`/`k16v8`/`i8`/`k8v4`/`q4+1-bit QJL`), **동적 Paged Radix KV + 4-bit `NVFP4+FWHT-32` KV**, **`HiCache` L2 RAM / L3 NVMe**.
- **상용 서빙 & 멀티모달 VLM**:
  - **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/v1/lora`, `/v1/models/swap`), **Anthropic** (`/v1/messages`, `/count_tokens`).
  - **Ollama** (`/api/chat`, `/api/generate`, `/api/tags`) 및 **Prometheus** (`/metrics`).
  - **32-슬롯 Continuous Batching**, **멀티모달 비전**(`27L` Gemma 4 SigLIP, `50L` Muse Vision, `mmproj`), **런타임 LoRA 핫로드**, **무중단 모델 핫스왑**.
  - Qwen · Mistral Tekken v15 · Gemma 4 · DeepSeek 추론 및 툴콜링 완벽 대응.

---

## 이종 멀티-GPU (Heterogeneous Multi-GPU) 실행

CUDAXceed는 **상위/최신 GPU를 하위 공통 분모로 하향 평준화하지 않고 각 GPU가 자신의 최적 커널 경로로 독립 실행**하는 이종 멀티-GPU 구성을 지원합니다:

- **지원 이종 GPU 조합**:
  - **동일 세대 이종 조합**: `RTX 3090 + RTX 3060`, `A100 + RTX 3090`, `V100 32 GB + 16 GB`.
  - **교차 아키텍처 조합**: `RTX 5090 sm_120a + RTX 3090 sm_86`, `A100 sm_80 + V100 sm_70`, `RTX 4090 + RTX 3060`.
- **GPU별 독립 최적 라우팅 (`RankRoute` + `PerDeviceOnce`)**:
  - 각 GPU가 자신의 아키텍처 팩(`blackwell` / `ada` / `ampere` / `volta` / `portable`), Tensor Core MMA 경로, `cp.async` 스테이지 깊이를 독립 선택합니다.
  - SM별 공유 메모리 한계(`sm_80` 164 KB, `sm_86` 100 KB, `sm_120a` 99 KB, `sm_70` 96 KB)를 독립 구성하며 단일 GPU 전역 정적 캐시를 제거했습니다(CI 린트 `vx-no-global-cuda-static`).
- **4가지 이종 실행 토폴로지 (`--gpu-mode` / `--parallel` + `--gpu-share`)**:
  - **`peer` (Primary + Peer Expert Tier)**: Dense 레이어·KV 캐시·LM Head·`DFlash2` 드래프터·핫(Hot) 전문가를 최상위 Primary GPU에 고정합니다.
    - 보조 GPU VRAM은 100% 웜(Warm) 전문가 전용 티어(0-히트 시 커널 스킵)로 활용합니다(`RTX 5090 + RTX 3060`, `A100 + T4` 자동 선택).
  - **`tp_ep` (비대칭 EP + TP)**: 각 GPU의 Dense 차감 후 가용 VRAM과 연산 속도(또는 `--gpu-share 70:30` / `VX_GPU_SHARE`)에 비례해 전문가를 워터필 배분합니다.
    - 균등 `50/50` 분할로는 작은 카드가 OOM 나는 `24 GB + 12 GB` 조합에서도 100% VRAM 상주를 달성합니다.
  - **`pp` / `split` (이종 파이프라인 병렬)**: GPU별 독립 VRAM 예산과 2-Pass `VRAM × BW` DP로 레이어 지연 시간을 균형 분할하고 포터블 Pinned 비동기 바운스 버퍼로 연결합니다.
    - 예시(`Llama-3.3-70B`): `RTX 5090` 55L `12.2 ms` + `RTX 3090` 25L `12.3 ms`.
  - **`hybrid`**: PCIe 접두사 스테이지와 NVLink `TP+EP` 아일랜드를 결합합니다(`RTX 3090 PCIe + 2× V100 NVLink`).
- **교차 아키텍처·IOMMU 안전 인터커넥트 (`PeerLinkPolicy`)**:
  - 직접 BAR1 P2P는 검증된 동일 아키텍처 네이티브 원자적 NVLink 클리크에서만 허용합니다.
  - 교차 아키텍처 및 PCIe IOMMU 쌍은 무동기화 매핑 호스트 링과 안전한 IEEE `FP16`/`FP32` 와이어로 자동 격리합니다.

```bash
# 로컬 GPU별 독립 아키텍처 팩 루트 및 페어 링크 정책 실시간 확인
./build-cuda/vx arch-matrix --live

# 프리셋 이종 카드 조합으로 Dense 분할 계획 드라이런 (GPU 없는 호스트에서도 실행 가능)
./build-cuda/vx dense plan --preset llama3-70b --card rtx5090-32g,rtx3090-24g --ctx 8192 --drafter-mib 0

# 이종 멀티-GPU MoE 서빙 (자동 최적 모드 선택 또는 peer/tp_ep/split + --gpu-share 강제)
./build-cuda/vx serve /path/to/model.gguf --stages 0,1 --gpu-mode peer --gpu-share 75:25 --port 8080

# 이종 멀티-GPU 범용 Dense 서빙
./build-cuda/vx dense serve --model /path/to/model.fitq --devices 0,1 --gpu-share 70:30 --port 8080
```

---

## 실측 멀티-아키텍처 벤치마크

아래 모든 디코드 수치는 정격 TDP 실물 하드웨어에서 표준 **`sparkDash` (영문) + `sparkDash-KO` (한국어)** 프롬프트 세트([`benchmarks/prompts/`](benchmarks/prompts/README.md))로 측정했습니다.

- **디코드**: 별도 표기가 없는 한 워밍업 제외 **Best-of-3** 및 **100% 무손실 검증**(`--no-relax`, `invariance_mismatches = 0`) 기준입니다.
- **순수 프리필**: `vx-prefill`로 TTFT와 분리해 측정했습니다.

### 아키텍처별 대표 실측 하이라이트

| 아키텍처 & 하드웨어 | 모델 & 코덱 | 무손실 디코드 (`T=0.0`) | `T=0.7` / 다중 사용자 하이라이트 | 순수 프리필 (`4K / 16K / 32K`) |
| :--- | :--- | ---: | :--- | ---: |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Muse-Glimmer-1.5-30B`<br>*Pure `NVFP4` (`14.61 GiB`)* | **`1,034.5 tok/s`**<br>*(`DFlash-2` 무손실)* | `DGX Spark GB10` (`sm_121a`): **`172.6 tok/s`** | Full-VRAM 5세대 `NVFP4` |
| **Blackwell `sm_120a`**<br>`1× RTX 5090 32GB` | `Gemma 4 31B Dense`<br>*Pure `NVFP4` (`16.10 GiB`)* | **`776.3 tok/s`**<br>*(`DFlash` 무손실, `256K`)* | `16GB` `Win16G`: **`261.0`** · `12GB` `Win12G`: **`228.4 tok/s`** | Full-VRAM 5세대 `NVFP4` |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB` | `Muse-Glimmer-1.5-30B`<br>*`Win16G` `NVFP4+VTQ` (`Ada-Dual-8`)* | **`744.7 tok/s`**<br>*(EN/KO `744.2`, AR **`61.9`**)* | `C=16` 순수 디코드 **`1,463.9 tok/s`** *(R3 `1,467.4`, `16/16` 일치)* · `T=0.7` **`737.5`** | **`3,723 / 3,957 / 3,835`** |
| **Ada `sm_89`**<br>`1× RTX 4090 24GB` | `Gemma-4-12B-it`<br>*Pure `NVFP4` (`6.24 GiB`, `D=512` TC)* | **`676.3 tok/s`** *(코드)*<br>*(Guided JSON **`535.2`**, AR **`101.6`**)* | `T=0.7` GPU SpecInfer: 코드 **`656.1`** (`4.11×`) · 자유 JSON **`509.2`** (`4.59×`) | **`6,519 / 6,374 / 5,566`** |
| **Ada `sm_89`**<br>`1× RTX 4060 Ti 16GB` | `Muse-30B-Win16G` &<br>`Gemma-4-12B NVFP4` *(가성비 Ada)* | **`227.3 tok/s`** *(Muse KO, AR `19.7`)*<br>**`230.2 tok/s`** *(Gemma, AR `33.8`)* | `C=16` 순수 디코드 **`521.9 tok/s`** (`16/16` 일치) · `T=0.7` Muse KO **`225.6`** | **`963 / 941 / 906`** *(30B)*<br>**`1,512 / 800 / 479`** *(12B)* |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw` (`DFlash2`/`DMTP`)* | **`799.8 tok/s`**<br>*(`E[τ]=9.85`, 1× `697.1`)* | `C=8` **`1,314 tok/s`** · `T=0.7` 코드 **`698.3 tok/s`** | **`18,237 / 18,952 / 18,809`** |
| **Ampere `sm_80`**<br>`2× A100-SXM4-80GB NVLink` | `Qwen3.8-Flash-Next 125.7B`<br>*`FITQ-4.2bpw` (`DFlash2`)* | **`552.5 tok/s`**<br>*(`E[τ]=13.5`, 1× `453.7`)* | `C=8` **`819.6 tok/s`** · `T=0.7` 코드 **`475.6 tok/s`** | **`10,421 / 11,888 / 11,811`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Qwen4-35B-A3B`<br>*`FITQ-4.2bpw` (`100%` VRAM)* | **`639.3 tok/s`**<br>*(KO Struct, EN `636.6`)* | `C=8` **`905.6`** *(ov `1,074.8`)* · `T=0.7` **`526.3 tok/s`** | **`8,947 / 7,957 / 7,674`** |
| **Ampere `sm_86`**<br>`1× RTX 3090 24GB` | `Muse-Glimmer-1.5-30B`<br>*공식 `FITQ 1.0` (`4.5bpw`)* | **`527.6 tok/s`**<br>*(EN, KO `525.4`, AR `45.6`)* | **`C=16` `1,305.3` E2E / `1,929.7` 순수 디코드** (`16/16` 일치) | **`2,527 / 2,376 / 2,223`** |
| **Ampere `sm_86`**<br>`2× RTX 3090 24GB` *(PCIe)* | `Mistral 5 95B`<br>*공식 `FITQ 1.0` (`4.0bpw`)* | **`222.8 tok/s`**<br>*(10프롬프트 평균 `162.5`)* | `T=0.7` 10프롬프트 평균 **`140.7 tok/s`** *(NVLink 없음)* | **`4,248 / 4,112 / 3,649`** |
| **Ampere `sm_86`**<br>`1× RTX 3060 12GB` *(Win)* | `Qwen4-35B` (`4.2bpw`) &<br>`Muse-30B` (`4.5bpw` 하이브리드) | **`256.3 tok/s`** *(MoE)*<br>**`80.7 tok/s`** *(30B Dense)* | `C=8` (`2.2bpw` MoE): 단일 12 GB에서 **`1,032.3 tok/s`** | **`2,843 / 2,658`** *(MoE)*<br>**`535–599`** *(30B Dense)* |
| **Volta `sm_70`**<br>`4× V100-16GB NVL2` *(순정)* | `Qwen4-35B-A3B`<br>*`VTQ 1.0` (`5.1bpw`)* | **`742.0 tok/s`**<br>*(`E[τ]=9.33`, 1× `391.6`)* | `6× V100` `4+2` (300W TDP 튜닝): **`886.3`** 무손실 / **`1,002.3`** 릴랙스 | **`14,531 / 13,756 / 13,525`** |
| **Volta `sm_70`**<br>`4× / 6× V100-16GB` *(순정)* | `Flash-Next 120B` (`3.4bpw`) &<br>`Mistral 5 95B` (`5.1bpw`) | **`405.1 tok/s`** *(120B)*<br>**`267.8 tok/s`** *(95B 6×)* | `T=0.7` **`382.6`** *(120B)* · **`223.0`** *(95B 5× 비대칭)* | **`6,702 / 6,534 / 6,178`**<br>**`5,242 / 4,827 / 4,603`** |
| **Volta `sm_70`**<br>`1× / 2× V100-16GB` *(순정)* | `Muse-30B` (`4.1bpw`) · `Gemma 4`<br>`12B`/`31B` · `Llama-3.3-70B` | **`362.9`** *(1× Muse)*<br>**`482`** *(2× NVL TP=2)* | `2×` 배치 **`962`** · `Gemma 12B` **`490.6`** · `31B` **`247.7`** · `70B` **`63.4`** | 네이티브 `VTQ` `HMMA.884` |

<details>
<summary><b>상세 벤치마크 1 — Ampere (<code>sm_80</code> A100 · <code>sm_86</code> RTX 3090 &amp; RTX 3060)</b></summary>

#### A. NVIDIA A100-SXM4-80GB (`1×` & `2× NVLink 3.0`, All-HBM)

| 모델 & 코덱 | 워크로드 (`sparkDash EN / KO`) | `2× NVLink` (`4.2` / `5.1bpw`) | `1× A100 80GB` (`4.2` / `5.1bpw`) |
| :--- | :--- | ---: | ---: |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | EN / KO Struct (`T=0.0`, 무손실) | **799.8** / **796.0 tok/s** | **697.1** / 667.1 tok/s |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | EN / KO Code (`T=0.0`, 무손실) | **788.2** / **764.9 tok/s** | **710.2** / 641.1 tok/s |
| **`Qwen4-35B-A3B`** (`DMTP B=16`) | EN Code / EN Prose (`T=0.7`, 무손실) | **698.3** / **370.8 tok/s** | **590.9** / **305.6 tok/s** |
| **`Qwen4-35B-A3B`** (`FITQ-128`) | 다중 사용자 `C8` Struct (8명 동시) | **1,314 / 1,275 tok/s** | **946.9 / 913.2 tok/s** |
| **`Qwen4-35B-A3B`** (`vx-prefill`) | 순수 프리필 `4K / 16K / 32K` (`pf_hi,pf_far`) | **18,237 / 18,952 / 18,809** | **13,247 / 14,028 / 14,176** |
| **`Flash-Next 125.7B`** (`FITQ-128`) | EN / KO Struct (`T=0.0`, 무손실) | 530.1 / **552.5 tok/s** | 429.1 / **453.7 tok/s** |
| **`Flash-Next 125.7B`** (`FITQ-128`) | 다중 사용자 `C8` Struct (8명 동시) | **819.6 / 782.8 tok/s** | **531.0 tok/s** *(4.2bpw)* |
| **`Flash-Next 125.7B`** (`vx-prefill`) | 순수 프리필 `4K / 16K / 32K` (`4.2bpw`) | **10,421 / 11,888 / 11,811** | **7,106 / 8,261 / 8,361** |

#### B. 컨슈머·워크스테이션 Ampere (`1× / 2× RTX 3090 24GB` & `1× RTX 3060 12GB` Windows WDDM)

- **`1× RTX 3090 24GB` — `Qwen4-35B-A3B FITQ-4.2bpw` (`100%` VRAM, 엄격 무손실)**:
  - `T=0.0` 디코드: EN/KO Struct **`636.6 / 639.3`**, EN/KO Code **`493.6 / 605.0`**, EN/KO Prose **`222.9 / 230.8`**, 자유/가이드 JSON **`393.2 / 370.2 tok/s`**.
  - `T=0.7` & 배치: DMTP EN/KO Code **`462.3 / 526.3 tok/s`** · `C=8` 다중 사용자 **`905.55 tok/s`** *(overlap `1,074.83`)*.
  - `v0.5.1` IMMA 순수 프리필 (`F16 KV`): `4K/16K/32K` **`8,947.0 / 7,957.1 / 7,674.1 tok/s`**.
- **`1× RTX 3090 24GB` — `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw` (`15.70 GiB` Full-VRAM, 범용 Dense)**:
  - `C=1` 무손실 `DFlash-2`: **`527.56` EN / `525.42` KO tok/s** · 순수 AR **`45.62 tok/s`** (DRAM 루프라인 `85.9%`).
  - Continuous Batching `C=16`: **`1,305.26 tok/s` E2E / `1,929.65 tok/s` 순수 디코드** (`parity=16/16`).
  - 4-bit `NVFP4+FWHT-32` Paged Radix KV (`16K` 기준 `243.1 MiB`): `C=8` **`716.98 tok/s`** · 순수 프리필 `4K/16K/32K` **`2,527.2 / 2,375.8 / 2,223.2 tok/s`**.
- **`2×` / `1× RTX 3090` — `Mistral 5 95B FITQ 1.0 4.0bpw` (순수 PCIe `TP+EP`, NVLink 없음)**:
  - `2×` 순수 프리필 `4K/16K/32K`: **`4,247.5 / 4,111.9 / 3,649.3 tok/s`**.
  - `2×` 무손실 MTP: `T=0.0` 10프롬프트 평균 **`162.5 tok/s`** (최고 **`222.8`** EN / **`211.0`** KO Struct, `E[τ]=5.08`); `T=0.7` 평균 **`140.7 tok/s`**.
  - `1×` (VRAM 40% + AVX2): `4K/16K/32K` **`3,143.0 / 3,092.9 / 2,979.7 tok/s`** · MTP `T=0.0` 최고 **`176.4 tok/s`**.
- **`1× RTX 3060 12GB` (Windows WDDM 오프로드, 엄격 무손실)**:
  - `Qwen4-35B FITQ-4.2bpw` (`T=0.0`): EN/KO Struct **`255.0 / 256.3`**, Code **`157.8 / 218.7`**, Prose **`99.8 / 83.5`**, 가이드 JSON **`151.6 / 167.0 tok/s`**.
  - `Qwen4-35B` (`T=0.7` / 프리필 / 배치): 단일 사용자 자유 한국어 산문(`T=0.7`) **`70–84 tok/s`** · `4K/16K` **`2,843.1 / 2,658.4`** · `C=8` (`FITQ-2.2bpw`) **`1,032.3 tok/s`**.
  - `Muse-Glimmer-1.5-30B FITQ 1.0 4.5bpw` (27.85B Dense 3-Way 하이브리드): 무손실 `DFlash-2` **`80.68` EN / `78.76` KO tok/s**.
    - 순수 AR **`11.39–12.72 tok/s`** · `4K–32K` 프리필 **`534.6–598.8 tok/s`**.

</details>

<details>
<summary><b>상세 벤치마크 2 — Volta (<code>sm_70</code> Tesla V100-SXM2 / PCIe 16–32GB)</b></summary>

#### A. 6종 표준 순정 클럭 `qwen4exp` 토폴로지 (`300 W` / `250 W` 공장 순정, `ECC DBE = 0`)

| 모델 (`VTQ 1.0`) | V100 토폴로지 (순정) | 병렬화 & 드래프터 | 무손실 `T=0.0` (`최고` · `코드` · `E[τ]`) | 무손실 `T=0.7` (`최고` · `코드`) | 순수 프리필 `4K / 16K / 32K` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | `1× V100-16GB` *(PCIe+RAM)* | 단일 `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`4,246.9 / 4,720.6 / 4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | `2× V100-16GB` *(순수 PCIe)* | `TP-EP-2` (`0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`5,622.7 / 5,574.7 / 5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | `4× V100-16GB` *(NVLink 2.0)* | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`14,530.9 / 13,755.8 / 13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `1× V100-16GB` *(PCIe+RAM)* | 단일 `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`1,147.9 / 1,914.8 / 1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `2× V100-16GB` *(순수 PCIe)* | `PP-2` + AVX2 `i8`, `mtp.vxd` | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`1,503.0 / 2,541.3 / 2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | `4× V100-16GB` *(NVLink 2.0)* | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`6,702.4 / 6,533.6 / 6,178.0`** |

- **`6× V100-SXM2-16GB` (`4+2` 듀얼 드래프터 쇼케이스, `Qwen4-35B VTQ-5.1bpw`)**:
  - 공장 순정 상태에서 엄격 무손실 **`748.34 tok/s`** (`797.67` 릴랙스) 달성.
  - `volta-doctor` 정격 `300 W` TDP 내 클럭 튜닝 시 엄격 무손실 **`886.28 tok/s`** (`T=0.7` `804.50`), 릴랙스 **`1,002.26 tok/s`** (`E[τ]=11.59`, `4K` 프리필 **`10,148.6 tok/s`**).
- **`Mistral 5 95B` (`VTQ 1.0`, 순정 V100)**:
  - 무손실 MTP: `1×` **`101.85`** · `2× PCIe` **`163.86`** · `4× NVL2` **`263.95`** · `6× 비대칭 하이브리드 TP4-NVL+EP6` (`5.1bpw`) **`267.79 tok/s`**.
  - 순수 프리필 (`4.2bpw`): `4K/16K/32K` **`5,242.3 / 4,827.3 / 4,602.9 tok/s`**.
- **V100 범용 Dense `VTQ 1.0` (무손실 `T=0.0`)**:
  - `Muse-Glimmer-30B 4.1bpw`: **`362.9 tok/s`** (`1× 16GB`, `0%` 오프로드) · **`482` 단독 / `962` 배치 tok/s** (`2× NVL TP=2`).
  - `Gemma 4 12B` **`434.1–490.6 tok/s`** · `Gemma 4 31B` **`236.1–247.7 tok/s`** (`1× 16GB`) · `Qwen3-32B` **`184.4–221.8 tok/s`**.
  - `Llama-3.3-70B VTQ_T3` (`1× V100 32GB`, `0%` 스필): **`63.36 tok/s`** (`T=0.7` EN Code **`48.50 tok/s`**).

</details>

<details>
<summary><b>상세 벤치마크 3 — Ada Lovelace (<code>sm_89</code> RTX 4090 24GB &amp; RTX 4060 Ti 16GB, <code>Ada-Dual-8</code>) 순수 디코드 &amp; 프리필</b></summary>

전체 실측표 및 적응형 텔레메트리 상세: **[`profiles/ada/README.md`](profiles/ada/README.md)**.

- **`1× RTX 4090 24GB` (`sm_89`, `72 MB` L2, `128` SMs, 실측 `f32/f16 = 1.71×` → 자동 `F16Block128` `660 TFLOPS`)**:
  - **`Gemma-4-12B-it NVFP4`**: 순수 프리필 `4K/16K/32K` **`6,518.6 / 6,374.0 / 5,566.1 tok/s`** (v1 Legacy 대비 `1.77× / 2.79× / 3.80×`); 순수 AR **`101.63 tok/s`**; `DFlash T=0.0` 코드 **`676.3`**, Struct **`668.4`**, 산문 **`259.0`**, 자유 JSON **`389.2`**, Grammar-Guided JSON **`535.2 tok/s`** (`+33.6%`); `T=0.7` GPU SpecInfer 코드 **`656.1`** (`4.11×`), Struct **`645.7`** (R2 `721.8`, `4.19×`), 산문 **`240.5`** (`3.62×`), 자유 JSON **`509.2`** (`4.59×`), Grammar-Guided **`488.8 tok/s`** (`2.82×`).
  - **`Muse-30B-Win16G` (`NVFP4+VTQ_T3P5`, `12.48 GiB`)**: 순수 프리필 `4K/16K/32K` **`3,722.5 / 3,957.2 / 3,834.7 tok/s`** (OFF 대비 `+35.8%..+39.4%`); 순수 AR **`61.91 tok/s`** (v1 OFF 대비 `+23.4%`, GDDR6X 루프라인 `88.1%`); `DFlash-2` EN/KO `T=0.0` Struct **`744.7 / 744.2`**, 코드 **`671.8 / 576.1`**, 자유 JSON **`355.1 / 392.7`**, Grammar JSON **`356.5 / 365.6`**; `T=0.7` EN/KO Struct **`737.5 / 735.4`**, 코드 **`664.6 / 662.5`**, 자유 JSON **`461.6 / 475.6`**, Grammar JSON **`388.2 / 483.2 tok/s`**.
  - **다중 요청 순수 디코드 (`C=1..16`, `Muse-30B-Win16G` `T=0.0`)**: `structured_c16` **`710.5 / 969.4 / 1,150.7 / 1,463.9 tok/s`** (`parity=16/16`); `code_c16` **`626.9 / 595.2 / 766.6 / 784.3 tok/s`** (`parity=14/16`).
- **`1× RTX 4060 Ti 16GB` (`sm_89`, `32 MB` L2, `34` SMs — 가성비 하위 컨슈머 Ada)**:
  - **`Gemma-4-12B-it NVFP4`**: 순수 프리필 `4K/16K/32K` **`1,512.0 / 799.6 / 478.5 tok/s`** (4K Legacy 대비 `+36.6%`); 순수 AR **`33.77 tok/s`**; `DFlash T=0.0` 코드 **`230.2`**, Struct **`224.2`**, Grammar JSON **`172.1 tok/s`**.
  - **`Muse-30B-Win16G`**: 순수 프리필 `4K/16K/32K` **`962.9 / 941.2 / 905.9 tok/s`** (OFF 대비 `+14.8%`); 순수 AR **`19.74 tok/s`** (GDDR6 루프라인 `99%`); `DFlash-2` EN/KO `T=0.0` Struct **`226.7 / 227.3`**, `T=0.7` **`225.0 / 225.6 tok/s`**; `C=1..16` 순수 디코드 `structured_c16` **`224.6 / 349.3 / 408.6 / 521.9 tok/s`** (`parity=16/16`).

</details>

<details>
<summary><b>상세 벤치마크 4 — Blackwell (<code>sm_120a</code> RTX 50 시리즈 &amp; <code>sm_121a</code> DGX Spark ARM64)</b></summary>

| 모델 & Blackwell 레시피 | 모델 크기 | 대상 하드웨어 | 무손실 `DFlash` / `DFlash-2` 실측 결과 |
| :--- | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** — Pure `NVFP4` (`4.50 bpw`) | `14.61 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`1,034.5 tok/s`** *(RTX 5090)* · **`172.6 tok/s`** *(DGX Spark `sm_121a`)* |
| **`Gemma 4 31B Dense`** — Pure `NVFP4` (`4.50 bpw`) | `16.10 GiB` | `1× RTX 5090 32GB` / `DGX Spark GB10` | **`776.3 tok/s`** 무손실 (`256K` 컨텍스트 Full-VRAM) |
| **`Gemma 4 31B Dense`** — `Win16G-DFlash` (`NVFP4+VTQ`) | `11.95 GiB` | `16 GB` 컨슈머 (`RTX 5060 Ti / 5080`) | **`261.0 tok/s`** (`0%` 오프로드 + DFlash + 27L 비전 `F16`) |
| **`Gemma 4 31B Dense`** — `Win12G-DFlash` (`NVFP4+VTQ`) | `10.24 GiB` | `12 GB` 컨슈머 (`RTX 5070`) | **`228.4 tok/s`** (+ DFlash `VTQ_T3` + 27L 비전 `F16`) |
| **`Llama-3.3-70B`** — `Win32G-NVFP4-VTQ` (`Constant-RMS`) | `27.95 GiB` | `1× RTX 5090 32GB` | 단일 32 GB GPU **100% Full-VRAM** (`+ Llama-3.2-1B NVFP4`) |

</details>

<details>
<summary><b>상세 가이드 5 — 하드웨어별 최적 토폴로지 · 드래프터 · 품질 튜닝 치트시트</b></summary>

| 하드웨어 구성 | 추천 MoE 구성 | 추천 범용 Dense 구성 | 핵심 팁 |
| :--- | :--- | :--- | :--- |
| **`1× 8 GB`** (`RTX 3070`) | `qwen4-2.2bpw` / `Gemma 4 26B Q4_K_M` | `Gemma 4 12B FITQ_T4` (`5.73 GiB`) | OOB `1×8192` + `KvTier::Ram` 구제; `VX_MMAP_OFFLOAD=1`로 호스트 RAM `1×` 유지 |
| **`1× 12 GB`** (`RTX 3060 / 5070`) | `qwen4-4.2bpw` + `DFlash2` (`VX_RQ_CACHE=1`) | `Gemma 4 12B` (`NVFP4`/`FITQ`) · `Win12G` 31B (`5070`) | OOB `1×16384`; 채팅 UI에서 `--lang-guard auto` 권장 |
| **`1× 16 GB`** (`V100-16G / 5060 Ti / 5080`) | `V100`: `qwen4-vtq-5.1bpw` (`VR`) | `V100`: `Muse-30B VTQ 4.1bpw` · `50xx`: `Win16G` | 가능한 한 `0`-miss Full-VRAM 구간 유지 |
| **`1× 24–32 GB`** (`3090 / V100-32G / 5090`) | `3090`: `qwen4-4.2bpw` · `V100-32G`: `vtq-5.1bpw` | `3090`: `Muse FITQ 4.5bpw` · `5090`: `Pure NVFP4` / `Llama 70B Win32G` | 동일 GPU 제로카피 `DFlash2` / `DMTP` co-location |
| **`2× 12–24 GB PCIe`** (`2× 3060 / 3090 / V100`) | **순수 PCIe `TP+EP`** (`--stages auto`) + `DFlash2` | `TP=2` NVLink (`V100`) / 파이프라인 (`--devices 0,1`) | **`PP`보다 `TP+EP` + `DFlash2` 우선** (`+47–80%`, 최대 `2×+`) |
| **`4×–6× V100` / `1×–2× A100 80GB`** | `A100`: `qwen4`/`flash` `FITQ-4.2/5.1` · `V100`: `VTQ-3.4/5.1` | `Llama-3.3-70B FITQ` / `VTQ` Full-VRAM | `2× A100` `799.8 tok/s` · `6× V100` `4+2` `1,002 tok/s` |

- **드래프터 선택 기준**:
  - **`DFlash2 B=16`** (`qwen4-dflash2-b16` / `flash-dflash2`): `T=0.0` · 코딩 · 구조화 JSON · `C8` 배치에 최적.
  - **`DMTP B=16`** (`qwen4-dmtp-b16` / `flash-dmtp-b16`): `T=0.7` 창의적 산문(`+16–35%`)에 최적.
  - **최소 VRAM**: `VX_DFLASH2_MODEL`을 비워 `@embedded` / `mtp.vxd` 또는 `0 MB` Suffix Decoding 2.0 사용.
- **한국어·영어 출력 품질 제어** ([docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)):
  - 순수 한국어 대화에는 `--lang-guard auto-ko-only`(코드·영문 입력 시 자동 해제), 순수 영문에는 `--lang-guard auto-en`(64K 영문 드래프트 어휘 자동 선택).
  - 긴 추론 체인 제한에는 `--max-think-tokens <N>` 또는 요청별 `reasoning_budget_tokens` 사용.

</details>

---

## 사전 양자화 모델 허브

SHA-256 검증이 완료된 사전 양자화 모델과 전용 투기적 드래프터 번들은 Hugging Face **[`karwin7664`](https://huggingface.co/karwin7664)**에서 바로 내려받을 수 있습니다(전체 등급·KL 표: **[docs/MODELS.md](docs/MODELS.md)**):

- **MoE — `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next 125.7B`** *(`vx pull --list`로 바로 다운로드 가능)*:
  - **Ampere `FITQ-128`**: [`Qwen4 FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) · [`FITQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) · [`Flash-Next 125.7B FITQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) · [`FITQ-4.2bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw)
  - **Volta `VTQ 1.0`**: [`Qwen4 VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [`VTQ-4.2bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) · [`Flash-Next 120B VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)
  - **Block-16 투기적 드래프터**: [`Qwen4 DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) · [`Qwen4 DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) · [`Flash-Next DFlash2-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) · [`Flash-Next DMTP-B16`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)
- **범용 Dense & VLM (`Muse-Glimmer-30B`, `Gemma 4 12B/31B`, `Qwen3-32B`, `Llama-3.3-70B`)**:
  - **Blackwell `NVFP4` & `NVFP4+VTQ`**: [`BX-Gemma-4-31B-Win16G`](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) · [`BX-Gemma-4-12B-NVFP4`](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) · [`BX-Muse-30B-Win16G`](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) · [`BX-Qwen3-32B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) · [`BX-Llama-3.3-70B-NVFP4-VTQ`](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ)
  - **Ampere `FITQ 1.0` & `FITQ-128`**: [`Muse-30B FITQ-4.5bpw`](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) · [`AX-Gemma-4-12B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) · [`AX-Gemma-4-31B-FITQ`](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) · [`AX-Qwen3-32B-FITQ`](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) · [`AX-Llama-3.3-70B-FITQ`](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)
  - **Volta `VTQ 1.0`**: [`VX-Muse-30B VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) · [`VX-Gemma-4-12B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) · [`VX-Gemma-4-31B-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) · [`VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) · [`VX-Llama-3.3-70B-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)

---

## 문서 안내

| 문서 | 주요 내용 |
| :--- | :--- |
| **[docs/ARCH_FORK_GUIDE.md](docs/ARCH_FORK_GUIDE.md)** | `CX_ARCH_PACKS × CX_MODEL_SCOPE` 2축 빌드 체계, 8종 포크 프로필, 무충돌 업스트림 합류 워크플로우 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 종단간 실행 파이프라인, 3-Tier Moving Market, 윈도우 트랙 훅, 소스 디렉터리 맵 |
| **[docs/MODELS.md](docs/MODELS.md)** | MoE, Dense/VLM, `DFlash2`/`DMTP` 전체 카탈로그, 양자화 등급·KL 표, 메모리 레짐 |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, 무손실/릴랙스 정책, `--opt-in` / `--disable` 규칙 |
| **[docs/QUALITY_GUIDE.ko.md](docs/QUALITY_GUIDE.ko.md)** · **[English](docs/QUALITY_GUIDE.md)** | 외래어/한자 혼입 차단, `--lang-guard`, `--ko-en-penalty`, 추천 샘플링 레시피 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 전체 CLI 플래그, HTTP 서빙 제어 옵션, 공개 `VX_*` 환경 변수 레퍼런스 |
| **[profiles/ada/README.md](profiles/ada/README.md)** · **[profiles/ampere/README.md](profiles/ampere/README.md)** · **[profiles/volta/README.md](profiles/volta/README.md)** | 아키텍처별 하드웨어 프로필, VRAM 예산, 토폴로지별 실측 벤치마크 |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 표준 `sparkDash` / `sparkDash-KO` 프롬프트 스위트 및 `SHA256SUMS.txt` |
| **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[SECURITY.md](SECURITY.md)** | 릴리스 변경 이력, 기여자 검증 게이트, 보안 정책 |

---

## 라이선스

**MIT License** — 자세한 내용은 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참조하세요.

동반 Hugging Face 체크포인트는 각 원본 모델의 라이선스(모델 저장소 내 `LICENSE` 포함)를 따릅니다.
