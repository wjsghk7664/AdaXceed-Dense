# AdaXceed (`sm_89` Ada Lovelace · `Ada-Dual-8`) 하드웨어 프로파일

> **[English](README.md)** | **한국어**

**AdaXceed** 및 **AdaXceed-Dense** (`adx`)는 **NVIDIA Ada Lovelace (`sm_89`)** 아키텍처를 타깃으로 하며, **GPU 카드명 하드코딩 0%** 원칙하에 **소비자 주력 GeForce RTX 40 시리즈(RTX 4060–4090, Windows WDDM 및 Linux)**를 최우선으로 지원하면서 **워크스테이션·데이터센터 Ada(RTX 6000 Ada, L40S)**까지 하나의 적응형 경로로 최적화합니다.

모든 하드웨어 정책 결정은 런타임 디바이스별 CUDA 텔레메트리(`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM/TCC 드라이버 모드, 그리고 GeForce `2x` 풀레이트 `F16Block128` vs 데이터센터 `F32Direct`를 30 us 만에 실측 판별하는 4-워프 `FP8 f32/f16` MMA 사이클 비율 프로브)에서 동적으로 도출됩니다.

- **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**: 6종 `VTQ 1.0` 티어(`64..69`) 전체를 대상으로 Zero-SMEM, Zero-Shuffle, Zero-`xsum` 대칭 `s8` (`m ^ 0x80`) `mma.m16n8k32` INT8 Tensor Core를 구동합니다. `M=1` 2-슈퍼타일/워프(`64 rows/CTA`), 적응형 Split-K, 그리고 뱅크 충돌 없는 SMEM 스테이징 기반 코얼레스드 `VTQ -> E4M3/128` 프리필을 포함합니다.
- **풀레이트 `FP8 E4M3/128` QMMA (`src/arch/ada/ada_fp8_gemm_sm89.cuh`, `ada_nvfp4_e4m3_sm89.cuh`)**: 3-스테이지 `cp.async` `BM=128 x BN=128 x BK=64` FP8 GEMM이 실측 `f32/f16 >= 1.35` 시 `F16Block128` (`2x` GeForce 풀레이트: RTX 4090 `660.6 TFLOPS`, 실측 비율 `1.71x`)을, 그렇지 않으면 `F32Direct` (L40S / RTX 6000 Ada 풀레이트)를 자동 선택하며, `PRMT + cvt.rn.f16x2.e4m3x2` 1사이클 하드웨어 `NVFP4 E2M1` 디퀀타이제이션과 결합됩니다.
- **적응형 L2 영속 캐시 및 스트립 크기 산출 (`src/arch/ada/ada_l2_policy.cuh`, `ada_policy.h`)**: `24 MB..96 MB` Ada L2 캐시 용량에 맞춰 가중치 스트립(`<= 25%` L2)과 L2 영속 윈도우(WDDM `50%` / Linux-TCC `70%`, CUDA Graph 캡처 안전)를 동적으로 산출합니다.
- **`head_dim=512` Tensor Core FlashPrefill 및 Zero-D2H GPU SpecInfer (`src/dense/kern/gpu_dense_ops.cuh`)**: Gemma 4 Global 어텐션용 `80.5 KiB` `mma.m16n8k16` FlashAttention-2 프리필(`FlashAttn_Glob` `9.74x` 가속), GPU Dense 잔차 SpecInfer(`T=0.7`), 및 GPU 마스킹 그리디 Argmax(`T=0.0` Grammar-Guided)를 제공합니다.

> **검증 상태 (`v0.8.0`)**: **1× RTX 4060 Ti 16GB**(가성비 하위 소비자 Ada) 및 **1× RTX 4090 24GB**(플래그십 소비자 Ada) 실기 `sm_89` 전수 벤치마크를 표준 [`sparkDash (EN)` + `sparkDash-KO`](../../benchmarks/prompts/README.md) 세트에서 완료했습니다 (`Best-of-3 excl. warmup`, `lossless=yes`, `axd-kcheck 0 failure(s)`, `CTest 20/20 PASS`, `vx-no-global-cuda-static PASS`).

---

## 타깃 Ada 하드웨어 기준 매트릭스 (텔레메트리 자동 적응)

| SKU / 티어 | 아키텍처 | SM 수 | VRAM | L2 캐시 | 최대 대역폭 | FP8 (`f16`-acc) / INT8 | 권장 레시피 |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B` (`NVFP4`/`VTQ`) + 3-Way 하이브리드 오프로드 |
| **RTX 4060 Ti 16GB** *(실기 검증)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) 및 `Gemma-4-12B NVFP4` Full-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` Full-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` Full-VRAM |
| **RTX 4090 24GB** *(실기 검증)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | Full-VRAM `Muse-30B-Win16G` / `Gemma-4-12B NVFP4` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(풀레이트 `f32`-acc)* | `Llama-3.3-70B` / `Gemma-4-31B` Full-VRAM (`F32Direct` 자동 선택) |

---

## 실기 검증 결과 (`sparkDash EN + KO`, 순수 디코딩 및 순수 프리필, Best-of-3, `lossless=yes`)

### 1. 순수 프리필 (`vx-prefill`, `tok/s`, `INT8 KV`, Best-of-3)

| GPU | 모델 및 코덱 | 모드 | `4K` | `16K` | `32K` | Legacy OFF 대비 향상 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | Ada Auto (`F16Block128`) | **`1,512.0`** | **`799.6`** | **`478.5`** | `+36.6% / +19.8% / +9.9%` *(Legacy `1,107 / 668 / 435` 대비)* |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | Ada ON | **`962.9`** | **`941.2`** | **`905.9`** | `+14.8% / +14.4% / +13.5%` *(OFF `839 / 823 / 798` 대비)* |
| **1× RTX 4090 24GB** | `Gemma-4-12B` (`NVFP4`) | **R4 Final Ada Auto** | **`6,518.6`** | **`6,374.0`** | **`5,566.1`** | **`1.77× / 2.79× / 3.80×`** *(v1 Legacy `3,678 / 2,286 / 1,466` 대비)* |
| **1× RTX 4090 24GB** | `Gemma-4-12B` (`NVFP4`) | R4 Final `f32-acc` | `6,079.6` | `5,949.2` | `5,234.8` | `+30.1% / +30.0% / +27.0%` *(R4 Legacy `4,672 / 4,577 / 4,122` 대비)* |
| **1× RTX 4090 24GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | **R4 Final Ada ON** | **`3,722.5`** | **`3,957.2`** | **`3,834.7`** | **`+35.8% / +38.6% / +39.4%`** *(R4 OFF `2,740 / 2,854 / 2,751` 대비)* |

### 2. 순수 AR 디코딩 (`M=1`, `sparkDash/code_c1.json`, `T=0.0`, `E[τ]=1.00`, `lossless=yes`)

| GPU | `Gemma-4-12B` (`NVFP4`) | `Muse-30B-Win16G` (`NVFP4+VTQ`) | 비고 |
| :--- | ---: | ---: | :--- |
| **1× RTX 4060 Ti 16GB** | **`33.77 tok/s`** | **`19.74 tok/s`** *(OFF `18.95` 대비)* | 실측 GDDR6 루프라인의 `99%` 달성 |
| **1× RTX 4090 24GB** | **`101.63 tok/s`** *(R3 `101.69`, v1 `98.61`)* | **`61.91 tok/s`** *(v1 OFF `50.15` 대비 **`+23.4%`**)* | 실측 GDDR6X 루프라인(`918 GB/s`)의 `88.1%` 달성 |

### 3. 단일 요청 순수 투기 디코딩 (`C=1`, Best-of-3, `lossless=yes`)

#### A. `Gemma-4-12B` (`NVFP4` + `DFlash B=16`, `sparkDash` EN)

| 프롬프트 (`json` vs `json_guided` 분리) | RTX 4060 Ti `T=0.0` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.0` `tok/s (E[τ])` | RTX 4060 Ti `T=0.7` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.7` `tok/s (E[τ])` |
| :--- | :---: | :---: | :---: | :---: |
| `structured_c1` (`1->200`) | `224.15 (8.79)` | **`668.39 (8.50)`** *(R2 `745.27 (9.44)`)* | `125.73 (8.50)` | **`645.65 (8.50)`** *(R2 `721.83 (9.44)`, v1 대비 `4.19×`)* |
| `code_c1` (`binary_search`) | `230.18 (9.11)` | **`676.31 (8.79)`** | `130.87 (8.79)` | **`656.08 (8.79)`** *(v1 `159.8` 대비 `4.11×`)* |
| `prose_c1` (hash-map) | `72.76 (2.87)` | **`259.03 (3.31)`** *(v1 대비 `+21.5%`)* | `51.90 (3.11)` | **`240.49 (3.19)`** *(v1 `66.4` 대비 `3.62×`)* |
| `json_c1` (**자유 JSON**) | `129.46 (5.10)` | **`389.20 (5.00)`** | `88.89 (5.67)` | **`509.22 (6.71)`** *(v1 `111.0` 대비 `4.59×`)* |
| `json_guided_c1` (**Grammar-Guided**) | `172.06 (7.50)` | **`535.15 (7.50)`** *(v1 `400.5` 대비 `+33.6%`)* | `122.29 (6.71)` | **`488.78 (7.08)`** *(v1 `173.4` 대비 `2.82×`)* |

#### B. `Muse-30B-Win16G` (`NVFP4+VTQ_T3P5` + `DFlash-2 B=16`, `sparkDash` EN 및 `sparkDash-KO`)

| 스위트 / 프롬프트 | RTX 4060 Ti `T=0.0` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.0` `tok/s (E[τ])` | RTX 4060 Ti `T=0.7` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.7` `tok/s (E[τ])` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` | `226.74 (15.94)` | **`744.66 (15.94)`** | `225.01 (15.94)` | **`737.52 (15.94)`** |
| **EN** `code_c1` | `205.73 (14.50)` | **`671.77 (14.50)`** | `204.14 (14.50)` | **`664.61 (14.50)`** |
| **EN** `prose_c1` | `57.20 (3.98)` | **`182.83 (3.92)`** | `58.24 (4.11)` | **`189.72 (4.11)`** |
| **EN** `json_c1` (**자유 JSON**) | `108.68 (7.50)` | **`355.05 (7.50)`** | `133.37 (9.11)` | **`461.55 (9.81)`** |
| **EN** `json_guided_c1` (**Grammar**) | `113.20 (7.97)` | **`356.49 (7.73)`** | `129.34 (9.11)` | **`388.23 (8.50)`** |
| **KO** `structured_c1` | `227.29 (15.94)` | **`744.19 (15.94)`** | `225.56 (15.94)` | **`735.35 (15.94)`** |
| **KO** `code_c1` | `176.87 (12.43)` | **`576.06 (12.43)`** | `204.41 (14.50)` | **`662.48 (14.50)`** |
| **KO** `prose_c1` | `44.16 (3.07)` | **`146.57 (3.15)`** | `39.52 (2.77)` | **`127.13 (2.77)`** |
| **KO** `json_c1` (**자유 JSON**) | `123.32 (8.50)` | **`392.67 (8.23)`** | `140.82 (9.81)` | **`475.64 (10.20)`** |
| **KO** `json_guided_c1` (**Grammar**) | `112.79 (7.97)` | **`365.64 (7.97)`** | `150.36 (10.62)` | **`483.15 (10.62)`** |

### 4. 다중 요청 순수 디코딩 (`C=1..16`, `Muse-30B-Win16G` + `DFlash-2 Lossless`, `T=0.0`, Best-of-3)

| 워크로드 | GPU | `C=1` 순수 디코딩 | `C=4` 순수 디코딩 | `C=8` 순수 디코딩 | `C=16` 순수 디코딩 | `E[τ]` / `parity` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | RTX 4060 Ti 16GB | `224.56 tok/s` | `349.26 tok/s` | `408.57 tok/s` | **`521.86 tok/s`** | `15.94` / **`16/16`** |
| **`structured_c16`** | RTX 4090 24GB (**R4 Final**) | **`710.51 tok/s`** | **`969.42 tok/s`** | **`1,150.73 tok/s`** | **`1,463.88 tok/s`** *(R3 `1,467.38`)* | `15.94` / **`16/16`** |
| **`code_c16`** | RTX 4060 Ti 16GB | `203.39 tok/s` | `195.41 tok/s` | `251.25 tok/s` | **`276.91 tok/s`** | `9.94` / `12/16` |
| **`code_c16`** | RTX 4090 24GB (**R4 Final**) | **`626.90 tok/s`** | **`595.24 tok/s`** | **`766.61 tok/s`** | **`784.34 tok/s`** | `10.09` / `14/16` |

---

## 빌드 및 검증 명령

```bash
# 전체 AdaXceed 프로파일 (MoE + Universal Dense, sm_89 네이티브 SASS)
cmake -S . -B build-adaxceed -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed -DVX_WERROR=ON
cmake --build build-adaxceed -j

# 경량 AdaXceed-Dense 프로파일 (Universal Dense/VLM 전용, vx + adx 별칭 생성)
cmake -S . -B build-adx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-adx -j

# Ada 런타임 텔레메트리, FP8 누적 자동 판별 및 6종 VTQ AdaPair-S8 티어 검증
./build-adx/vx arch-matrix --live
./build-adx/vx dense kcheck
```
