# AdaXceed (`sm_89` Ada Lovelace · `Ada-Dual-8`) Hardware Profiles

> **English** | **[한국어](README.ko.md)**

**AdaXceed** & **AdaXceed-Dense** (`adx`) target **NVIDIA Ada Lovelace (`sm_89`)** — prioritizing **Consumer GeForce RTX 40-Series (RTX 4060–4090, Windows WDDM & Linux)** alongside **Workstation / Datacenter Ada (RTX 6000 Ada, L40S)** with **zero GPU-model-name hardcoding**.

Every hardware decision is derived dynamically from live per-device CUDA telemetry (`sm_count`, `l2_bytes`, `max_persisting_l2_bytes`, `optin_smem_bytes`, WDDM/TCC driver mode, and a 30 us 4-warp live `FP8 f32/f16` MMA cycle-ratio probe):

- **`AdaPair-S8` Direct-IMMA (`src/arch/ada/adapair_s8_imma_sm89.cuh`)**: Zero-SMEM, zero-shuffle, zero-`xsum` symmetric `s8` (`m ^ 0x80`) `mma.m16n8k32` INT8 Tensor Core across all 6 `VTQ 1.0` tiers (`64..69`), with `M=1` 2-super-tile/warp (`64 rows/CTA`), adaptive Split-K, and bank-conflict-free coalesced SMEM-staged `VTQ -> E4M3/128` prefill.
- **Full-Rate `FP8 E4M3/128` QMMA (`src/arch/ada/ada_fp8_gemm_sm89.cuh`, `ada_nvfp4_e4m3_sm89.cuh`)**: 3-stage `cp.async` `BM=128 x BN=128 x BK=64` FP8 GEMM automatically selecting `F16Block128` (`2x` GeForce full rate: `660.6 TFLOPS` on RTX 4090 when probed `f32/f16 >= 1.35`, `1.71x` measured) vs `F32Direct` (full-rate on L40S / RTX 6000 Ada), paired with `PRMT + cvt.rn.f16x2.e4m3x2` hardware `NVFP4 E2M1` dequantization.
- **Adaptive L2 Persistence & Strip Sizing (`src/arch/ada/ada_l2_policy.cuh`, `ada_policy.h`)**: Sizes weight strips (`<= 25%` L2) and L2 persistence windows (`50%` WDDM / `70%` Linux-TCC, CUDA-Graph safe) across `24 MB..96 MB` Ada L2 caches.
- **`head_dim=512` Tensor Core FlashPrefill & Zero-D2H GPU SpecInfer (`src/dense/kern/gpu_dense_ops.cuh`)**: `80.5 KiB` `mma.m16n8k16` FlashAttention-2 prefill for Gemma 4 Global layers (`9.74x` faster `FlashAttn_Glob`), GPU dense residual SpecInfer (`T=0.7`), and GPU masked greedy argmax (`T=0.0` Grammar-Guided).

> **Verification Status (`v0.8.0`)**: Physical `sm_89` sweeps on **1× RTX 4060 Ti 16GB** (budget lower-tier consumer Ada) and **1× RTX 4090 24GB** (flagship consumer Ada) are complete on standardized [`sparkDash (EN)` + `sparkDash-KO`](../../benchmarks/prompts/README.md) (`Best-of-3 excl. warmup`, `lossless=yes`, `axd-kcheck 0 failure(s)`, `CTest 20/20 PASS`, `vx-no-global-cuda-static PASS`).

---

## Target Ada Hardware Baseline Matrix (Telemetry-Driven)

| SKU / Tier | Arch | SMs | VRAM | L2 Cache | Peak BW | FP8 (`f16`-acc) / INT8 | Recommended Recipe |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :--- |
| **RTX 4060 8GB** | `sm_89` | 24 | `8 GB` GDDR6 | `24 MB` | `272 GB/s` | `121.0 TFLOPS` | `Gemma-4-12B` (`NVFP4`/`VTQ`) + 3-Way Hybrid Offload |
| **RTX 4060 Ti 16GB** *(Verified)* | `sm_89` | 34 | `16 GB` GDDR6 | `32 MB` | `288 GB/s` | `176.5 TFLOPS` | `Muse-30B-Win16G` (`12.48 GiB`) & `Gemma-4-12B NVFP4` Full-VRAM |
| **RTX 4070 / 4070 Super 12GB** | `sm_89` | 46 / 56 | `12 GB` GDDR6X | `36 / 48 MB` | `504 GB/s` | `233 / 284 TFLOPS` | `Gemma-4-12B NVFP4` Full-VRAM · `Win12G` 30B/31B |
| **RTX 4070 Ti Super 16GB** | `sm_89` | 66 | `16 GB` GDDR6X | `48 MB` | `672 GB/s` | `352.8 TFLOPS` | `Muse-30B-Win16G` (`100%` VRAM + `DFlash-2`) |
| **RTX 4080 Super 16GB** | `sm_89` | 80 | `16 GB` GDDR6X | `64 MB` | `736 GB/s` | `417.8 TFLOPS` | `Muse-30B-Win16G` / `Gemma-4-31B-Win16G` Full-VRAM |
| **RTX 4090 24GB** *(Verified)* | `sm_89` | 128 | `24 GB` GDDR6X | `72 MB` | `1,008 GB/s` | `660.6 TFLOPS` | Full-VRAM `Muse-30B-Win16G` / `Gemma-4-12B NVFP4` + `C=16` |
| **L40S / RTX 6000 Ada 48GB** | `sm_89` | 142 | `48 GB` GDDR6 | `96 MB` | `864 / 960 GB/s` | `733 / 729 TFLOPS` *(full-rate `f32`-acc)* | `Llama-3.3-70B` / `Gemma-4-31B` Full-VRAM (auto `F32Direct`) |

---

## Verified Physical Measurements (`sparkDash EN + KO`, Pure Decode & Pure Prefill, Best-of-3, `lossless=yes`)

### 1. Pure Prefill (`vx-prefill`, `tok/s`, `INT8 KV`, Best-of-3)

| GPU | Model & Codec | Mode | `4K` | `16K` | `32K` | Gain vs Legacy OFF |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **1× RTX 4060 Ti 16GB** | `Gemma-4-12B` (`NVFP4`) | Ada Auto (`F16Block128`) | **`1,512.0`** | **`799.6`** | **`478.5`** | `+36.6% / +19.8% / +9.9%` *(vs Legacy `1,107 / 668 / 435`)* |
| **1× RTX 4060 Ti 16GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | Ada ON | **`962.9`** | **`941.2`** | **`905.9`** | `+14.8% / +14.4% / +13.5%` *(vs OFF `839 / 823 / 798`)* |
| **1× RTX 4090 24GB** | `Gemma-4-12B` (`NVFP4`) | **R4 Final Ada Auto** | **`6,518.6`** | **`6,374.0`** | **`5,566.1`** | **`1.77× / 2.79× / 3.80×`** *(vs v1 Legacy `3,678 / 2,286 / 1,466`)* |
| **1× RTX 4090 24GB** | `Gemma-4-12B` (`NVFP4`) | R4 Final `f32-acc` | `6,079.6` | `5,949.2` | `5,234.8` | `+30.1% / +30.0% / +27.0%` *(vs R4 Legacy `4,672 / 4,577 / 4,122`)* |
| **1× RTX 4090 24GB** | `Muse-30B-Win16G` (`NVFP4+VTQ`) | **R4 Final Ada ON** | **`3,722.5`** | **`3,957.2`** | **`3,834.7`** | **`+35.8% / +38.6% / +39.4%`** *(vs R4 OFF `2,740 / 2,854 / 2,751`)* |

### 2. Pure AR Decode (`M=1`, `sparkDash/code_c1.json`, `T=0.0`, `E[τ]=1.00`, `lossless=yes`)

| GPU | `Gemma-4-12B` (`NVFP4`) | `Muse-30B-Win16G` (`NVFP4+VTQ`) | Notes |
| :--- | ---: | ---: | :--- |
| **1× RTX 4060 Ti 16GB** | **`33.77 tok/s`** | **`19.74 tok/s`** *(vs OFF `18.95`)* | `99%` of sustained GDDR6 roofline |
| **1× RTX 4090 24GB** | **`101.63 tok/s`** *(R3 `101.69`, v1 `98.61`)* | **`61.91 tok/s`** *(vs v1 OFF `50.15` = **`+23.4%`**)* | `88.1%` of sustained GDDR6X roofline (`918 GB/s`) |

### 3. Single-Request Pure Speculative Decode (`C=1`, Best-of-3, `lossless=yes`)

#### A. `Gemma-4-12B` (`NVFP4` + `DFlash B=16`, `sparkDash` EN)

| Prompt (`json` vs `json_guided` separated) | RTX 4060 Ti `T=0.0` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.0` `tok/s (E[τ])` | RTX 4060 Ti `T=0.7` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.7` `tok/s (E[τ])` |
| :--- | :---: | :---: | :---: | :---: |
| `structured_c1` (`1->200`) | `224.15 (8.79)` | **`668.39 (8.50)`** *(R2 `745.27 (9.44)`)* | `125.73 (8.50)` | **`645.65 (8.50)`** *(R2 `721.83 (9.44)`, `4.19×` vs v1)* |
| `code_c1` (`binary_search`) | `230.18 (9.11)` | **`676.31 (8.79)`** | `130.87 (8.79)` | **`656.08 (8.79)`** *(`4.11×` vs v1 `159.8`)* |
| `prose_c1` (hash-map) | `72.76 (2.87)` | **`259.03 (3.31)`** *(`+21.5%` vs v1)* | `51.90 (3.11)` | **`240.49 (3.19)`** *(`3.62×` vs v1 `66.4`)* |
| `json_c1` (**Free JSON**) | `129.46 (5.10)` | **`389.20 (5.00)`** | `88.89 (5.67)` | **`509.22 (6.71)`** *(`4.59×` vs v1 `111.0`)* |
| `json_guided_c1` (**Grammar-Guided**) | `172.06 (7.50)` | **`535.15 (7.50)`** *(`+33.6%` vs v1 `400.5`)* | `122.29 (6.71)` | **`488.78 (7.08)`** *(`2.82×` vs v1 `173.4`)* |

#### B. `Muse-30B-Win16G` (`NVFP4+VTQ_T3P5` + `DFlash-2 B=16`, `sparkDash` EN & `sparkDash-KO`)

| Suite / Prompt | RTX 4060 Ti `T=0.0` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.0` `tok/s (E[τ])` | RTX 4060 Ti `T=0.7` `tok/s (E[τ])` | RTX 4090 **R4 Final** `T=0.7` `tok/s (E[τ])` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** `structured_c1` | `226.74 (15.94)` | **`744.66 (15.94)`** | `225.01 (15.94)` | **`737.52 (15.94)`** |
| **EN** `code_c1` | `205.73 (14.50)` | **`671.77 (14.50)`** | `204.14 (14.50)` | **`664.61 (14.50)`** |
| **EN** `prose_c1` | `57.20 (3.98)` | **`182.83 (3.92)`** | `58.24 (4.11)` | **`189.72 (4.11)`** |
| **EN** `json_c1` (**Free JSON**) | `108.68 (7.50)` | **`355.05 (7.50)`** | `133.37 (9.11)` | **`461.55 (9.81)`** |
| **EN** `json_guided_c1` (**Grammar**) | `113.20 (7.97)` | **`356.49 (7.73)`** | `129.34 (9.11)` | **`388.23 (8.50)`** |
| **KO** `structured_c1` | `227.29 (15.94)` | **`744.19 (15.94)`** | `225.56 (15.94)` | **`735.35 (15.94)`** |
| **KO** `code_c1` | `176.87 (12.43)` | **`576.06 (12.43)`** | `204.41 (14.50)` | **`662.48 (14.50)`** |
| **KO** `prose_c1` | `44.16 (3.07)` | **`146.57 (3.15)`** | `39.52 (2.77)` | **`127.13 (2.77)`** |
| **KO** `json_c1` (**Free JSON**) | `123.32 (8.50)` | **`392.67 (8.23)`** | `140.82 (9.81)` | **`475.64 (10.20)`** |
| **KO** `json_guided_c1` (**Grammar**) | `112.79 (7.97)` | **`365.64 (7.97)`** | `150.36 (10.62)` | **`483.15 (10.62)`** |

### 4. Multi-Request Pure Decode (`C=1..16`, `Muse-30B-Win16G` + `DFlash-2 Lossless`, `T=0.0`, Best-of-3)

| Workload | GPU | `C=1` Pure Decode | `C=4` Pure Decode | `C=8` Pure Decode | `C=16` Pure Decode | `E[τ]` / `parity` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`structured_c16`** | RTX 4060 Ti 16GB | `224.56 tok/s` | `349.26 tok/s` | `408.57 tok/s` | **`521.86 tok/s`** | `15.94` / **`16/16`** |
| **`structured_c16`** | RTX 4090 24GB (**R4 Final**) | **`710.51 tok/s`** | **`969.42 tok/s`** | **`1,150.73 tok/s`** | **`1,463.88 tok/s`** *(R3 `1,467.38`)* | `15.94` / **`16/16`** |
| **`code_c16`** | RTX 4060 Ti 16GB | `203.39 tok/s` | `195.41 tok/s` | `251.25 tok/s` | **`276.91 tok/s`** | `9.94` / `12/16` |
| **`code_c16`** | RTX 4090 24GB (**R4 Final**) | **`626.90 tok/s`** | **`595.24 tok/s`** | **`766.61 tok/s`** | **`784.34 tok/s`** | `10.09` / `14/16` |

---

## Build & Verification Commands

```bash
# Full AdaXceed profile (MoE + Universal Dense, sm_89 native SASS)
cmake -S . -B build-adaxceed -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed -DVX_WERROR=ON
cmake --build build-adaxceed -j

# Lightweight AdaXceed-Dense profile (Universal Dense/VLM only, emits vx + adx alias)
cmake -S . -B build-adx -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=adaxceed-dense -DVX_WERROR=ON
cmake --build build-adx -j

# Verify Ada runtime telemetry, FP8 accum auto-detection, and all 6 VTQ AdaPair-S8 tiers
./build-adx/vx arch-matrix --live
./build-adx/vx dense kcheck
```
