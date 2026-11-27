// Fast-compiling CUDA translation unit for 4x V100 NVLink TP+EP S4 prefill.
// Stage 2 optimizations:
// - Coalesced SMEM-staged Q8S (16B-aligned Split-Q8_0) Volta TC GEMM for HC down/up
// - TP-4 GDN WY 32-row chunked TC recurrence (<4, 12, 2560>)
// - TP-4 QSA Tensor-Core G=6 attention (48 KB SMEM)
// - 3-way bucketed EP-filtered MoE routing plan (NB=1/2/4 small-M tiles) + float4 silu_mul / prep_x
// - Zero-incast parallel-load NVLink P2P AllReduce (Direct-Pull & 1-peer/CTA Full-Mesh RS+AG)
#include "prefill/tpep_pf_ops.h"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include "prefill/tpep_cublas.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "core/error.h"

namespace vx::gpu {
using namespace vx::kern;

namespace {

static std::atomic<const int32_t*> g_tpep_ntiles_by_dev[64]{};
static std::atomic<const int32_t*> g_tpep_t64_ntiles_by_dev[64]{};
static std::atomic<bool> g_tpep_active_by_dev[64]{};
struct TpSplitScratch {
  std::mutex mu;
  PfTile* tiles32 = nullptr;
  int32_t* ntiles32 = nullptr;
  int cap = 0;
};
static TpSplitScratch g_tpep_split_dev[64]{};
static TpCublasApi g_cublas_api{};
static std::mutex g_cublas_api_mu;
static TpCublasDev g_cublas_dev[64]{};

__global__ void __launch_bounds__(256) pf_tpep_x_to_f16_kernel(
    const float* __restrict__ raw_x, int64_t ldx, int n_tok, int K,
    __half* __restrict__ x_hi, __half* __restrict__ x_lo) {
  const int K4 = K >> 2;
  const size_t total4 = static_cast<size_t>(n_tok) * K4;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / K4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * K4);
    const float4 v = *reinterpret_cast<const float4*>(raw_x + static_cast<int64_t>(r) * ldx + c4 * 4);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(x_hi)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                     *reinterpret_cast<const uint32_t*>(&h1));
    if (x_lo) {
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
      const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
      reinterpret_cast<uint2*>(x_lo)[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&l0),
                                                       *reinterpret_cast<const uint32_t*>(&l1));
    }
  }
}

__global__ void __launch_bounds__(256) pf_tpep_apply_epi_kernel(
    float* __restrict__ y, int64_t ldy, int n_tok, int M, int epi) {
  const size_t total = static_cast<size_t>(n_tok) * M;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / M);
    const int m = static_cast<int>(idx - static_cast<size_t>(r) * M);
    float* p = y + static_cast<int64_t>(r) * ldy + m;
    *p = epilogue(epi, *p);
  }
}

__global__ void __launch_bounds__(256) pf_deq_q8s_down_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  constexpr float kWScale = 64.0f;
  const int K8 = K >> 3;
  const size_t total8 = static_cast<size_t>(M) * K8;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total8;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / K8);
    const int k8 = static_cast<int>(idx - static_cast<size_t>(r) * K8);
    const int k = k8 << 3;
    const int sb = k >> 8;
    const int b = (k >> 5) & 7;
    const int in_b = k & 31;
    const uint8_t* sbp = w + static_cast<int64_t>(r) * row_bytes + static_cast<int64_t>(sb) * 272;
    const uint2 qs2 = __ldg(reinterpret_cast<const uint2*>(sbp + b * 32 + in_b));
    const float s = f16f(__ldg(reinterpret_cast<const uint16_t*>(sbp + 256 + b * 2))) * kWScale;
    const int8_t* q = reinterpret_cast<const int8_t*>(&qs2);
    const __half2 h0 = __floats2half2_rn(static_cast<float>(q[0]) * s, static_cast<float>(q[1]) * s);
    const __half2 h1 = __floats2half2_rn(static_cast<float>(q[2]) * s, static_cast<float>(q[3]) * s);
    const __half2 h2 = __floats2half2_rn(static_cast<float>(q[4]) * s, static_cast<float>(q[5]) * s);
    const __half2 h3 = __floats2half2_rn(static_cast<float>(q[6]) * s, static_cast<float>(q[7]) * s);
    reinterpret_cast<uint4*>(dst)[idx] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

__global__ void __launch_bounds__(256) pf_deq_q8s_up_f16_kernel(
    const uint8_t* __restrict__ w, int64_t row_bytes, int M, int K, __half* __restrict__ dst) {
  constexpr float kWScale = 64.0f;
  const int K8 = K >> 3;
  const size_t total8 = static_cast<size_t>(M) * K8;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total8;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / K8);
    const int k8 = static_cast<int>(idx - static_cast<size_t>(r) * K8);
    const int k = k8 << 3;
    const int g = k >> 5;
    const uint8_t* wrow = w + static_cast<int64_t>(r) * row_bytes;
    const uint2 qs2 = __ldg(reinterpret_cast<const uint2*>(wrow + k));
    const float s = f16f(__ldg(reinterpret_cast<const uint16_t*>(wrow + 320 + g * 2))) * kWScale;
    const int8_t* q = reinterpret_cast<const int8_t*>(&qs2);
    const __half2 h0 = __floats2half2_rn(static_cast<float>(q[0]) * s, static_cast<float>(q[1]) * s);
    const __half2 h1 = __floats2half2_rn(static_cast<float>(q[2]) * s, static_cast<float>(q[3]) * s);
    const __half2 h2 = __floats2half2_rn(static_cast<float>(q[4]) * s, static_cast<float>(q[5]) * s);
    const __half2 h3 = __floats2half2_rn(static_cast<float>(q[6]) * s, static_cast<float>(q[7]) * s);
    reinterpret_cast<uint4*>(dst)[idx] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

static bool pf_tpep_prof_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_PF_TPEP_PROF");
    return s && *s && std::atoi(s) > 0;
  }();
  return on;
}

struct TpProf {
  static constexpr int kMaxCats = 24;
  struct Rec { int cat; cudaEvent_t e0, e1; };
  std::mutex mu;
  int dev = 0;
  const char* names[kMaxCats] = {};
  double ms[kMaxCats] = {};
  uint64_t cnt[kMaxCats] = {};
  std::vector<Rec> recs;
  std::vector<cudaEvent_t> pool;
  bool hooked = false;

  cudaEvent_t get_ev() {
    if (!pool.empty()) { auto e = pool.back(); pool.pop_back(); return e; }
    cudaEvent_t e = nullptr;
    cudaEventCreate(&e);
    return e;
  }
  void flush_locked() {
    if (recs.empty()) return;
    int prev = 0; cudaGetDevice(&prev); cudaSetDevice(dev);
    cudaEventSynchronize(recs.back().e1);
    for (const auto& r : recs) {
      float dt = 0.f;
      if (cudaEventElapsedTime(&dt, r.e0, r.e1) == cudaSuccess) {
        ms[r.cat] += dt;
        cnt[r.cat] += 1;
      }
      pool.push_back(r.e0);
      pool.push_back(r.e1);
    }
    recs.clear();
    cudaSetDevice(prev);
  }
  void dump_and_reset(const char* tag) {
    std::lock_guard lk(mu);
    flush_locked();
    double tot = 0.0;
    for (int i = 0; i < kMaxCats; ++i) tot += ms[i];
    if (tot <= 0.0) return;
    std::fprintf(stderr, "=== TPEP_PROF [%s] dev=%d total_prof=%.1f ms ===\n", tag, dev, tot);
    for (int i = 0; i < kMaxCats; ++i) {
      if (cnt[i] == 0) continue;
      std::fprintf(stderr, "  %-20s : %7.2f ms  (%5llu calls, %6.2f us/call, %4.1f%%)\n",
                   names[i] ? names[i] : "?", ms[i], static_cast<unsigned long long>(cnt[i]),
                   ms[i] * 1000.0 / static_cast<double>(cnt[i]), 100.0 * ms[i] / tot);
      ms[i] = 0.0;
      cnt[i] = 0;
    }
  }
};

static TpProf& tp_prof() { static TpProf p; return p; }

struct ProfScope {
  bool active = false;
  int cat = 0;
  cudaStream_t st = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  ProfScope(int c, const char* name, cudaStream_t s) : cat(c), st(s) {
    if (!pf_tpep_prof_on()) return;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d != 0) return;  // profile rank 0 (dev 0) only
    auto& P = tp_prof();
    std::lock_guard lk(P.mu);
    P.names[c] = name;
    if (P.recs.size() >= 8192) P.flush_locked();
    e0 = P.get_ev();
    e1 = P.get_ev();
    cudaEventRecord(e0, st);
    active = true;
  }
  ~ProfScope() {
    if (!active) return;
    cudaEventRecord(e1, st);
    auto& P = tp_prof();
    std::lock_guard lk(P.mu);
    P.recs.push_back({cat, e0, e1});
  }
};

static constexpr uint64_t kPfTpWaitNs = 20000000000ull;  // 20 s safety timeout
static constexpr int32_t kPfTpBucketMagic = 0x54504550;  // 'TPEP'

__device__ __forceinline__ unsigned long long pf_tp_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void pf_tp_st_vol64(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t pf_tp_ld_acq_sys64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void pf_tp_sleep(unsigned ns) {
#if __CUDA_ARCH__ >= 700
  asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
  (void)ns;
#endif
}

__device__ __forceinline__ float4 pf_tp_ld_cv4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 pf_tp_ld_cv_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t pf_tp_ld_cv_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

static int pf_tpep_ar_mode() {
  static const int m = [] {
    const char* s = std::getenv("VX_PF_TPEP_AR_MODE");
    return (s && *s) ? std::atoi(s) : 1;  // default 1 = Full-Mesh RS+AG (2x lower NVLink traffic)
  }();
  return m;
}

// =================================================================================================
// 1. Coalesced SMEM-staged Q8S (Split-Q8_0) Volta TC GEMM for Patch 15e HC down & up
//    - hc_down (IS_UP=false, SK=true):  K=10240 (40 superblocks of 272 B = 16 u4 qs + 1 u4 d)
//      Per-warp SMEM: 32 rows x 17 u4 = 8,704 B -> 34,816 B total (>= 16,384 B SK reduction)
//    - hc_up   (IS_UP=true,  SK=false): K=320 (2 chunks x 5 groups = 10 u4 qs + 2 u4 d)
//      Per-warp SMEM: 32 rows x (11 + 2) u4 = 6,656 B -> 26,624 B total (3 CTAs/SM)
//    Bit-exact to pf_gemm_kernel<T_Q8_0>.
// =================================================================================================
static constexpr size_t kQ8sDownSmem = 4ull * 32ull * 17ull * 16ull;  // 34,816 B
static constexpr size_t kQ8sUpSmem   = 4ull * 32ull * 13ull * 16ull;  // 26,624 B

template <bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_q8s_down_kernel(const PfGemmArgs a) {
  extern __shared__ __align__(16) uint4 pf_q8s_sm[];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_s[kPfTok];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
  const int ntok = min(kPfTok, a.n_tok - t0);
  if (tid < kPfTok) {
    const int xr = tid < ntok ? t0 + tid : -1;
    s_x[tid] = xr;
    s_o[tid] = xr;
    s_s[tid] = xr >= 0 ? a.xs[xr] : 0.f;
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * 32;
  if (wr0 >= a.M) return;

  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int my = 8 * q + j;
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[4];
  const uint4* xl4[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  const int n_sb = a.K / 256;
  const int per = (n_sb + kPfWarps - 1) / kPfWarps;
  const int sb_lo = min(n_sb, warp * per);
  const int sb_hi = min(n_sb, sb_lo + per);

  uint4* sm_w = pf_q8s_sm + warp * (32 * 17);
  const int sub_r = lane >> 4;
  const int col16 = lane & 15;
  const int gr_d = wr0 + lane;
  const uint8_t* wbase_d = (gr_d < a.M) ? (a.w + static_cast<int64_t>(gr_d) * a.row_bytes + 256) : nullptr;

#pragma unroll 1
  for (int sb = sb_lo; sb < sb_hi; ++sb) {
    const int64_t sb_off = static_cast<int64_t>(sb) * 272;
    // 100% coalesced 256B loads: 16 lanes load 16 uint4s of one row, 2 rows per step
#pragma unroll 2
    for (int rr = 0; rr < 32; rr += 2) {
      const int r = rr + sub_r;
      const int gr = wr0 + r;
      sm_w[r * 17 + col16] = (gr < a.M)
                                 ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + sb_off) + col16)
                                 : make_uint4(0u, 0u, 0u, 0u);
    }
    sm_w[lane * 17 + 16] = wbase_d ? __ldg(reinterpret_cast<const uint4*>(wbase_d + sb_off)) : make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    const uint4 d_vec = sm_w[my * 17 + 16];
    const uint32_t d_u32[4] = {d_vec.x, d_vec.y, d_vec.z, d_vec.w};

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      const int g = sb * 8 + b;
      const uint4* xgh[4];
      const uint4* xgl[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        xgh[nb] = xh4[nb] + 32 * g;
        if constexpr (HILO) xgl[nb] = xl4[nb] + 32 * g;
      }

      const uint4 v0 = sm_w[my * 17 + 2 * b];
      const uint4 v1 = sm_w[my * 17 + 2 * b + 1];
      const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const uint16_t dh = static_cast<uint16_t>((d_u32[b >> 1] >> (16 * (b & 1))) & 0xffffu);
      const float s0 = rv ? f16f(dh) : 0.f;

      uint32_t c[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) pf_bytes_h2(qw[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);

      const float fa = __shfl_sync(0xffffffffu, s0, srcA);
      const float fb = __shfl_sync(0xffffffffu, s0, srcB);

      PfAcc sub_acc[4], sbl_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        pf_acc_zero(sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(sbl_acc[nb]);
      }
#pragma unroll
      for (int st4 = 0; st4 < 2; ++st4) {
        const int k0 = 16 * st4;
        PfA8 a8_0, a8_1;
        pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
        pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh0 = __ldg(xgh[nb] + k0);
          const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
          if constexpr (HILO) {
            const uint4 xl0 = __ldg(xgl[nb] + k0);
            const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
            PfAcc& dl = kPfSplitHiLo ? sbl_acc[nb] : sub_acc[nb];
            pf_mma4_acc(dl, a8_0, a8_1, xl0, xl1);
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8], sbl[8];
        pf_mma_unpack(sub, sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(sbl, sbl_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[nb][i] = fmaf((i & 2) ? fb : fa, (HILO && kPfSplitHiLo) ? sub[i] + sbl[i] : sub[i], acc[nb][i]);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(pf_q8s_sm);
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) red[(warp * 32 + 8 * nb + i) * 32 + lane] = acc[nb][i];
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float t = red[(8 * nb + i) * 32 + lane];
#pragma unroll
      for (int w = 1; w < kPfWarps; ++w) t += red[(w * 32 + 8 * nb + i) * 32 + lane];
      acc[nb][i] = t;
    }

#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
    }
}

template <bool HILO>
__global__ void __launch_bounds__(kPfThreads, HILO ? 2 : 3) pf_gemm_q8s_up_kernel(const PfGemmArgs a) {
  extern __shared__ __align__(16) uint4 pf_q8s_sm[];
  __shared__ int s_x[kPfTok], s_o[kPfTok];
  __shared__ float s_s[kPfTok];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = static_cast<int>(blockIdx.y) * kPfTok;
  const int ntok = min(kPfTok, a.n_tok - t0);
  if (tid < kPfTok) {
    const int xr = tid < ntok ? t0 + tid : -1;
    s_x[tid] = xr;
    s_o[tid] = xr;
    s_s[tid] = xr >= 0 ? a.xs[xr] : 0.f;
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * kPfRows + warp * 32;
  if (wr0 >= a.M) return;

  const int q = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
  const int my = 8 * q + j;
  const int row0 = wr0 + 8 * q;
  const int rowA = row0 + j;
  const bool rv = rowA < a.M;

  const uint4* xh4[4];
  const uint4* xl4[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int xr = s_x[8 * nb + j];
    const int64_t off = pf_x4(xr >= 0 ? xr : s_x[0], a.K);
    xh4[nb] = reinterpret_cast<const uint4*>(a.xh) + off;
    if constexpr (HILO) xl4[nb] = reinterpret_cast<const uint4*>(a.xl) + off;
  }

  const int rDa = (lane & 1) + 4 * (lane >> 4), rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  float acc[4][8];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nb][i] = 0.f;

  // Per-warp SMEM: sm_qs [32][11] u4 (5 groups = 10 u4 + 1 pad) + sm_d [32][2] u4 (10 halfs + pad)
  uint4* sm_qs = pf_q8s_sm + warp * (32 * 13);
  uint4* sm_d = sm_qs + 32 * 11;

  // Load all 32 rows' scales (32 x 2 u4 at offset +320) once
  const int dr_sub = lane >> 1;
  const int dc = lane & 1;
#pragma unroll
  for (int rr = 0; rr < 32; rr += 16) {
    const int r = rr + dr_sub;
    const int gr = wr0 + r;
    sm_d[r * 2 + dc] = (gr < a.M)
                           ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + 320) + dc)
                           : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncwarp();
  const uint4 d0 = sm_d[my * 2];
  const uint4 d1 = sm_d[my * 2 + 1];
  const uint32_t d_u32[5] = {d0.x, d0.y, d0.z, d0.w, d1.x};

  // Load 5 groups (10 u4 = 160 B/row) per chunk across 2 chunks (3 rows per step, 30/32 lanes active, 100% coalesced)
  const int r_grp = (lane < 10) ? 0 : ((lane < 20) ? 1 : ((lane < 30) ? 2 : 3));
  const int c10 = lane - r_grp * 10;

#pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
    const int64_t ch_off = static_cast<int64_t>(ch) * 160;
    if (r_grp < 3) {
#pragma unroll
      for (int rr = 0; rr < 32; rr += 3) {
        const int r = rr + r_grp;
        if (r < 32) {
          const int gr = wr0 + r;
          sm_qs[r * 11 + c10] = (gr < a.M)
                                    ? __ldg(reinterpret_cast<const uint4*>(a.w + static_cast<int64_t>(gr) * a.row_bytes + ch_off) + c10)
                                    : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncwarp();

#pragma unroll 1
    for (int b = 0; b < 5; ++b) {
      const int g = ch * 5 + b;
      const uint4* xgh[4];
      const uint4* xgl[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        xgh[nb] = xh4[nb] + 32 * g;
        if constexpr (HILO) xgl[nb] = xl4[nb] + 32 * g;
      }

      const uint4 v0 = sm_qs[my * 11 + 2 * b];
      const uint4 v1 = sm_qs[my * 11 + 2 * b + 1];
      const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const uint16_t dh = static_cast<uint16_t>((d_u32[g >> 1] >> (16 * (g & 1))) & 0xffffu);
      const float s0 = rv ? f16f(dh) : 0.f;

      uint32_t c[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) pf_bytes_h2(qw[k] ^ 0x80808080u, kPfH1152, c[2 * k], c[2 * k + 1]);

      const float fa = __shfl_sync(0xffffffffu, s0, srcA);
      const float fb = __shfl_sync(0xffffffffu, s0, srcB);

      PfAcc sub_acc[4], sbl_acc[4];
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        pf_acc_zero(sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_acc_zero(sbl_acc[nb]);
      }
#pragma unroll
      for (int st4 = 0; st4 < 2; ++st4) {
        const int k0 = 16 * st4;
        PfA8 a8_0, a8_1;
        pf_prep_a8(a8_0, c[k0 / 2], c[k0 / 2 + 1], c[k0 / 2 + 2], c[k0 / 2 + 3]);
        pf_prep_a8(a8_1, c[k0 / 2 + 4], c[k0 / 2 + 5], c[k0 / 2 + 6], c[k0 / 2 + 7]);
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
          const uint4 xh0 = __ldg(xgh[nb] + k0);
          const uint4 xh1 = __ldg(xgh[nb] + k0 + 8);
          pf_mma4_acc(sub_acc[nb], a8_0, a8_1, xh0, xh1);
          if constexpr (HILO) {
            const uint4 xl0 = __ldg(xgl[nb] + k0);
            const uint4 xl1 = __ldg(xgl[nb] + k0 + 8);
            PfAcc& dl = kPfSplitHiLo ? sbl_acc[nb] : sub_acc[nb];
            pf_mma4_acc(dl, a8_0, a8_1, xl0, xl1);
          }
        }
      }
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        float sub[8], sbl[8];
        pf_mma_unpack(sub, sub_acc[nb]);
        if constexpr (HILO && kPfSplitHiLo) pf_mma_unpack(sbl, sbl_acc[nb]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[nb][i] = fmaf((i & 2) ? fb : fa, (HILO && kPfSplitHiLo) ? sub[i] + sbl[i] : sub[i], acc[nb][i]);
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int nb = 0; nb < 4; ++nb)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int slot = 8 * nb + (lane & 2) + (i & 1) + 4 * (i >> 2);
      const int row = row0 + ((i & 2) ? rDb : rDa);
      if (slot >= ntok || row >= a.M) continue;
      const float v = acc[nb][i] * s_s[slot];
      const int orow = s_o[slot];
      a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
    }
}

// =================================================================================================
// 2. TP-4 GDN WY 32-row chunked TC recurrence (<4, 12, 2560>)
//    V4 variant splits V=128 into 4 slices of 32 cols -> dim3(12, ng, 4) = 48 CTAs on 80 SMs,
//    48,384 B SMEM <= 48 KB, 4x less V-work per CTA, bit-identical FP16 WY recurrence.
// =================================================================================================
static constexpr size_t kPfGch6V4Smem =
    (4096ull * 4 + 1024ull * 5) * sizeof(__half) + (32ull * 36 + 6ull * 32) * sizeof(float);  // 48,384 B

__global__ void __launch_bounds__(256, 1) pf_gdn_gch6_tpep_v4_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  constexpr int HK = 4, HV = 12, CC = 2560, S_ = 128, CH = 32, NW = 8, NTH = NW * 32;
  const PfGroup g = groups[blockIdx.y];
  if (g.n < gch_min || g.n <= 0) return;
  const int64_t T = g.n;
  const int v_off = static_cast<int>(blockIdx.z) * 32;

  extern __shared__ __align__(16) unsigned char sm[];
  __half* Kh = reinterpret_cast<__half*>(sm);           // [32][128]
  __half* Qh = Kh + 4096;                               // [32][128]
  __half* Wh = Qh + 4096;                               // [32][128]
  __half* Vh = Wh + 4096;                               // [32][32]; Uh aliases Vh
  __half* Udh = Vh + 1024;                              // [32][32]
  __half* S0h = Udh + 1024;                             // [128][32]
  float* Af = reinterpret_cast<float*>(S0h + 4096);     // [32][36]; Xpart aliases Af in phase 6
  __half* Tp = reinterpret_cast<__half*>(Af + 32 * 36); // [32][32]
  __half* Tpp = Tp + 1024;                              // [32][32]
  __half* Pm = Tpp + 1024;                              // [32][32]
  float* lg = reinterpret_cast<float*>(Pm + 1024);
  float* gam = lg + 32;
  float* dcv = gam + 32;
  float* bet = dcv + 32;
  float* bg = bet + 32;
  float* misc = bg + 32;
  __half* Uh = Vh;

  const int head = blockIdx.x, qh = head % HK;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;
  const int rb = w & 3;
  const int cb0 = 2 * (w >> 2);
  unsigned fl = 0;

  const RequestSlot rs = slots[g.req];
  float* S = p.gdn_state + ((static_cast<int64_t>(rs.state) * p.n_gdn + gl) * d.v_heads + head) * d.kd * d.vd;
  const float* h = conv_out + static_cast<int64_t>(g.first) * CC;
  const float* a_grp = a_in + static_cast<int64_t>(g.first) * HV;
  const float* b_grp = b_in + static_cast<int64_t>(g.first) * HV;
  float* oc = o_out + static_cast<int64_t>(g.first) * HV * S_;
  const float Ah = A[head], dtb = dt_bias[head];

  float Sa[2][8];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      const float2 x = *reinterpret_cast<const float2*>(S + d_i * S_ + v_off + vl);
      Sa[rr][e] = x.x;
      Sa[rr][e + 1] = x.y;
      *reinterpret_cast<__half2*>(S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(x.x, x.y, fl, 2u);
    }

  float4 pqk[8], pv;
  float pg = 0.0f, pb = 0.0f;
  auto fetch = [&](int64_t t0) {
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + NTH * u, part = idx >> 10, rem = idx & 1023, t = rem >> 5, d4 = rem & 31;
      pqk[u] = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + part * HK * S_ + qh * S_ + d4 * 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    {
      const int t = tid >> 3, v4 = tid & 7;
      pv = t < nt ? *reinterpret_cast<const float4*>(h + (t0 + t) * CC + 2 * HK * S_ + head * S_ + v_off + v4 * 4)
                  : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (w == 0) {
      if (lane < nt) {
        const float av = a_grp[(t0 + lane) * HV + head] + dtb;
        const float sp = av > 20.f ? av : log1pf(expf(av));
        pg = Ah * sp;
        pb = sigmoid_f(b_grp[(t0 + lane) * HV + head]);
      } else {
        pg = 0.0f;
        pb = 0.0f;
      }
    }
  };

  const int64_t nch = (T + CH - 1) / CH;
  if (nch > 0) fetch(0);
  for (int64_t c = 0; c < nch; ++c) {
    const int64_t t0 = c * CH;
    const int nt = static_cast<int>(T - t0 < CH ? T - t0 : CH);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + NTH * u, part = idx >> 10, rem = idx & 1023, t = rem >> 5, d4 = rem & 31;
      const float4 x = pqk[u];
      *reinterpret_cast<uint2*>((part ? Kh : Qh) + pf_gch6_a128(t, d4 * 4)) =
          make_uint2(pf_gch6_h2u(__floats2half2_rn(x.x, x.y)), pf_gch6_h2u(__floats2half2_rn(x.z, x.w)));
    }
    {
      const int t = tid >> 3, v4 = tid & 7;
      *reinterpret_cast<uint2*>(Vh + pf_gch6_a32(t, v4 * 4)) =
          make_uint2(pf_gch6_h2u(pf_gch6_cvt2(pv.x, pv.y, fl, 1u)), pf_gch6_h2u(pf_gch6_cvt2(pv.z, pv.w, fl, 1u)));
    }
    if (w == 0) {
      float x = pg;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
      }
      const float lgc = __shfl_sync(0xffffffffu, x, 31);
      const float gm = __expf(x);
      lg[lane] = x;
      gam[lane] = gm;
      dcv[lane] = __expf(lgc - x);
      bet[lane] = pb;
      bg[lane] = pb * gm;
      if (lane == 0) misc[0] = __expf(lgc);
    }
    __syncthreads();

    // ---- phase 3: K K^T (w<4), Q K^T + Oa = Q*S0[:, v_off..v_off+31] (w>=4)
    float Oa[8];
    {
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { acc[e] = 0.0f; Oa[e] = 0.0f; }
      if (w < 4) {
#pragma unroll 8
        for (int ks = 0; ks < S_ / 4; ++ks) {
          pf_gch6_mma_row_col(acc, pf_gch6_l128(Kh, rb * 8 + jj, ks * 4), pf_gch6_l128(Kh, qp * 8 + jj, ks * 4));
        }
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), j = qp * 8 + ccol + 4 * (e >> 2);
          const float li = lg[i];
          Af[i * 36 + j] = j < i ? bet[i] * __expf(li - lg[j]) * acc[e] : 0.0f;
          Af[i * 36 + j + 1] = j + 1 < i ? bet[i] * __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
        }
      } else {
#pragma unroll 8
        for (int ks = 0; ks < S_ / 4; ++ks) {
          const uint2 aq = pf_gch6_l128(Qh, rb * 8 + jj, ks * 4);
          pf_gch6_mma_row_col(acc, aq, pf_gch6_l128(Kh, qp * 8 + jj, ks * 4));
          pf_gch6_mma_row_row(Oa, aq, pf_gch6_l32(S0h, ks * 4 + l4, qp * 8 + 4 * hi));
        }
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), j = qp * 8 + ccol + 4 * (e >> 2);
          const float li = lg[i];
          const float p0 = j <= i ? __expf(li - lg[j]) * acc[e] : 0.0f;
          const float p1 = j + 1 <= i ? __expf(li - lg[j + 1]) * acc[e + 1] : 0.0f;
          *reinterpret_cast<__half2*>(Pm + pf_gch6_a32(i, j)) = __floats2half2_rn(p0, p1);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) Oa[e] *= gam[rb * 8 + crow + 2 * ((e >> 1) & 1)];
      }
    }
    __syncthreads();

    // ---- phase 4: T = (I + A)^-1 (warp 7)
    if (w == NW - 1) {
      float tc[CH];
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        float s0 = i == lane ? 1.0f : 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int j = 0; j < i; ++j) {
          const float a = Af[i * 36 + j];
          if ((j & 3) == 0) s0 = fmaf(-a, tc[j], s0);
          else if ((j & 3) == 1) s1 = fmaf(-a, tc[j], s1);
          else if ((j & 3) == 2) s2 = fmaf(-a, tc[j], s2);
          else s3 = fmaf(-a, tc[j], s3);
        }
        tc[i] = (s0 + s1) + (s2 + s3);
      }
      const float sbg = bg[lane], sb = bet[lane];
#pragma unroll
      for (int i = 0; i < CH; ++i) {
        Tp[pf_gch6_a32(i, lane)] = __float2half_rn(tc[i] * sbg);
        Tpp[pf_gch6_a32(i, lane)] = __float2half_rn(tc[i] * sb);
      }
    }
    __syncthreads();

    // ---- phase 5: prefetch next chunk; W (2 tiles/warp) -> Wh, U0 (w>=4, 1 tile)
    if (c + 1 < nch) fetch(t0 + CH);
    float Ua[8];
    {
      float Wa[2][8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { Ua[e] = 0.0f; Wa[0][e] = 0.0f; Wa[1][e] = 0.0f; }
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 at = pf_gch6_l32(Tp, rb * 8 + jj, ks * 4);
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          const int n0 = (cb0 + x) * 32 + qp * 8 + 4 * hi;
          pf_gch6_mma_row_row(Wa[x], at, pf_gch6_l128(Kh, ks * 4 + l4, n0));
        }
        if (w >= 4) {
          const uint2 au = pf_gch6_l32(Tpp, rb * 8 + jj, ks * 4);
          pf_gch6_mma_row_row(Ua, au, pf_gch6_l32(Vh, ks * 4 + l4, qp * 8 + 4 * hi));
        }
      }
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), d_i = (cb0 + x) * 32 + qp * 8 + ccol + 4 * (e >> 2);
          *reinterpret_cast<__half2*>(Wh + pf_gch6_a128(i, d_i)) = pf_gch6_cvt2(Wa[x][e], Wa[x][e + 1], fl, 8u);
        }
    }
    __syncthreads();

    // ---- phase 6: U = U0 - W S0 (split K=128 across w<4 and w>=4 using dead Af as Xpart)
    {
      float Xa[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) Xa[e] = 0.0f;
      const int ks0 = (w < 4) ? 0 : 16;
#pragma unroll 8
      for (int ks = ks0; ks < ks0 + 16; ++ks) {
        const uint2 a = pf_gch6_l128(Wh, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_row(Xa, a, pf_gch6_l32(S0h, ks * 4 + l4, qp * 8 + 4 * hi));
      }
      if (w < 4) {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = qp * 8 + ccol + 4 * (e >> 2);
          Af[i * 36 + vl] = Xa[e];
          Af[i * 36 + vl + 1] = Xa[e + 1];
        }
      }
      __syncthreads();
      if (w >= 4) {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int i = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = qp * 8 + ccol + 4 * (e >> 2);
          const float u0 = Ua[e] - (Af[i * 36 + vl] + Xa[e]);
          const float u1 = Ua[e + 1] - (Af[i * 36 + vl + 1] + Xa[e + 1]);
          *reinterpret_cast<__half2*>(Uh + pf_gch6_a32(i, vl)) = pf_gch6_cvt2(u0, u1, fl, 4u);
          const float dc = dcv[i];
          *reinterpret_cast<__half2*>(Udh + pf_gch6_a32(i, vl)) = pf_gch6_cvt2(u0 * dc, u1 * dc, fl, 4u);
        }
      }
    }
    __syncthreads();

    // ---- phase 7: O += P U (w>=4) -> output slice v_off..v_off+31
    if (w >= 4) {
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a = pf_gch6_l32(Pm, rb * 8 + jj, ks * 4);
        pf_gch6_mma_row_row(Oa, a, pf_gch6_l32(Uh, ks * 4 + l4, qp * 8 + 4 * hi));
      }
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = rb * 8 + crow + 2 * ((e >> 1) & 1), vl = qp * 8 + ccol + 4 * (e >> 2);
        if (t < nt) {
          if (!isfinite(Oa[e]) || !isfinite(Oa[e + 1])) fl |= 8u;
          *reinterpret_cast<float2*>(oc + ((t0 + t) * HV + head) * S_ + v_off + vl) = make_float2(Oa[e], Oa[e + 1]);
        }
      }
    }

    // ---- phase 8: S = gamma_C S + K^T Ud (all 8 warps, 16 rows x 32 cols per warp!)
    {
      const float gcv = misc[0];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int e = 0; e < 8; ++e) Sa[rr][e] *= gcv;
#pragma unroll
      for (int ks = 0; ks < CH / 4; ++ks) {
        const uint2 a0 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 4 * hi);
        const uint2 a1 = pf_gch6_l128(Kh, ks * 4 + l4, 16 * w + 8 + 4 * hi);
        const uint2 b = pf_gch6_l32(Udh, ks * 4 + l4, qp * 8 + 4 * hi);
        pf_gch6_mma_col_row(Sa[0], a0, b);
        pf_gch6_mma_col_row(Sa[1], a1, b);
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
          const int vl = 8 * qp + ccol + 4 * (e >> 2);
          *reinterpret_cast<__half2*>(S0h + pf_gch6_a32(d_i, vl)) = pf_gch6_cvt2(Sa[rr][e], Sa[rr][e + 1], fl, 2u);
        }
    }
    __syncthreads();
  }

#pragma unroll
  for (int rr = 0; rr < 2; ++rr)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int d_i = 16 * w + 8 * rr + crow + 2 * ((e >> 1) & 1);
      const int vl = 8 * qp + ccol + 4 * (e >> 2);
      if (!(fabsf(Sa[rr][e]) <= 65504.0f) || !(fabsf(Sa[rr][e + 1]) <= 65504.0f)) fl |= kPfFlagGdnOverflow;
      *reinterpret_cast<float2*>(S + d_i * S_ + v_off + vl) = make_float2(Sa[rr][e], Sa[rr][e + 1]);
    }
  if (fl && flag != nullptr) atomicOr(flag, kPfFlagGdnOverflow);
}

__global__ void __launch_bounds__(256, 1) pf_gdn_gch6_tpep_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  pf_gdn_gch6_impl<4, 12, 2560>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}

__global__ void __launch_bounds__(256, 1) pf_gdn_gch_compact_tpep_kernel(
    const PfGroup* groups, const RequestSlot* slots, Pools p, int gl,
    const float* conv_out, const float* a_in, const float* b_in,
    const float* A, const float* dt_bias, Dims d, float* o_out,
    int gch_min, unsigned* flag) {
  pf_gdn_gch_compact_impl<4, 12, 2560>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
}

// =================================================================================================
// 3. TP-4 QSA Tensor-Core Attention for G = 6 (q_heads = 6, kv_heads = 1, hd = 256)
//    All 8 warps active in BOTH Q*K^T (rb splits K-dim 32+32 -> part[8]) AND P*V (rb splits nt=0,1)!
//    Union { k, vt } shrinks SMEM from 48.6 KB -> 31.9 KB (28.8 KB in 1-limb) -> 3 CTAs/SM on V100!
// =================================================================================================
struct PfAttnSmemG6 {
  __half qh[6][kPfAttnQRow], ql[6][kPfAttnQRow];
  union {
    __half k[kPfAttnCh][kPfAttnKRow];
    __half vt[kPfAttnHd][34];  // 34 halves = 68 B (17 4-byte banks, odd -> minimizes STS.32 bank conflicts)
  } kv;
  float part[8][6][kPfAttnCh + 4];
  float s[8][kPfAttnCh + 4];
  float qmax[8], alpha[8], lsum[8], mrow[8];
};

template <vx::KvMode KM = vx::KvMode::F16, bool HILO = true>
__global__ void __launch_bounds__(256, HILO ? 2 : 3) pf_qsa_attn_tc_g6_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
    Pools p, int ql, const float* q, const float* qg, const int32_t* sel,
    const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  static_assert(KM == vx::KvMode::F16 || KM == vx::KvMode::Int8, "pf_qsa_attn_tc_g6_kernel supports F16 and Int8");
  constexpr int G = 6, HD = kPfAttnHd, CH = kPfAttnCh;
  extern __shared__ __align__(16) unsigned char pf_attn_raw[];
  PfAttnSmemG6& S = *reinterpret_cast<PfAttnSmemG6*>(pf_attn_raw);
  const int r = blockIdx.x, j = blockIdx.y;
  if (r >= hdr->n_rows) return;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int g = warp & 3, rb = warp >> 2;
  const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
  const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;
  const int h0 = j * G;
  const RequestSlot rs = slots[rows[r].req];
  const int n = n_sel[r];
  const int32_t* tok = sel + static_cast<int64_t>(r) * sel_stride;
  const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;

  uint4 pk[4], pv[4];
  const int sg = lane >> 3, sl = lane & 7;
  auto load = [&](int c0) {
    const int c = warp * 4 + sg, ci = c0 + c;
#pragma unroll
    for (int u = 0; u < 4; ++u) pk[u] = make_uint4(0u, 0u, 0u, 0u), pv[u] = make_uint4(0u, 0u, 0u, 0u);
    if (ci < n) {
      const int ti = tok[ci];
      const int page_id = page_of(bt[ti / d.page]);
      const int64_t row_off = static_cast<int64_t>(page_id * d.page + ti % d.page) * sstep + sl * 8;
      if constexpr (KvTypes<KM>::is_int8) {
        const int64_t e0 = base_off + row_off;
#pragma unroll
        for (int u = 0; u < 4; ++u)
          pk[u] = kvq8_half8(p.k_as<const int8_t>(), p.k_scale, e0 + 64 * u),
          pv[u] = kvq8_half8(p.v_as<const int8_t>(), p.v_scale, e0 + 64 * u);
      } else {
        const uint4* kp = reinterpret_cast<const uint4*>(p.k_as<const __half>() + base_off + row_off);
        const uint4* vp = reinterpret_cast<const uint4*>(p.v_as<const __half>() + base_off + row_off);
#pragma unroll
        for (int u = 0; u < 4; ++u) pk[u] = __ldg(kp + 8 * u), pv[u] = __ldg(vp + 8 * u);
      }
    }
  };
  auto store_k = [&]() {
    const int c = warp * 4 + sg;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint2* kd = reinterpret_cast<uint2*>(&S.kv.k[c][u * 64 + sl * 8]);
      kd[0] = make_uint2(pk[u].x, pk[u].y), kd[1] = make_uint2(pk[u].z, pk[u].w);
    }
  };
  auto store_v = [&]() {
    const int odd = sg & 1;
    const int c_col = warp * 4 + (sg & ~1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t w4[4] = {pv[u].x, pv[u].y, pv[u].z, pv[u].w};
      const int d0 = u * 64 + sl * 8;
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        const uint32_t mine = odd ? (w4[q4] >> 16) : (w4[q4] & 0xffffu);
        const uint32_t send = odd ? (w4[q4] & 0xffffu) : (w4[q4] >> 16);
        const uint32_t got = __shfl_xor_sync(0xffffffffu, send, 8);
        const uint32_t packed = odd ? ((mine << 16) | got) : ((got << 16) | mine);
        *reinterpret_cast<uint32_t*>(&S.kv.vt[d0 + 2 * q4 + odd][c_col]) = packed;
      }
    }
  };
  if (n > 0) load(0);

  const float* qr = q + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h0) * HD;
  float qm = 0.f;
  for (int i = t; i < G * HD; i += 256) qm = fmaxf(qm, fabsf(qr[i]));
  qm = warp_max_pos_f32(qm);
  if (lane == 0) S.qmax[warp] = qm;
  __syncthreads();
  qm = S.qmax[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) qm = fmaxf(qm, S.qmax[w]);
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  int qe = 0, shift = 0;
  if (qm > 0.f && isfinite(qm)) {
    frexpf(qm, &qe);
    shift = min(100, max(-114, 14 - qe));
  }
  const float qup = ldexpf(1.f, shift), qdown = ldexpf(scale_log2, -shift);
  for (int i = t; i < G * HD; i += 256) {
    const int h = i / HD, dd = i % HD;
    const float x = qr[static_cast<int64_t>(h) * HD + dd] * qup;
    const __half hi = __float2half_rn(x);
    S.qh[h][dd] = hi;
    if constexpr (HILO) S.ql[h][dd] = __float2half_rn(x - __half2float(hi));
  }
  if (t < 8) S.mrow[t] = -INFINITY, S.lsum[t] = 0.f;

  // Each warp (g, rb) owns ONE output dim tile nt = rb (half the registers, 2x warp utilization!)
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;

  for (int c0 = 0; c0 < n; c0 += CH) {
    const int nh = min(CH, n - c0);
    __syncthreads();
    store_k();
    __syncthreads();
    {
      // All 8 warps compute Q*K^T: warp (g, rb) handles 32 K-dims [g*64 + rb*32, +32)
      PfAcc acch, accl;
      pf_acc_zero(acch);
      if constexpr (HILO) pf_acc_zero(accl);
      const int cb = 4 * jj + qp;
      const int d_base = g * 64 + rb * 32;
#pragma unroll
      for (int ks2 = 0; ks2 < 4; ++ks2) {
        const int d0 = d_base + ks2 * 8;
        const uint2 kb0 = *reinterpret_cast<const uint2*>(&S.kv.k[cb][d0]);
        const uint2 kb1 = *reinterpret_cast<const uint2*>(&S.kv.k[cb][d0 + 4]);
        const uint4 ah = (jj < G) ? *reinterpret_cast<const uint4*>(&S.qh[jj][d0]) : make_uint4(0u, 0u, 0u, 0u);
        pf_mma_k8_acc(acch, ah.x, ah.y, ah.z, ah.w, kb0.x, kb0.y, kb1.x, kb1.y);
        if constexpr (HILO) {
          const uint4 al = (jj < G) ? *reinterpret_cast<const uint4*>(&S.ql[jj][d0]) : make_uint4(0u, 0u, 0u, 0u);
          pf_mma_k8_acc(accl, al.x, al.y, al.z, al.w, kb0.x, kb0.y, kb1.x, kb1.y);
        }
      }
      float th[8], tl[8];
      pf_mma_unpack(th, acch);
      if constexpr (HILO) pf_mma_unpack(tl, accl);
      const int pslot = g * 2 + rb;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = crow + 2 * ((i >> 1) & 1);
        const int cell = 4 * (ccol + 4 * (i >> 2) + (i & 1)) + qp;
        if (row < G) S.part[pslot][row][cell] = HILO ? (th[i] + tl[i]) : th[i];
      }
    }
    __syncthreads();
    store_v();
    if (c0 + CH < n) load(c0 + CH);
    if (t < 64) {
      const int rr = t >> 3, sub = t & 7;
      const int rr_safe = rr < G ? rr : 0;
      float x[4], mx = -INFINITY;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = sub * 4 + e;
        const float p0 = S.part[0][rr_safe][c] + S.part[1][rr_safe][c];
        const float p1 = S.part[2][rr_safe][c] + S.part[3][rr_safe][c];
        const float p2 = S.part[4][rr_safe][c] + S.part[5][rr_safe][c];
        const float p3 = S.part[6][rr_safe][c] + S.part[7][rr_safe][c];
        const float s4 = ((p0 + p1) + p2) + p3;
        x[e] = (rr < G && c < nh) ? s4 * qdown : -INFINITY;
        mx = fmaxf(mx, x[e]);
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_old = S.mrow[rr], m_new = fmaxf(m_old, mx);
      float sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float v = (rr < G && x[e] != -INFINITY) ? exp2f(x[e] - m_new) : 0.f;
        S.s[rr][sub * 4 + e] = v;
        sum += v;
      }
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      __syncwarp();
      if (sub == 0) {
        const float a = (rr < G && m_old != -INFINITY) ? exp2f(m_old - m_new) : 0.f;
        S.alpha[rr] = a;
        S.lsum[rr] = fmaf(S.lsum[rr], a, sum);
        S.mrow[rr] = m_new;
      }
    }
    __syncthreads();
    {
      // All 8 warps compute P*V: warp (g, rb) owns dim tile nt = rb (32 dims)
      PfAcc acc_vh, acc_vl;
      pf_acc_zero(acc_vh);
      if constexpr (HILO) pf_acc_zero(acc_vl);
      const int dd = g * 64 + 32 * rb + 8 * qp + jj;
#pragma unroll
      for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
        const int c0k = ks2 * 8;
        const float4 pp0 = *reinterpret_cast<const float4*>(&S.s[jj][c0k]);
        const float4 pp1 = *reinterpret_cast<const float4*>(&S.s[jj][c0k + 4]);
        const float p0 = pp0.x * 16384.f, p1 = pp0.y * 16384.f, p2 = pp0.z * 16384.f, p3 = pp0.w * 16384.f;
        const float p4 = pp1.x * 16384.f, p5 = pp1.y * 16384.f, p6 = pp1.z * 16384.f, p7 = pp1.w * 16384.f;
        const uint32_t ah0 = pf_h2(p0, p1), ah1 = pf_h2(p2, p3), ah2 = pf_h2(p4, p5), ah3 = pf_h2(p6, p7);
        const uint32_t* vr = reinterpret_cast<const uint32_t*>(&S.kv.vt[dd][c0k]);
        const uint32_t b0 = vr[0], b1 = vr[1], b2 = vr[2], b3 = vr[3];
        pf_mma_k8_acc(acc_vh, ah0, ah1, ah2, ah3, b0, b1, b2, b3);
        if constexpr (HILO) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ah0));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&ah1));
          const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&ah2));
          const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&ah3));
          const uint32_t al0 = pf_h2(p0 - f01.x, p1 - f01.y), al1 = pf_h2(p2 - f23.x, p3 - f23.y);
          const uint32_t al2 = pf_h2(p4 - f45.x, p5 - f45.y), al3 = pf_h2(p6 - f67.x, p7 - f67.y);
          pf_mma_k8_acc(acc_vl, al0, al1, al2, al3, b0, b1, b2, b3);
        }
      }
      const float a0 = S.alpha[crow], a1 = S.alpha[crow + 2];
      float vh[8], vl[8];
      pf_mma_unpack(vh, acc_vh);
      if constexpr (HILO) pf_mma_unpack(vl, acc_vl);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        acc[i] = fmaf(acc[i], (i & 2) ? a1 : a0, (HILO ? (vh[i] + vl[i]) : vh[i]) * (1.f / 16384.f));
    }
  }
  __syncthreads();
#pragma unroll
  for (int hrow = 0; hrow < 2; ++hrow) {
    const int row = crow + 2 * hrow;
    if (row >= G) continue;
    const float l = S.lsum[row];
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int h = h0 + row;
    const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int i = hh * 4 + hrow * 2;
      const int dd = g * 64 + 32 * rb + 8 * qp + ccol + 4 * hh;
      out[dd] = acc[i] * inv * sigmoid_f(gate[dd]);
      out[dd + 1] = acc[i + 1] * inv * sigmoid_f(gate[dd + 1]);
    }
  }
}

// Wave 1A: BM=4 Flash-QSA Tensor-Core Attention for G = 6 (4 consecutive same-req rows -> 24 Q heads = 3 full 8x8 MMA tiles!)
// - 4x fewer KV HBM reads in dense-causal path (zero sel[] reads), ~3.5x fewer in sparse path via streaming 4-way union merge.
// - Pre-converts P*16384 to FP16 in SMEM once during softmax (8x fewer FP32->FP16 conversions in P*V).
// - Both 1-limb (38.8 KB) and 2-limb (47.7 KB) fit <= 48 KB -> 2 CTAs/SM on V100 96 KB SMEM, 0 register spills!
struct PfAttnSmemG6Bm4F16 {
  __half qh[24][kPfAttnQRow];             // 12,672 B
  union {
    __half k[kPfAttnCh][kPfAttnKRow];     // 16,640 B
    __half vt[kPfAttnHd][kPfAttnVRow];    // 17,408 B
  } kv;
  float part[2][3][8][kPfAttnCh];         // 6,144 B (wk=0..1, qt=0..2, row=0..7, cell=0..31)
  __half sh[24][kPfAttnCh + 8];           // 1,920 B (80 B stride -> bank-conflict-free uint4 LDS)
  float qmax[8], qdown[4];                // 48 B
  float alpha[24], lsum[24], mrow[24];    // 288 B
  int32_t u_tok[2][kPfAttnCh];            // 256 B
  uint8_t u_mask[2][kPfAttnCh];           // 64 B
  int32_t u_nh[2];                        // 8 B
  int32_t cur_idx[4];                     // 16 B
};
static_assert(sizeof(PfAttnSmemG6Bm4F16) <= 49152, "PfAttnSmemG6Bm4F16 must fit <= 48 KB for 2 CTAs/SM on V100");

struct PfAttnSmemG6Bm4HiLo {
  __half qh[24][kPfAttnQRow];             // 12,672 B
  __half ql[24][kPfAttnQRow];             // 12,672 B
  union {
    struct {
      __half k[kPfAttnCh][kPfAttnKRow];   // 16,640 B
      float part[3][8][kPfAttnCh];        // 3,072 B
    } qk;
    __half vt[kPfAttnHd][kPfAttnVRow];    // 17,408 B
  } kv;
  __half sh[24][kPfAttnCh];               // 1,536 B
  __half sl[24][kPfAttnCh];               // 1,536 B
  float qmax[8], qdown[4];                // 48 B
  float alpha[24], lsum[24], mrow[24];    // 288 B
  int32_t u_tok[2][kPfAttnCh];            // 256 B
  uint8_t u_mask[2][kPfAttnCh];           // 64 B
  int32_t u_nh[2];                        // 8 B
  int32_t cur_idx[4];                     // 16 B
};
static_assert(sizeof(PfAttnSmemG6Bm4HiLo) <= 49152, "PfAttnSmemG6Bm4HiLo must fit <= 48 KB for 2 CTAs/SM on V100");

template <vx::KvMode KM = vx::KvMode::F16, bool HILO = false>
__global__ void __launch_bounds__(256, 2) pf_qsa_attn_tc_g6_bm4_kernel(
    const WindowHeader* hdr, const Row* rows, const RequestSlot* slots,
    Pools p, int ql, const float* q, const float* qg, const int32_t* sel,
    const int32_t* n_sel, int sel_stride, Dims d, float* att) {
  static_assert(KM == vx::KvMode::F16 || KM == vx::KvMode::Int8, "pf_qsa_attn_tc_g6_bm4_kernel supports F16 and Int8");
  constexpr int BM = 4, G = 6, HD = kPfAttnHd, CH = kPfAttnCh;
  using SmemT = typename std::conditional<HILO, PfAttnSmemG6Bm4HiLo, PfAttnSmemG6Bm4F16>::type;
  extern __shared__ __align__(16) unsigned char pf_attn_raw[];
  SmemT& S = *reinterpret_cast<SmemT*>(pf_attn_raw);

  const int n_rows = hdr->n_rows;
  const int r0 = static_cast<int>(blockIdx.x) * BM;
  const int j = static_cast<int>(blockIdx.y);
  if (r0 >= n_rows) return;
  const int bm = min(BM, n_rows - r0);

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int g = warp & 3, rb = warp >> 2;
  const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
  const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;
  const int h0 = j * G;
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;

  int req_m[BM], pos_m[BM], n_row[BM];
  const int32_t* tok_ptr[BM];
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < bm) {
      req_m[m] = rows[r0 + m].req;
      pos_m[m] = rows[r0 + m].pos;
      n_row[m] = n_sel[r0 + m];
      tok_ptr[m] = sel + static_cast<int64_t>(r0 + m) * sel_stride;
    } else {
      req_m[m] = req_m[0];
      pos_m[m] = -1;
      n_row[m] = 0;
      tok_ptr[m] = sel;
    }
  }
  bool same_req = true;
#pragma unroll
  for (int m = 1; m < BM; ++m) if (m < bm && req_m[m] != req_m[0]) same_req = false;

  // Per-row Q magnitude scan (2 warps = 64 threads per row m = warp >> 1)
  {
    const int wm = warp >> 1;
    const int t64 = ((warp & 1) << 5) | lane;
    float qm = 0.f;
    if (wm < bm) {
      const float* qr = q + static_cast<int64_t>(r0 + wm) * d.q_heads * HD + static_cast<int64_t>(h0) * HD;
      for (int i = t64; i < G * HD; i += 64) qm = fmaxf(qm, fabsf(qr[i]));
    }
    qm = warp_max_pos_f32(qm);
    if (lane == 0) S.qmax[warp] = qm;
  }
  __syncthreads();

  // Scale & convert Q[0..bm-1] into S.qh (and S.ql if HILO), matching 1-row per-row dynamic range bit-for-bit
  {
    const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
    const int wm = warp >> 1;
    const int t64 = ((warp & 1) << 5) | lane;
    float qup = 1.f, qdown = scale_log2;
    if (wm < bm) {
      const float qm = fmaxf(S.qmax[2 * wm], S.qmax[2 * wm + 1]);
      int qe = 0, shift = 0;
      if (qm > 0.f && isfinite(qm)) {
        frexpf(qm, &qe);
        shift = min(100, max(-114, 14 - qe));
      }
      qup = ldexpf(1.f, shift);
      qdown = ldexpf(scale_log2, -shift);
    }
    if (t64 == 0) S.qdown[wm] = qdown;
    const float* qr = (wm < bm) ? (q + static_cast<int64_t>(r0 + wm) * d.q_heads * HD + static_cast<int64_t>(h0) * HD) : nullptr;
    for (int i = t64; i < G * HD; i += 64) {
      const int h = i / HD, dd = i % HD;
      const int u = wm * G + h;
      const float x = (wm < bm) ? qr[i] * qup : 0.f;
      const __half hi = __float2half_rn(x);
      S.qh[u][dd] = hi;
      if constexpr (HILO) S.ql[u][dd] = __float2half_rn(x - __half2float(hi));
    }
  }
  if (t < 24) {
    S.mrow[t] = -INFINITY;
    S.lsum[t] = 0.f;
    S.alpha[t] = 0.f;
  }

  float acc[3][8];
#pragma unroll
  for (int qt = 0; qt < 3; ++qt)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[qt][i] = 0.f;

  uint4 pk[4], pv[4];
  const int sg = lane >> 3, sl = lane & 7;

  auto store_k = [&]() {
    const int c = warp * 4 + sg;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint2* kd;
      if constexpr (HILO) kd = reinterpret_cast<uint2*>(&S.kv.qk.k[c][u * 64 + sl * 8]);
      else kd = reinterpret_cast<uint2*>(&S.kv.k[c][u * 64 + sl * 8]);
      kd[0] = make_uint2(pk[u].x, pk[u].y);
      kd[1] = make_uint2(pk[u].z, pk[u].w);
    }
  };
  auto store_v = [&]() {
    const int odd = sg & 1;
    const int c_col = warp * 4 + (sg & ~1);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t w4[4] = {pv[u].x, pv[u].y, pv[u].z, pv[u].w};
      const int d0 = u * 64 + sl * 8;
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        const uint32_t mine = odd ? (w4[q4] >> 16) : (w4[q4] & 0xffffu);
        const uint32_t send = odd ? (w4[q4] & 0xffffu) : (w4[q4] >> 16);
        const uint32_t got = __shfl_xor_sync(0xffffffffu, send, 8);
        const uint32_t packed = odd ? ((mine << 16) | got) : ((got << 16) | mine);
        *reinterpret_cast<uint32_t*>(&S.kv.vt[d0 + 2 * q4 + odd][c_col]) = packed;
      }
    }
  };

  // Process contiguous same-req slice [m_lo, m_hi) (1 pass for all SelBlocks; defensive loop if mixed reqs)
  for (int m_lo = 0; m_lo < bm; ) {
    const int m_hi = same_req ? bm : (m_lo + 1);
    const RequestSlot rs = slots[req_m[m_lo]];
    const int32_t* bt = p.block_table + rs.kv_table + ql * d.max_pages;

    bool is_dense = true;
    int n_max_dense = 0;
    for (int m = m_lo; m < m_hi; ++m) {
      if (n_row[m] != pos_m[m] + 1) is_dense = false;
      if (n_row[m] > n_max_dense) n_max_dense = n_row[m];
    }

    auto load_kv_token = [&](int ti, bool valid) {
#pragma unroll
      for (int u = 0; u < 4; ++u) pk[u] = make_uint4(0u, 0u, 0u, 0u), pv[u] = make_uint4(0u, 0u, 0u, 0u);
      if (valid) {
        const int page_id = page_of(bt[ti / d.page]);
        const int64_t row_off = static_cast<int64_t>(page_id * d.page + ti % d.page) * sstep + sl * 8;
        if constexpr (KvTypes<KM>::is_int8) {
          const int64_t e0 = base_off + row_off;
#pragma unroll
          for (int u = 0; u < 4; ++u)
            pk[u] = kvq8_half8(p.k_as<const int8_t>(), p.k_scale, e0 + 64 * u),
            pv[u] = kvq8_half8(p.v_as<const int8_t>(), p.v_scale, e0 + 64 * u);
        } else {
          const uint4* kp = reinterpret_cast<const uint4*>(p.k_as<const __half>() + base_off + row_off);
          const uint4* vp = reinterpret_cast<const uint4*>(p.v_as<const __half>() + base_off + row_off);
#pragma unroll
          for (int u = 0; u < 4; ++u) pk[u] = __ldg(kp + 8 * u), pv[u] = __ldg(vp + 8 * u);
        }
      }
    };

    auto produce_union_chunk = [&](int buf_idx) {
      int i0 = S.cur_idx[0], i1 = S.cur_idx[1], i2 = S.cur_idx[2], i3 = S.cur_idx[3];
      const int e0 = (0 >= m_lo && 0 < m_hi) ? n_row[0] : 0;
      const int e1 = (1 >= m_lo && 1 < m_hi) ? n_row[1] : 0;
      const int e2 = (2 >= m_lo && 2 < m_hi) ? n_row[2] : 0;
      const int e3 = (3 >= m_lo && 3 < m_hi) ? n_row[3] : 0;
      int nh = 0;
#pragma unroll 1
      for (; nh < CH; ++nh) {
        const int v0 = (i0 < e0) ? tok_ptr[0][i0] : 0x7fffffff;
        const int v1 = (i1 < e1) ? tok_ptr[1][i1] : 0x7fffffff;
        const int v2 = (i2 < e2) ? tok_ptr[2][i2] : 0x7fffffff;
        const int v3 = (i3 < e3) ? tok_ptr[3][i3] : 0x7fffffff;
        const int mn = min(min(v0, v1), min(v2, v3));
        if (mn == 0x7fffffff) break;
        uint8_t mask = 0u;
        if (v0 == mn) { mask |= 1u; ++i0; }
        if (v1 == mn) { mask |= 2u; ++i1; }
        if (v2 == mn) { mask |= 4u; ++i2; }
        if (v3 == mn) { mask |= 8u; ++i3; }
        S.u_tok[buf_idx][nh] = mn;
        S.u_mask[buf_idx][nh] = mask;
      }
      S.cur_idx[0] = i0; S.cur_idx[1] = i1; S.cur_idx[2] = i2; S.cur_idx[3] = i3;
      S.u_nh[buf_idx] = nh;
    };

    if (!is_dense) {
      if (t == 0) {
        S.cur_idx[0] = 0; S.cur_idx[1] = 0; S.cur_idx[2] = 0; S.cur_idx[3] = 0;
        produce_union_chunk(0);
      }
      __syncthreads();
      const int nh0 = S.u_nh[0];
      if (nh0 > 0) {
        const int c = warp * 4 + sg;
        load_kv_token(c < nh0 ? S.u_tok[0][c] : 0, c < nh0);
      }
    } else {
      if (n_max_dense > 0) {
        const int c = warp * 4 + sg;
        load_kv_token(c, c < n_max_dense);
      }
    }

    int cur = 0;
    int c0_dense = 0;
    for (;;) {
      const int nh = is_dense ? min(CH, n_max_dense - c0_dense) : S.u_nh[cur];
      if (nh <= 0) break;

      __syncthreads();
      store_k();
      __syncthreads();

      // Q * K^T: 6 warps = 3 Q-tiles (qt=0..2) x 2 K-halves (wk=0..1, 128 dims each)
      if constexpr (!HILO) {
        if (warp < 6) {
          const int qt = warp >> 1;
          const int wk = warp & 1;
          const int d_base = wk * 128;
          const int cb = 4 * jj + qp;
          PfAcc acch;
          pf_acc_zero(acch);
#pragma unroll
          for (int ks2 = 0; ks2 < 16; ++ks2) {
            const int d0 = d_base + ks2 * 8;
            const uint2 kb0 = *reinterpret_cast<const uint2*>(&S.kv.k[cb][d0]);
            const uint2 kb1 = *reinterpret_cast<const uint2*>(&S.kv.k[cb][d0 + 4]);
            const uint4 ah = *reinterpret_cast<const uint4*>(&S.qh[qt * 8 + jj][d0]);
            pf_mma_k8_acc(acch, ah.x, ah.y, ah.z, ah.w, kb0.x, kb0.y, kb1.x, kb1.y);
          }
          float th[8];
          pf_mma_unpack(th, acch);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int row = crow + 2 * ((i >> 1) & 1);
            const int cell = 4 * (ccol + 4 * (i >> 2) + (i & 1)) + qp;
            S.part[wk][qt][row][cell] = th[i];
          }
        }
        __syncthreads();
        // S.kv.k is now dead -> store_v() + 24-row softmax + next union-chunk merge run together before 1 sync!
        store_v();
        if (!is_dense && t == 192) produce_union_chunk(cur ^ 1);
        if (t < 192) {
          const int u = t >> 3, sub = t & 7;
          const int qt = u >> 3, rq = u & 7;
          const int m = u / G;
          const bool m_act = (m >= m_lo && m < m_hi);
          const float qd = S.qdown[m];
          const int pm = pos_m[m];
          float x[4], mx = -INFINITY;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int c = sub * 4 + e;
            const bool act = m_act && (c < nh) && (is_dense ? (c0_dense + c <= pm) : ((S.u_mask[cur][c] & (1u << m)) != 0u));
            const float sv = S.part[0][qt][rq][c] + S.part[1][qt][rq][c];
            x[e] = act ? sv * qd : -INFINITY;
            mx = fmaxf(mx, x[e]);
          }
#pragma unroll
          for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const float m_old = S.mrow[u], m_new = fmaxf(m_old, mx);
          float sum = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float v = (x[e] != -INFINITY) ? exp2f(x[e] - m_new) : 0.f;
            S.sh[u][sub * 4 + e] = __float2half_rn(v * 16384.f);
            sum += v;
          }
#pragma unroll
          for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
          __syncwarp();
          if (sub == 0) {
            const float a = !m_act ? 1.f : ((m_old != -INFINITY) ? exp2f(m_old - m_new) : 0.f);
            S.alpha[u] = a;
            if (m_act) {
              S.lsum[u] = fmaf(S.lsum[u], a, sum);
              S.mrow[u] = m_new;
            }
          }
        }
        __syncthreads();
      } else {
        // HILO=true: S.kv.qk.part[3][8][32] shares union with vt -> wk=0 writes, sync, wk=1 adds, sync, softmax, sync, store_v, sync
        float th[8], tl[8];
        if (warp < 6) {
          const int qt = warp >> 1;
          const int wk = warp & 1;
          const int d_base = wk * 128;
          const int cb = 4 * jj + qp;
          PfAcc acch, accl;
          pf_acc_zero(acch);
          pf_acc_zero(accl);
#pragma unroll
          for (int ks2 = 0; ks2 < 16; ++ks2) {
            const int d0 = d_base + ks2 * 8;
            const uint2 kb0 = *reinterpret_cast<const uint2*>(&S.kv.qk.k[cb][d0]);
            const uint2 kb1 = *reinterpret_cast<const uint2*>(&S.kv.qk.k[cb][d0 + 4]);
            const uint4 ah = *reinterpret_cast<const uint4*>(&S.qh[qt * 8 + jj][d0]);
            const uint4 al = *reinterpret_cast<const uint4*>(&S.ql[qt * 8 + jj][d0]);
            pf_mma_k8_acc(acch, ah.x, ah.y, ah.z, ah.w, kb0.x, kb0.y, kb1.x, kb1.y);
            pf_mma_k8_acc(accl, al.x, al.y, al.z, al.w, kb0.x, kb0.y, kb1.x, kb1.y);
          }
          pf_mma_unpack(th, acch);
          pf_mma_unpack(tl, accl);
          if (wk == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int row = crow + 2 * ((i >> 1) & 1);
              const int cell = 4 * (ccol + 4 * (i >> 2) + (i & 1)) + qp;
              S.kv.qk.part[qt][row][cell] = th[i] + tl[i];
            }
          }
        }
        __syncthreads();
        if (warp < 6 && (warp & 1) == 1) {
          const int qt = warp >> 1;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int row = crow + 2 * ((i >> 1) & 1);
            const int cell = 4 * (ccol + 4 * (i >> 2) + (i & 1)) + qp;
            S.kv.qk.part[qt][row][cell] += th[i] + tl[i];
          }
        }
        __syncthreads();
        if (!is_dense && t == 192) produce_union_chunk(cur ^ 1);
        if (t < 192) {
          const int u = t >> 3, sub = t & 7;
          const int qt = u >> 3, rq = u & 7;
          const int m = u / G;
          const bool m_act = (m >= m_lo && m < m_hi);
          const float qd = S.qdown[m];
          const int pm = pos_m[m];
          float x[4], mx = -INFINITY;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int c = sub * 4 + e;
            const bool act = m_act && (c < nh) && (is_dense ? (c0_dense + c <= pm) : ((S.u_mask[cur][c] & (1u << m)) != 0u));
            const float sv = S.kv.qk.part[qt][rq][c];
            x[e] = act ? sv * qd : -INFINITY;
            mx = fmaxf(mx, x[e]);
          }
#pragma unroll
          for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          const float m_old = S.mrow[u], m_new = fmaxf(m_old, mx);
          float sum = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float v = (x[e] != -INFINITY) ? exp2f(x[e] - m_new) : 0.f;
            const float pv14 = v * 16384.f;
            const __half ph = __float2half_rn(pv14);
            S.sh[u][sub * 4 + e] = ph;
            S.sl[u][sub * 4 + e] = __float2half_rn(pv14 - __half2float(ph));
            sum += v;
          }
#pragma unroll
          for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
          __syncwarp();
          if (sub == 0) {
            const float a = !m_act ? 1.f : ((m_old != -INFINITY) ? exp2f(m_old - m_new) : 0.f);
            S.alpha[u] = a;
            if (m_act) {
              S.lsum[u] = fmaf(S.lsum[u], a, sum);
              S.mrow[u] = m_new;
            }
          }
        }
        __syncthreads();
        store_v();
        __syncthreads();
      }

      // Prefetch next chunk K & V into registers -> overlaps completely with P*V Tensor Core MMA!
      if (is_dense) {
        const int next_c0 = c0_dense + CH;
        if (next_c0 < n_max_dense) {
          const int c = warp * 4 + sg;
          load_kv_token(next_c0 + c, next_c0 + c < n_max_dense);
        }
      } else {
        const int next_nh = S.u_nh[cur ^ 1];
        if (next_nh > 0) {
          const int c = warp * 4 + sg;
          load_kv_token(c < next_nh ? S.u_tok[cur ^ 1][c] : 0, c < next_nh);
        }
      }

      // P * V: ALL 8 warps active (3 Q-tiles x 32 dims/warp)
      const int dd = g * 64 + 32 * rb + 8 * qp + jj;
#pragma unroll
      for (int qt = 0; qt < 3; ++qt) {
        PfAcc acc_vh, acc_vl;
        pf_acc_zero(acc_vh);
        if constexpr (HILO) pf_acc_zero(acc_vl);
#pragma unroll
        for (int ks2 = 0; ks2 < CH / 8; ++ks2) {
          const int c0k = ks2 * 8;
          const uint4 ah = *reinterpret_cast<const uint4*>(&S.sh[qt * 8 + jj][c0k]);
          const uint32_t* vr = reinterpret_cast<const uint32_t*>(&S.kv.vt[dd][c0k]);
          const uint32_t b0 = vr[0], b1 = vr[1], b2 = vr[2], b3 = vr[3];
          pf_mma_k8_acc(acc_vh, ah.x, ah.y, ah.z, ah.w, b0, b1, b2, b3);
          if constexpr (HILO) {
            const uint4 al = *reinterpret_cast<const uint4*>(&S.sl[qt * 8 + jj][c0k]);
            pf_mma_k8_acc(acc_vl, al.x, al.y, al.z, al.w, b0, b1, b2, b3);
          }
        }
        const float a0 = S.alpha[qt * 8 + crow], a1 = S.alpha[qt * 8 + crow + 2];
        float vh[8], vl[8];
        pf_mma_unpack(vh, acc_vh);
        if constexpr (HILO) pf_mma_unpack(vl, acc_vl);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[qt][i] = fmaf(acc[qt][i], (i & 2) ? a1 : a0, (HILO ? (vh[i] + vl[i]) : vh[i]) * (1.f / 16384.f));
      }

      if (is_dense) c0_dense += CH;
      else cur ^= 1;
    }
    m_lo = m_hi;
  }

  __syncthreads();
#pragma unroll
  for (int qt = 0; qt < 3; ++qt) {
#pragma unroll
    for (int hrow = 0; hrow < 2; ++hrow) {
      const int u = qt * 8 + crow + 2 * hrow;
      const int m = u / G;
      if (m >= bm) continue;
      const int h = h0 + (u - m * G);
      const int r = r0 + m;
      const float l = S.lsum[u];
      const float inv = l > 0.f ? 1.f / l : 0.f;
      const float* gate = qg + static_cast<int64_t>(r) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
      float* out = att + static_cast<int64_t>(r) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int i = hh * 4 + hrow * 2;
        const int dd = g * 64 + 32 * rb + 8 * qp + ccol + 4 * hh;
        out[dd] = acc[qt][i] * inv * sigmoid_f(gate[dd]);
        out[dd + 1] = acc[qt][i + 1] * inv * sigmoid_f(gate[dd + 1]);
      }
    }
  }
}

// =================================================================================================
// 4. 3-Way Bucketed EP-filtered MoE Routing Plan + Vectorized Dynamic silu_mul & prep_x
//    Buckets inside tiles[0 .. n_tiles[0]):
//      Bucket 0 (1..8   tok, NB=1): [0,          n_tiles[2])
//      Bucket 1 (9..16  tok, NB=2): [n_tiles[2], n_tiles[3])
//      Bucket 2 (17..32 tok, NB=4): [n_tiles[3], n_tiles[0])
//      n_tiles[1] = npos, n_tiles[4] = kPfTpBucketMagic ('TPEP')
// =================================================================================================
__global__ void pf_tpep_moe_hist_kernel(const int32_t* chosen, int n_cells, int ep_lo, int ep_hi, int32_t* cnt) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_cells) return;
  const int e = chosen[c];
  if (e >= ep_lo && e < ep_hi) atomicAdd(cnt + (e - ep_lo), 1);
}

__global__ void __launch_bounds__(512) pf_tpep_moe_plan_kernel(
    int32_t* cnt, const uint64_t* eptr, int32_t* off, int32_t* fill,
    PfTile* tiles, int32_t* n_tiles, unsigned long long* route, int ep_lo, int n_local,
    unsigned int* flags, int32_t* order) {
  __shared__ int ws_c[16], ws_t0[16], ws_t1[16], ws_t2[16];
  __shared__ int s_tot0, s_tot1;
  const int le = threadIdx.x, lane = le & 31, w = le >> 5;
  const int nw = blockDim.x >> 5;
  const int c = le < n_local ? cnt[le] : 0;
  const int c8 = (c + 7) & ~7;
  const int n_full = c / kPfTok;
  const int rem = c - n_full * kPfTok;
  const int t0 = (rem >= 1 && rem <= 8) ? 1 : 0;
  const int t1 = (rem >= 9 && rem <= 16) ? 1 : 0;
  const int t2 = n_full + ((rem >= 17) ? 1 : 0);

  int ic = c8, i0 = t0, i1 = t1, i2 = t2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int yc = __shfl_up_sync(0xffffffffu, ic, o);
    const int y0 = __shfl_up_sync(0xffffffffu, i0, o);
    const int y1 = __shfl_up_sync(0xffffffffu, i1, o);
    const int y2 = __shfl_up_sync(0xffffffffu, i2, o);
    if (lane >= o) ic += yc, i0 += y0, i1 += y1, i2 += y2;
  }
  if (lane == 31) ws_c[w] = ic, ws_t0[w] = i0, ws_t1[w] = i1, ws_t2[w] = i2;
  __syncthreads();

  int bc = 0, b0 = 0, b1 = 0, b2 = 0;
  for (int k = 0; k < w; ++k) bc += ws_c[k], b0 += ws_t0[k], b1 += ws_t1[k], b2 += ws_t2[k];
  if (le == blockDim.x - 1) {
    const int tot0 = b0 + i0;
    const int tot1 = b1 + i1;
    const int tot2 = b2 + i2;
    s_tot0 = tot2;
    s_tot1 = tot1;
    n_tiles[0] = tot0 + tot1 + tot2;
    n_tiles[1] = bc + ic;
    n_tiles[2] = tot2;         // end of large (17..32)
    n_tiles[3] = tot2 + tot1;  // end of medium (9..16)
    n_tiles[4] = kPfTpBucketMagic;
  }
  __syncthreads();

  // LPT (Longest-Processing-Time first) order: large (17..32) first, medium (9..16), small (1..8) last
  const int oc = bc + ic - c8;
  const int o2 = b2 + i2 - t2;
  const int o1 = s_tot0 + b1 + i1 - t1;
  const int o0 = s_tot0 + s_tot1 + b0 + i0 - t0;

  if (le < n_local) {
    off[le] = oc;
    fill[le] = 0;
    if (c > 0) {
      const int ge = ep_lo + le;
      const uint64_t wp = eptr[ge];
      if (wp == 0) atomicOr(flags, 2u);
      for (int t = 0; t < n_full; ++t) tiles[o2 + t] = PfTile{wp, oc + kPfTok * t, kPfTok};
      if (rem > 0) {
        const PfTile rtile{wp, oc + kPfTok * n_full, rem};
        if (rem <= 8) tiles[o0] = rtile;
        else if (rem <= 16) tiles[o1] = rtile;
        else tiles[o2 + n_full] = rtile;
      }
      route[ge] += static_cast<unsigned long long>(c);
      for (int i = c; i < c8; ++i) order[oc + i] = -1;
    }
    cnt[le] = 0;
  }
  (void)nw;
}

__global__ void __launch_bounds__(512) pf_tpep_moe_plan_t64_kernel(
    int32_t* cnt, const uint64_t* eptr, int32_t* off, int32_t* fill,
    PfTile* tiles, int32_t* n_tiles, unsigned long long* route, int ep_lo, int n_local,
    unsigned int* flags, int32_t* order) {
  constexpr int kTok64 = 64;
  __shared__ int ws_c[16], ws_t0[16], ws_t1[16], ws_t2[16];
  __shared__ int s_tot0, s_tot1;
  const int le = threadIdx.x, lane = le & 31, w = le >> 5;
  const int c = le < n_local ? cnt[le] : 0;
  const int c8 = (c + 7) & ~7;
  const int n_full = c / kTok64;
  const int rem = c - n_full * kTok64;
  const int t0 = (rem >= 1 && rem <= 16) ? 1 : 0;
  const int t1 = (rem >= 17 && rem <= 32) ? 1 : 0;
  const int t2 = n_full + ((rem >= 33) ? 1 : 0);

  int ic = c8, i0 = t0, i1 = t1, i2 = t2;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int yc = __shfl_up_sync(0xffffffffu, ic, o);
    const int y0 = __shfl_up_sync(0xffffffffu, i0, o);
    const int y1 = __shfl_up_sync(0xffffffffu, i1, o);
    const int y2 = __shfl_up_sync(0xffffffffu, i2, o);
    if (lane >= o) ic += yc, i0 += y0, i1 += y1, i2 += y2;
  }
  if (lane == 31) ws_c[w] = ic, ws_t0[w] = i0, ws_t1[w] = i1, ws_t2[w] = i2;
  __syncthreads();

  int bc = 0, b0 = 0, b1 = 0, b2 = 0;
  for (int k = 0; k < w; ++k) bc += ws_c[k], b0 += ws_t0[k], b1 += ws_t1[k], b2 += ws_t2[k];
  if (le == blockDim.x - 1) {
    const int tot0 = b0 + i0;
    const int tot1 = b1 + i1;
    const int tot2 = b2 + i2;
    s_tot0 = tot2;
    s_tot1 = tot1;
    n_tiles[0] = tot0 + tot1 + tot2;
    n_tiles[1] = bc + ic;
    n_tiles[2] = tot2;         // end of large (33..64)
    n_tiles[3] = tot2 + tot1;  // end of medium (17..32)
    n_tiles[4] = kPfTpBucketMagic;
  }
  __syncthreads();

  // LPT order: large (33..64) first, medium (17..32), small (1..16) last
  const int oc = bc + ic - c8;
  const int o2 = b2 + i2 - t2;
  const int o1 = s_tot0 + b1 + i1 - t1;
  const int o0 = s_tot0 + s_tot1 + b0 + i0 - t0;

  if (le < n_local) {
    off[le] = oc;
    fill[le] = 0;
    if (c > 0) {
      const int ge = ep_lo + le;
      const uint64_t wp = eptr[ge];
      if (wp == 0) atomicOr(flags, 2u);
      for (int t = 0; t < n_full; ++t) tiles[o2 + t] = PfTile{wp, oc + kTok64 * t, kTok64};
      if (rem > 0) {
        const PfTile rtile{wp, oc + kTok64 * n_full, rem};
        if (rem <= 16) tiles[o0] = rtile;
        else if (rem <= 32) tiles[o1] = rtile;
        else tiles[o2 + n_full] = rtile;
      }
      route[ge] += static_cast<unsigned long long>(c);
      for (int i = c; i < c8; ++i) order[oc + i] = -1;
    }
    cnt[le] = 0;
  }
}

__global__ void pf_tpep_split_t64_to_t32_kernel(
    const PfTile* src, const int32_t* n_src, PfTile* dst, int32_t* n_dst, int cap) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int n = n_src[0];
  int out = 0;
  for (int i = 0; i < n; ++i) {
    const PfTile tl = src[i];
    if (tl.n <= 32) {
      if (out < cap) dst[out++] = tl;
    } else {
      if (out < cap) dst[out++] = PfTile{tl.w, tl.first, 32};
      if (out < cap) dst[out++] = PfTile{tl.w, tl.first + 32, tl.n - 32};
    }
  }
  n_dst[0] = out;
  n_dst[1] = n_src[1];
}

__global__ void pf_tpep_moe_scatter_kernel(const int32_t* chosen, int n_cells, int ep_lo, int ep_hi,
                                           const int32_t* off, int32_t* fill, int32_t* order) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_cells) return;
  const int e = chosen[c];
  if (e >= ep_lo && e < ep_hi) {
    const int le = e - ep_lo;
    order[off[le] + atomicAdd(fill + le, 1)] = c;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_silu_mul_dyn_f4_kernel(
    const float* g, const float* u, int ff4, float* h, const int32_t* n_tiles, const int32_t* order) {
  const int npos = n_tiles[1];
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (i4 >= ff4) return;
  const float4* g4 = reinterpret_cast<const float4*>(g);
  const float4* u4 = reinterpret_cast<const float4*>(u);
  float4* h4 = reinterpret_cast<float4*>(h);
  for (int r = blockIdx.y; r < npos; r += gridDim.y) {
    if (order && order[r] < 0) continue;
    const int64_t k = static_cast<int64_t>(r) * ff4 + i4;
    const float4 gv = g4[k], uv = u4[k];
    h4[k] = make_float4(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w);
  }
}

__global__ void __launch_bounds__(256) pf_tpep_silu_mul_dyn_kernel(
    const float* g, const float* u, int ff, float* h, const int32_t* n_tiles, const int32_t* order) {
  const int npos = n_tiles[1];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ff) return;
  for (int r = blockIdx.y; r < npos; r += gridDim.y) {
    if (order && order[r] < 0) continue;
    const int64_t k = static_cast<int64_t>(r) * ff + i;
    h[k] = silu_f(g[k]) * u[k];
  }
}

__global__ void __launch_bounds__(128) pf_tpep_prep_x_dyn_kernel(
    const float* x, int K, const int32_t* n_tiles, const int32_t* order,
    __half* xh, __half* xl, float* xs, float* xsum) {
  __shared__ float sh[4];
  const int t = blockIdx.x;
  if (t >= n_tiles[1]) return;
  if (order && order[t] < 0) {
    if (threadIdx.x == 0) xs[t] = 0.f;
    return;
  }
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* row = x + static_cast<int64_t>(t) * K;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int K4 = K >> 2;
  float mx = 0.f;
  for (int i = tid; i < K4; i += 128) {
    const float4 v = row4[i];
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) sh[warp] = mx;
  __syncthreads();
  if (tid < 4) mx = sh[tid];
  if (warp == 0) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (lane == 0) sh[0] = mx;
  }
  __syncthreads();
  mx = sh[0];
  int e = 0;
  float sc = 1.f, inv = 1.f;
  if (mx > 0.f && isfinite(mx)) {
    frexpf(mx, &e);
    const int shf = max(-110, min(110, 14 - e));
    inv = ldexpf(1.f, shf);
    sc = ldexpf(1.f, -shf);
  }
  if (tid == 0) xs[t] = sc;
  const int64_t row_base = static_cast<int64_t>(t & ~7) * K + static_cast<int64_t>(t & 7) * 8;
  for (int g = warp; g < K / 32; g += 4) {
    const int k = g * 32 + lane;
    const float v = row[k] * inv;
    const __half h = __float2half_rn(v);
    const int64_t at = row_base + static_cast<int64_t>(k >> 3) * 64 + (k & 7);
    xh[at] = h;
    if (xl) xl[at] = pf_flush(v - __half2float(h));
    float s = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) xsum[static_cast<int64_t>(t) * (K / 32) + g] = s;
  }
}

// =================================================================================================
// 5. Zero-incast Parallel-Load NVLink P2P AllReduce (Direct-Pull & 1-peer/CTA Full-Mesh RS+AG)
// =================================================================================================
__global__ void __launch_bounds__(32) pf_tpep_barrier_kernel(PfTpEpView view, int slot, uint64_t seq) {
  const int tid = threadIdx.x;
  const int rank = view.rank, world = view.world;
  const bool host = view.host_mode != 0;
  __threadfence_system();
  __syncwarp();
  if (host) {
    if (tid == 0) {
      uint64_t* pf = view.peer_flag[rank] + (static_cast<size_t>(slot) * world + rank) * kPfTpFlagStride64;
      pf_tp_st_vol64(pf, seq);
    }
  } else if (tid < world && tid != rank) {
    uint64_t* pf = view.peer_flag[tid] + (static_cast<size_t>(slot) * world + rank) * kPfTpFlagStride64;
    pf_tp_st_vol64(pf, seq);
  }
  if (tid < world && tid != rank) {
    const uint64_t* mf = view.peer_flag[rank] + (static_cast<size_t>(slot) * world + tid) * kPfTpFlagStride64;
    const unsigned long long t_end = pf_tp_gtime() + kPfTpWaitNs;
    uint32_t spins = 0;
    while (pf_tp_ld_acq_sys64(mf) != seq) {
      if (host) pf_tp_sleep(64);
      else if ((spins & 127u) == 127u) pf_tp_sleep(32);
      if ((++spins & 1023u) == 0 && pf_tp_gtime() > t_end) {
        if (view.local_timeout) atomicExch(view.local_timeout, 1ull);
        break;
      }
    }
  }
  __syncwarp();
}

__global__ void __launch_bounds__(128) pf_tpep_pull_inject_kernel(
    PfTpEpView view, int slot, int n, const float* inj, float* hyper) {
  const int r = blockIdx.y;
  const int h4 = view.H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || idx4 >= h4) return;
  const size_t off4 = static_cast<size_t>(r) * h4 + idx4;
  float4 acc;
  if (view.world == 4) {
    // Issue rotated loads simultaneously (zero NVLink incast), sum in exact 0..3 order
    const int r0 = view.rank;
    const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
    float4 v[4];
    v[r0] = view.host_mode ? pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + off4)
                           : *(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + off4);
    v[p1] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p1][slot]) + off4);
    v[p2] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p2][slot]) + off4);
    v[p3] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p3][slot]) + off4);
    acc.x = ((v[0].x + v[1].x) + v[2].x) + v[3].x;
    acc.y = ((v[0].y + v[1].y) + v[2].y) + v[3].y;
    acc.z = ((v[0].z + v[1].z) + v[2].z) + v[3].z;
    acc.w = ((v[0].w + v[1].w) + v[2].w) + v[3].w;
  } else {
    acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < view.world; ++p) {
      const float4* src = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + off4;
      const float4 v = (p == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  float4* hyp4 = reinterpret_cast<float4*>(hyper + static_cast<size_t>(r) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj[static_cast<size_t>(r) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_rs_kernel(PfTpEpView view, int slot, int n) {
  const int r = blockIdx.y;
  const int h4 = view.H >> 2;
  const int slice4 = h4 / view.world;
  const int local4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || local4 >= slice4) return;
  const int idx4 = view.rank * slice4 + local4;
  const size_t src_off4 = static_cast<size_t>(r) * h4 + idx4;
  float4 acc;
  if (view.world == 4) {
    const int r0 = view.rank;
    const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
    float4 v[4];
    v[r0] = view.host_mode ? pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + src_off4)
                           : *(reinterpret_cast<const float4*>(view.peer_ybuf[r0][slot]) + src_off4);
    v[p1] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p1][slot]) + src_off4);
    v[p2] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p2][slot]) + src_off4);
    v[p3] = pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_ybuf[p3][slot]) + src_off4);
    acc.x = ((v[0].x + v[1].x) + v[2].x) + v[3].x;
    acc.y = ((v[0].y + v[1].y) + v[2].y) + v[3].y;
    acc.z = ((v[0].z + v[1].z) + v[2].z) + v[3].z;
    acc.w = ((v[0].w + v[1].w) + v[2].w) + v[3].w;
  } else {
    acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < view.world; ++p) {
      const float4* src = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + src_off4;
      const float4 v = (p == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  float4* dst = reinterpret_cast<float4*>(view.peer_rbuf[view.rank][slot]) + static_cast<size_t>(r) * slice4 + local4;
  *dst = acc;
}

// 1-peer-per-CTA AG+inject: blockIdx.x selects peer owner directly (zero warp divergence across peers)
__global__ void __launch_bounds__(160) pf_tpep_ag_inject_1peer_kernel(
    PfTpEpView view, int slot, int n, const float* inj, float* hyper) {
  const int r = blockIdx.y;
  const int owner = blockIdx.x;
  const int h4 = view.H >> 2;
  const int slice4 = h4 / view.world;
  const int local4 = threadIdx.x;
  if (r >= n || owner >= view.world || local4 >= slice4) return;
  const int idx4 = owner * slice4 + local4;
  const float4* src = reinterpret_cast<const float4*>(view.peer_rbuf[owner][slot]) + static_cast<size_t>(r) * slice4 + local4;
  const float4 acc = (owner == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
  float4* hyp4 = reinterpret_cast<float4*>(hyper + static_cast<size_t>(r) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj[static_cast<size_t>(r) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(128) pf_tpep_ag_inject_kernel(
    PfTpEpView view, int slot, int n, const float* inj, float* hyper) {
  const int r = blockIdx.y;
  const int h4 = view.H >> 2;
  const int slice4 = h4 / view.world;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || idx4 >= h4) return;
  const int owner = idx4 / slice4;
  const int local4 = idx4 - owner * slice4;
  const float4* src = reinterpret_cast<const float4*>(view.peer_rbuf[owner][slot]) + static_cast<size_t>(r) * slice4 + local4;
  const float4 acc = (owner == view.rank && !view.host_mode) ? *src : pf_tp_ld_cv4(src);
  float4* hyp4 = reinterpret_cast<float4*>(hyper + static_cast<size_t>(r) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj[static_cast<size_t>(r) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_moe_prep_ybuf_f4_kernel(
    unsigned long long* yfx, const float* sg, const float* shared, int add_shared, int h4, int n, float* ybuf) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const int64_t k4 = static_cast<int64_t>(r) * h4 + i4;
  ulonglong2* yfx2 = reinterpret_cast<ulonglong2*>(yfx) + 2 * k4;
  const ulonglong2 f01 = yfx2[0], f23 = yfx2[1];
  yfx2[0] = make_ulonglong2(0ull, 0ull);
  yfx2[1] = make_ulonglong2(0ull, 0ull);
  constexpr float kScale = 1.4551915228366852e-11f;  // 2^-36
  float4 y = make_float4(
      __ll2float_rn(static_cast<long long>(f01.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f01.y)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.y)) * kScale);
  if (add_shared) {
    const float g = sg[r];
    const float4 sh = reinterpret_cast<const float4*>(shared)[k4];
    y.x = fmaf(g, sh.x, y.x);
    y.y = fmaf(g, sh.y, y.y);
    y.z = fmaf(g, sh.z, y.z);
    y.w = fmaf(g, sh.w, y.w);
  }
  reinterpret_cast<float4*>(ybuf)[k4] = y;
}

__global__ void __launch_bounds__(256) pf_tpep_push_logits_kernel(
    PfTpEpView view, int n, const float* logits_local) {
  const int nrows4 = view.tp_head_nrows >> 2;
  const int vocab4 = view.vocab_full >> 2;
  const int off4 = view.tp_head_off >> 2;
  const size_t total4 = static_cast<size_t>(n) * nrows4;
  const float4* src4 = reinterpret_cast<const float4*>(logits_local);
  float4* dst4 = reinterpret_cast<float4*>(view.term_logits);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / nrows4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * nrows4);
    dst4[static_cast<size_t>(r) * vocab4 + off4 + c4] = src4[idx];
  }
}

__global__ void __launch_bounds__(32) pf_tpep_signal_logits_kernel(PfTpEpView view, int lslot, uint64_t seq) {
  if (threadIdx.x != 0) return;
  __threadfence_system();
  uint64_t* pf = view.term_logits_flag + (static_cast<size_t>(lslot) * view.world + view.rank) * kPfTpFlagStride64;
  pf_tp_st_vol64(pf, seq);
}

__global__ void __launch_bounds__(32) pf_tpep_wait_logits_kernel(PfTpEpView view, int lslot, uint64_t seq) {
  const int tid = threadIdx.x;
  const int world = view.world;
  if (tid < world - 1) {
    const uint64_t* mf = view.term_logits_flag + (static_cast<size_t>(lslot) * world + tid) * kPfTpFlagStride64;
    const unsigned long long t_end = pf_tp_gtime() + kPfTpWaitNs;
    uint32_t spins = 0;
    while (pf_tp_ld_acq_sys64(mf) != seq) {
      if (view.host_mode) pf_tp_sleep(64);
      else if ((spins & 127u) == 127u) pf_tp_sleep(32);
      if ((++spins & 1023u) == 0 && pf_tp_gtime() > t_end) {
        if (view.local_timeout) atomicExch(view.local_timeout, 1ull);
        break;
      }
    }
  }
  __syncwarp();
}

// =================================================================================================
// 6. Sequence-Parallel HC Mix, AllGather, ReduceScatter+Inject, and End-of-Pass Hyper AllGather
// =================================================================================================
template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_hc_mix_sp_kernel(
    const float* __restrict__ mw, const float* __restrict__ normed, int H, int HC, int n_loc,
    float* __restrict__ wire_out, float* __restrict__ fp32_loc_out) {
  const int r = blockIdx.y;
  const int h4 = H >> 2;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_loc || i4 >= h4) return;
  const int hch4 = HC * h4;
  const float4* mw4 = reinterpret_cast<const float4*>(mw) + static_cast<size_t>(r) * hch4;
  const float4* nm4 = reinterpret_cast<const float4*>(normed) + static_cast<size_t>(r) * hch4;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int sc = 0; sc < HC; ++sc) {
    const float4 m = mw4[static_cast<size_t>(sc) * h4 + i4];
    const float4 x = nm4[static_cast<size_t>(sc) * h4 + i4];
    acc.x += sigmoid_f(m.x) * x.x;
    acc.y += sigmoid_f(m.y) * x.y;
    acc.z += sigmoid_f(m.z) * x.z;
    acc.w += sigmoid_f(m.w) * x.w;
  }
  const float inv_hc = 1.f / static_cast<float>(HC);
  acc.x *= inv_hc; acc.y *= inv_hc; acc.z *= inv_hc; acc.w *= inv_hc;
  const size_t o4 = static_cast<size_t>(r) * h4 + i4;
  if (fp32_loc_out) reinterpret_cast<float4*>(fp32_loc_out)[o4] = acc;
  if constexpr (FP16_WIRE) {
    const __half2 h0 = __floats2half2_rn(acc.x, acc.y);
    const __half2 h1 = __floats2half2_rn(acc.z, acc.w);
    reinterpret_cast<uint2*>(wire_out)[o4] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  } else {
    reinterpret_cast<float4*>(wire_out)[o4] = acc;
  }
}

template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_ag_mixed_kernel(
    PfTpEpView view, int slot, int n, float* __restrict__ mixed,
    __half* __restrict__ x_hi_out, __half* __restrict__ x_lo_out) {
  const int h4 = view.H >> 2;
  const int peer_idx = static_cast<int>(blockIdx.x) % view.world;
  const int tile_x = static_cast<int>(blockIdx.x) / view.world;
  const int lr = blockIdx.y;
  const int p = (view.rank + peer_idx) % view.world;
  int p_lo = 0, p_n = 0;
  pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
  if (lr >= p_n) return;
  if constexpr (FP16_WIRE) {
    const int h8 = view.H >> 3;
    const int idx8 = tile_x * blockDim.x + threadIdx.x;
    if (idx8 >= h8) return;
    const size_t src8 = static_cast<size_t>(lr) * h8 + idx8;
    const size_t dst8 = static_cast<size_t>(p_lo + lr) * h8 + idx8;
    const float4* sp = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + src8;
    const float4 fv = (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv4(sp);
    const uint32_t u0 = __float_as_uint(fv.x), u1 = __float_as_uint(fv.y);
    const uint32_t u2 = __float_as_uint(fv.z), u3 = __float_as_uint(fv.w);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
    float4* m4 = reinterpret_cast<float4*>(mixed) + 2 * dst8;
    m4[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    m4[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    if (x_hi_out) reinterpret_cast<float4*>(x_hi_out)[dst8] = fv;
  } else {
    const int idx4 = tile_x * blockDim.x + threadIdx.x;
    if (idx4 >= h4) return;
    const size_t src4 = static_cast<size_t>(lr) * h4 + idx4;
    const size_t dst4 = static_cast<size_t>(p_lo + lr) * h4 + idx4;
    const float4* sp = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + src4;
    const float4 v = (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv4(sp);
    reinterpret_cast<float4*>(mixed)[dst4] = v;
    if (x_hi_out) {
      const __half2 h0 = __floats2half2_rn(v.x, v.y);
      const __half2 h1 = __floats2half2_rn(v.z, v.w);
      reinterpret_cast<uint2*>(x_hi_out)[dst4] =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      if (x_lo_out) {
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(v.x - f0.x, v.y - f0.y);
        const __half2 l1 = __floats2half2_rn(v.z - f1.x, v.w - f1.y);
        reinterpret_cast<uint2*>(x_lo_out)[dst4] =
            make_uint2(*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1));
      }
    }
  }
}

__global__ void __launch_bounds__(32) pf_tpep_ag_ffn_meta_kernel(
    PfTpEpView view, int slot, int n, int k_keep,
    int32_t* __restrict__ chosen, float* __restrict__ wts, float* __restrict__ sg) {
  const int p = (view.rank + static_cast<int>(blockIdx.x)) % view.world;
  const int lr = blockIdx.y;
  int p_lo = 0, p_n = 0;
  pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
  if (lr >= p_n) return;
  const size_t rstride = static_cast<size_t>((p_n * k_keep + 31) & ~31);
  const uint32_t* p_ch = reinterpret_cast<const uint32_t*>(view.peer_rbuf[p][slot]);
  const uint32_t* p_wt = reinterpret_cast<const uint32_t*>(view.peer_rbuf[p][slot] + rstride);
  const uint32_t* p_sg = reinterpret_cast<const uint32_t*>(view.peer_rbuf[p][slot] + 2 * rstride);
  const int tid = threadIdx.x;
  if (tid < k_keep) {
    const size_t sidx = static_cast<size_t>(lr) * k_keep + tid;
    const size_t didx = static_cast<size_t>(p_lo + lr) * k_keep + tid;
    const uint32_t ch = (p == view.rank && !view.host_mode) ? p_ch[sidx] : pf_tp_ld_cv_u32(p_ch + sidx);
    const uint32_t wt = (p == view.rank && !view.host_mode) ? p_wt[sidx] : pf_tp_ld_cv_u32(p_wt + sidx);
    chosen[didx] = static_cast<int32_t>(ch);
    wts[didx] = __uint_as_float(wt);
  }
  if (tid == 0) {
    const uint32_t sgv = (p == view.rank && !view.host_mode) ? p_sg[lr] : pf_tp_ld_cv_u32(p_sg + lr);
    sg[p_lo + lr] = __uint_as_float(sgv);
  }
}

template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_rs_inject_kernel(
    PfTpEpView view, int slot, int n, int r_lo, int n_loc,
    const float* __restrict__ inj_loc, float* __restrict__ hy) {
  const int lr = blockIdx.y;
  if (lr >= n_loc) return;
  const int h4 = view.H >> 2;
  const int gr = r_lo + lr;
  if constexpr (FP16_WIRE) {
    const int h8 = view.H >> 3;
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= h8) return;
    const size_t off8 = static_cast<size_t>(gr) * h8 + idx8;
    auto load_peer8 = [&](int p, float4& lo, float4& hi) {
      const float4* sp = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + off8;
      const float4 fv = (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv4(sp);
      const uint32_t u0 = __float_as_uint(fv.x), u1 = __float_as_uint(fv.y);
      const uint32_t u2 = __float_as_uint(fv.z), u3 = __float_as_uint(fv.w);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u1));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u2));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u3));
      lo = make_float4(f0.x, f0.y, f1.x, f1.y);
      hi = make_float4(f2.x, f2.y, f3.x, f3.y);
    };
    float4 acc0, acc1;
    if (view.world == 4) {
      const int r0 = view.rank;
      const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
      float4 a[4], b[4];
      load_peer8(r0, a[r0], b[r0]);
      load_peer8(p1, a[p1], b[p1]);
      load_peer8(p2, a[p2], b[p2]);
      load_peer8(p3, a[p3], b[p3]);
      acc0.x = ((a[0].x + a[1].x) + a[2].x) + a[3].x;
      acc0.y = ((a[0].y + a[1].y) + a[2].y) + a[3].y;
      acc0.z = ((a[0].z + a[1].z) + a[2].z) + a[3].z;
      acc0.w = ((a[0].w + a[1].w) + a[2].w) + a[3].w;
      acc1.x = ((b[0].x + b[1].x) + b[2].x) + b[3].x;
      acc1.y = ((b[0].y + b[1].y) + b[2].y) + b[3].y;
      acc1.z = ((b[0].z + b[1].z) + b[2].z) + b[3].z;
      acc1.w = ((b[0].w + b[1].w) + b[2].w) + b[3].w;
    } else {
      acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
      acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int p = 0; p < view.world; ++p) {
        float4 va, vb;
        load_peer8(p, va, vb);
        acc0.x += va.x; acc0.y += va.y; acc0.z += va.z; acc0.w += va.w;
        acc1.x += vb.x; acc1.y += vb.y; acc1.z += vb.z; acc1.w += vb.w;
      }
    }
    float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * view.HC * view.H);
    const int idx4 = idx8 * 2;
    for (int sc = 0; sc < view.HC; ++sc) {
      const float g = inj_loc[static_cast<size_t>(lr) * view.HC + sc];
      float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
      float4 hv0 = hp[0], hv1 = hp[1];
      hv0.x = fmaf(acc0.x, g, hv0.x); hv0.y = fmaf(acc0.y, g, hv0.y);
      hv0.z = fmaf(acc0.z, g, hv0.z); hv0.w = fmaf(acc0.w, g, hv0.w);
      hv1.x = fmaf(acc1.x, g, hv1.x); hv1.y = fmaf(acc1.y, g, hv1.y);
      hv1.z = fmaf(acc1.z, g, hv1.z); hv1.w = fmaf(acc1.w, g, hv1.w);
      hp[0] = hv0; hp[1] = hv1;
    }
    return;
  }
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx4 >= h4) return;
  const size_t off4 = static_cast<size_t>(gr) * h4 + idx4;
  float4 acc;
  auto load_peer = [&](int p) -> float4 {
    const float4* sp = reinterpret_cast<const float4*>(view.peer_ybuf[p][slot]) + off4;
    return (p == view.rank && !view.host_mode) ? *sp : pf_tp_ld_cv4(sp);
  };
  if (view.world == 4) {
    const int r0 = view.rank;
    const int p1 = (r0 + 1) & 3, p2 = (r0 + 2) & 3, p3 = (r0 + 3) & 3;
    float4 v[4];
    v[r0] = load_peer(r0);
    v[p1] = load_peer(p1);
    v[p2] = load_peer(p2);
    v[p3] = load_peer(p3);
    acc.x = ((v[0].x + v[1].x) + v[2].x) + v[3].x;
    acc.y = ((v[0].y + v[1].y) + v[2].y) + v[3].y;
    acc.z = ((v[0].z + v[1].z) + v[2].z) + v[3].z;
    acc.w = ((v[0].w + v[1].w) + v[2].w) + v[3].w;
  } else {
    acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < view.world; ++p) {
      const float4 v = load_peer(p);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
  }
  float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * view.HC * view.H);
  for (int sc = 0; sc < view.HC; ++sc) {
    const float g = inj_loc[static_cast<size_t>(lr) * view.HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

__global__ void __launch_bounds__(160) pf_tpep_moe_prep_ybuf_f16_kernel(
    unsigned long long* yfx, const float* sg, const float* shared, int add_shared, int h4, int n, float* ybuf) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const int64_t k4 = static_cast<int64_t>(r) * h4 + i4;
  ulonglong2* yfx2 = reinterpret_cast<ulonglong2*>(yfx) + 2 * k4;
  const ulonglong2 f01 = yfx2[0], f23 = yfx2[1];
  yfx2[0] = make_ulonglong2(0ull, 0ull);
  yfx2[1] = make_ulonglong2(0ull, 0ull);
  constexpr float kScale = 1.4551915228366852e-11f;  // 2^-36
  float4 y = make_float4(
      __ll2float_rn(static_cast<long long>(f01.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f01.y)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.x)) * kScale,
      __ll2float_rn(static_cast<long long>(f23.y)) * kScale);
  if (add_shared) {
    const float g = sg[r];
    const float4 sh = reinterpret_cast<const float4*>(shared)[k4];
    y.x = fmaf(g, sh.x, y.x);
    y.y = fmaf(g, sh.y, y.y);
    y.z = fmaf(g, sh.z, y.z);
    y.w = fmaf(g, sh.w, y.w);
  }
  const __half2 h0 = __floats2half2_rn(y.x, y.y);
  const __half2 h1 = __floats2half2_rn(y.z, y.w);
  reinterpret_cast<uint2*>(ybuf)[k4] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <bool FP16_WIRE>
__global__ void __launch_bounds__(160) pf_tpep_pack_ybuf_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int h4, int n) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const size_t k4 = static_cast<size_t>(r) * h4 + i4;
  const float4 v = reinterpret_cast<const float4*>(src)[k4];
  if constexpr (FP16_WIRE) {
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[k4] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  } else {
    reinterpret_cast<float4*>(dst)[k4] = v;
  }
}

__global__ void __launch_bounds__(256) pf_tpep_pull_logits_kernel(
    PfTpEpView view, int n, float* __restrict__ logits_local) {
  const int off4 = view.tp_head_off >> 2;
  const int vocab4 = view.vocab_full >> 2;
  const size_t total4 = static_cast<size_t>(n) * static_cast<size_t>(off4);
  const float4* src4 = reinterpret_cast<const float4*>(view.term_logits);
  float4* dst4 = reinterpret_cast<float4*>(logits_local);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total4;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(idx / off4);
    const int c4 = static_cast<int>(idx - static_cast<size_t>(r) * off4);
    const size_t pos4 = static_cast<size_t>(r) * vocab4 + c4;
    dst4[pos4] = pf_tp_ld_cv4(src4 + pos4);
  }
}

__global__ void __launch_bounds__(160) pf_tpep_unpack_f16_to_mixed_kernel(
    const uint2* __restrict__ src_f16, int h4, int n, float* __restrict__ mixed, __half* __restrict__ x_hi_out) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  const size_t k4 = static_cast<size_t>(r) * h4 + i4;
  const uint2 hv = src_f16[k4];
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
  reinterpret_cast<float4*>(mixed)[k4] = make_float4(f0.x, f0.y, f1.x, f1.y);
  if (x_hi_out) reinterpret_cast<uint2*>(x_hi_out)[k4] = hv;
}

__global__ void __launch_bounds__(160) pf_tpep_unpack_f16_remote_kernel(
    const uint2* __restrict__ src_f16, int h4, int n, int skip_lo, int skip_hi, float* __restrict__ mixed) {
  const int r = blockIdx.y;
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n || i4 >= h4) return;
  if (r >= skip_lo && r < skip_hi) return;
  const size_t k4 = static_cast<size_t>(r) * h4 + i4;
  const uint2 hv = src_f16[k4];
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
  reinterpret_cast<float4*>(mixed)[k4] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__global__ void __launch_bounds__(160) pf_tpep_local_inject_kernel(
    const float* __restrict__ y_loc, int H, int HC, int r_lo, int n_loc,
    const float* __restrict__ inj_loc, float* __restrict__ hy) {
  const int lr = blockIdx.y;
  const int h4 = H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= n_loc || idx4 >= h4) return;
  const float4 acc = reinterpret_cast<const float4*>(y_loc)[static_cast<size_t>(lr) * h4 + idx4];
  const int gr = r_lo + lr;
  float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * HC * H);
  for (int sc = 0; sc < HC; ++sc) {
    const float g = inj_loc[static_cast<size_t>(lr) * HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

template <bool OWN_FP16, bool REM_FP16>
__global__ void __launch_bounds__(160) pf_tpep_local_add_inject_kernel(
    const float* __restrict__ own_ybuf, const float* __restrict__ rem_sum,
    int H, int HC, int r_lo, int n_loc,
    const float* __restrict__ inj_loc, float* __restrict__ hy) {
  const int lr = blockIdx.y;
  const int h4 = H >> 2;
  const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (lr >= n_loc || idx4 >= h4) return;
  const int gr = r_lo + lr;
  const size_t own_k4 = static_cast<size_t>(gr) * h4 + idx4;
  const size_t rem_k4 = static_cast<size_t>(lr) * h4 + idx4;
  float4 own_v;
  if constexpr (OWN_FP16) {
    const uint2 hv = reinterpret_cast<const uint2*>(own_ybuf)[own_k4];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    own_v = make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    own_v = reinterpret_cast<const float4*>(own_ybuf)[own_k4];
  }
  float4 rem_v;
  if constexpr (REM_FP16) {
    const uint2 hv = reinterpret_cast<const uint2*>(rem_sum)[rem_k4];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    rem_v = make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    rem_v = reinterpret_cast<const float4*>(rem_sum)[rem_k4];
  }
  const float4 acc = make_float4(own_v.x + rem_v.x, own_v.y + rem_v.y, own_v.z + rem_v.z, own_v.w + rem_v.w);
  float4* hyp4 = reinterpret_cast<float4*>(hy + static_cast<size_t>(gr) * HC * H);
  for (int sc = 0; sc < HC; ++sc) {
    const float g = inj_loc[static_cast<size_t>(lr) * HC + sc];
    float4* hp = hyp4 + static_cast<size_t>(sc) * h4 + idx4;
    float4 hv = *hp;
    hv.x = fmaf(acc.x, g, hv.x);
    hv.y = fmaf(acc.y, g, hv.y);
    hv.z = fmaf(acc.z, g, hv.z);
    hv.w = fmaf(acc.w, g, hv.w);
    *hp = hv;
  }
}

static inline float pf_f16_to_f32_scalar(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t man = h & 0x3ffu;
  uint32_t f;
  if (exp == 0) {
    if (man == 0) f = sign;
    else {
      uint32_t m = man, e = 127 - 14;
      while ((m & 0x400u) == 0) { m <<= 1; --e; }
      f = sign | (e << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (man << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) static void pf_host_rs_f32_avx2(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world,
    size_t off_elems, size_t count_elems, float* dst) {
  if (world == 4) {
    const float* p0 = peer_ybuf[0][slot] + off_elems;
    const float* p1 = peer_ybuf[1][slot] + off_elems;
    const float* p2 = peer_ybuf[2][slot] + off_elems;
    const float* p3 = peer_ybuf[3][slot] + off_elems;
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v = _mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i));
      v = _mm256_add_ps(v, _mm256_loadu_ps(p2 + i));
      v = _mm256_add_ps(v, _mm256_loadu_ps(p3 + i));
      _mm256_storeu_ps(dst + i, v);
    }
    for (; i < count_elems; ++i) dst[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 v = _mm256_loadu_ps(peer_ybuf[0][slot] + off_elems + i);
    for (int p = 1; p < world; ++p) v = _mm256_add_ps(v, _mm256_loadu_ps(peer_ybuf[p][slot] + off_elems + i));
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < count_elems; ++i) {
    float v = peer_ybuf[0][slot][off_elems + i];
    for (int p = 1; p < world; ++p) v += peer_ybuf[p][slot][off_elems + i];
    dst[i] = v;
  }
}

__attribute__((target("avx2,f16c"))) static void pf_host_rs_f16_to_f32_f16c(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world,
    size_t off_elems, size_t count_elems, float* dst) {
  if (world == 4) {
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(peer_ybuf[0][slot]) + off_elems;
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(peer_ybuf[1][slot]) + off_elems;
    const uint16_t* p2 = reinterpret_cast<const uint16_t*>(peer_ybuf[2][slot]) + off_elems;
    const uint16_t* p3 = reinterpret_cast<const uint16_t*>(peer_ybuf[3][slot]) + off_elems;
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i)));
      _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3));
    }
    for (; i < count_elems; ++i) {
      dst[i] = ((pf_f16_to_f32_scalar(p0[i]) + pf_f16_to_f32_scalar(p1[i])) +
                pf_f16_to_f32_scalar(p2[i])) + pf_f16_to_f32_scalar(p3[i]);
    }
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(reinterpret_cast<const uint16_t*>(peer_ybuf[0][slot]) + off_elems + i)));
    for (int p = 1; p < world; ++p) {
      const uint16_t* pp = reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot]) + off_elems + i;
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pp))));
    }
    _mm256_storeu_ps(dst + i, s);
  }
  for (; i < count_elems; ++i) {
    float s = pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(peer_ybuf[0][slot])[off_elems + i]);
    for (int p = 1; p < world; ++p)
      s += pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot])[off_elems + i]);
    dst[i] = s;
  }
}
#endif

static void pf_host_rs_dispatch(const PfTpEpView& view, int slot, size_t off_elems, size_t count_elems,
                                bool fp16_in, float* dst) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx2 = __builtin_cpu_supports("avx2");
  static const bool has_f16c = has_avx2 && __builtin_cpu_supports("f16c");
  if (fp16_in && has_f16c) {
    pf_host_rs_f16_to_f32_f16c(view.peer_ybuf, slot, view.world, off_elems, count_elems, dst);
    return;
  }
  if (!fp16_in && has_avx2) {
    pf_host_rs_f32_avx2(view.peer_ybuf, slot, view.world, off_elems, count_elems, dst);
    return;
  }
#endif
  if (fp16_in) {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = 0.f;
      for (int p = 0; p < view.world; ++p)
        acc += pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(view.peer_ybuf[p][slot])[off_elems + i]);
      dst[i] = acc;
    }
  } else {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = view.peer_ybuf[0][slot][off_elems + i];
      for (int p = 1; p < view.world; ++p) acc += view.peer_ybuf[p][slot][off_elems + i];
      dst[i] = acc;
    }
  }
}

static inline uint16_t pf_f32_to_f16_scalar(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xffu;
  const uint32_t man = u & 0x7fffffu;
  if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (man ? 0x0200u : 0u));
  int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    uint32_t m = (man | 0x800000u) >> (14 - e);
    return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
  }
  uint32_t m = man + 0x1000u;
  if (m & 0x800000u) { m = 0; ++e; if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u); }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) static void pf_host_rs_other_f32_avx2(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world, int skip_rank,
    size_t off_elems, size_t count_elems, float* dst) {
  const float* ps[kPfTpMaxWorld];
  int np = 0;
  for (int p = 0; p < world; ++p) {
    if (p != skip_rank) ps[np++] = peer_ybuf[p][slot] + off_elems;
  }
  if (np == 3) {
    const float* p0 = ps[0];
    const float* p1 = ps[1];
    const float* p2 = ps[2];
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(p1 + i)),
                               _mm256_loadu_ps(p2 + i));
      _mm256_storeu_ps(dst + i, v);
    }
    for (; i < count_elems; ++i) dst[i] = (p0[i] + p1[i]) + p2[i];
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 v = _mm256_loadu_ps(ps[0] + i);
    for (int k = 1; k < np; ++k) v = _mm256_add_ps(v, _mm256_loadu_ps(ps[k] + i));
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < count_elems; ++i) {
    float v = ps[0][i];
    for (int k = 1; k < np; ++k) v += ps[k][i];
    dst[i] = v;
  }
}

__attribute__((target("avx2,f16c"))) static void pf_host_rs_other_f16_to_f32_f16c(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world, int skip_rank,
    size_t off_elems, size_t count_elems, float* dst) {
  const uint16_t* ps[kPfTpMaxWorld];
  int np = 0;
  for (int p = 0; p < world; ++p) {
    if (p != skip_rank) ps[np++] = reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot]) + off_elems;
  }
  if (np == 3) {
    const uint16_t* p0 = ps[0];
    const uint16_t* p1 = ps[1];
    const uint16_t* p2 = ps[2];
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_add_ps(v0, v1), v2));
    }
    for (; i < count_elems; ++i) {
      dst[i] = (pf_f16_to_f32_scalar(p0[i]) + pf_f16_to_f32_scalar(p1[i])) + pf_f16_to_f32_scalar(p2[i]);
    }
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[0] + i)));
    for (int k = 1; k < np; ++k)
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[k] + i))));
    _mm256_storeu_ps(dst + i, s);
  }
  for (; i < count_elems; ++i) {
    float s = pf_f16_to_f32_scalar(ps[0][i]);
    for (int k = 1; k < np; ++k) s += pf_f16_to_f32_scalar(ps[k][i]);
    dst[i] = s;
  }
}

__attribute__((target("avx2,f16c"))) static void pf_host_rs_other_f16_to_f16_f16c(
    float* const peer_ybuf[kPfTpMaxWorld][2], int slot, int world, int skip_rank,
    size_t off_elems, size_t count_elems, uint16_t* dst) {
  const uint16_t* ps[kPfTpMaxWorld];
  int np = 0;
  for (int p = 0; p < world; ++p) {
    if (p != skip_rank) ps[np++] = reinterpret_cast<const uint16_t*>(peer_ybuf[p][slot]) + off_elems;
  }
  if (np == 3) {
    const uint16_t* p0 = ps[0];
    const uint16_t* p1 = ps[1];
    const uint16_t* p2 = ps[2];
    size_t i = 0;
    for (; i + 8 <= count_elems; i += 8) {
      __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i)));
      __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i)));
      __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i)));
      __m256 sum = _mm256_add_ps(_mm256_add_ps(v0, v1), v2);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < count_elems; ++i) {
      const float s = (pf_f16_to_f32_scalar(p0[i]) + pf_f16_to_f32_scalar(p1[i])) + pf_f16_to_f32_scalar(p2[i]);
      dst[i] = pf_f32_to_f16_scalar(s);
    }
    return;
  }
  size_t i = 0;
  for (; i + 8 <= count_elems; i += 8) {
    __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[0] + i)));
    for (int k = 1; k < np; ++k)
      s = _mm256_add_ps(s, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ps[k] + i))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < count_elems; ++i) {
    float s = pf_f16_to_f32_scalar(ps[0][i]);
    for (int k = 1; k < np; ++k) s += pf_f16_to_f32_scalar(ps[k][i]);
    dst[i] = pf_f32_to_f16_scalar(s);
  }
}
#endif

static void pf_host_rs_other_dispatch(const PfTpEpView& view, int slot, size_t off_elems, size_t count_elems,
                                      bool fp16_in, bool fp16_out, void* dst) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  static const bool has_avx2 = __builtin_cpu_supports("avx2");
  static const bool has_f16c = has_avx2 && __builtin_cpu_supports("f16c");
  if (fp16_in && fp16_out && has_f16c) {
    pf_host_rs_other_f16_to_f16_f16c(view.peer_ybuf, slot, view.world, view.rank, off_elems, count_elems,
                                     reinterpret_cast<uint16_t*>(dst));
    return;
  }
  if (fp16_in && !fp16_out && has_f16c) {
    pf_host_rs_other_f16_to_f32_f16c(view.peer_ybuf, slot, view.world, view.rank, off_elems, count_elems,
                                     reinterpret_cast<float*>(dst));
    return;
  }
  if (!fp16_in && !fp16_out && has_avx2) {
    pf_host_rs_other_f32_avx2(view.peer_ybuf, slot, view.world, view.rank, off_elems, count_elems,
                               reinterpret_cast<float*>(dst));
    return;
  }
#endif
  if (fp16_in) {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = 0.f;
      for (int p = 0; p < view.world; ++p) {
        if (p == view.rank) continue;
        acc += pf_f16_to_f32_scalar(reinterpret_cast<const uint16_t*>(view.peer_ybuf[p][slot])[off_elems + i]);
      }
      if (fp16_out) reinterpret_cast<uint16_t*>(dst)[i] = pf_f32_to_f16_scalar(acc);
      else reinterpret_cast<float*>(dst)[i] = acc;
    }
  } else {
    for (size_t i = 0; i < count_elems; ++i) {
      float acc = 0.f;
      for (int p = 0; p < view.world; ++p) {
        if (p == view.rank) continue;
        acc += view.peer_ybuf[p][slot][off_elems + i];
      }
      if (fp16_out) reinterpret_cast<uint16_t*>(dst)[i] = pf_f32_to_f16_scalar(acc);
      else reinterpret_cast<float*>(dst)[i] = acc;
    }
  }
}

struct PfHostDmaDev {
  std::mutex mu;
  bool init = false;
  cudaStream_t s_d2h = nullptr;
  cudaStream_t s_h2d = nullptr;
  cudaEvent_t ev_ready = nullptr;
  cudaEvent_t ev_d2h[2] = {nullptr, nullptr};
  cudaEvent_t ev_h2d = nullptr;
};
PfHostDmaDev g_host_dma_dev[64];

static PfHostDmaDev* pf_host_dma_ctx() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
  auto& D = g_host_dma_dev[dev];
  if (!D.init) {
    std::lock_guard lk(D.mu);
    if (!D.init) {
      VX_CK(cudaStreamCreateWithFlags(&D.s_d2h, cudaStreamNonBlocking));
      VX_CK(cudaStreamCreateWithFlags(&D.s_h2d, cudaStreamNonBlocking));
      VX_CK(cudaEventCreateWithFlags(&D.ev_ready, cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&D.ev_d2h[0], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&D.ev_d2h[1], cudaEventDisableTiming));
      VX_CK(cudaEventCreateWithFlags(&D.ev_h2d, cudaEventDisableTiming));
      D.init = true;
    }
  }
  return &D;
}

static int pf_host_pipe_slices(int n, bool is_rs) {
  static const int env_s = [] {
    const char* e = std::getenv("VX_PF_TPEP_HOST_PIPE_S");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  if (env_s > 0) return std::clamp(env_s, 1, 16);
  if (is_rs) {
    if (n >= 1024) return 8;
    if (n >= 512) return 4;
    if (n >= 256) return 2;
    return 1;
  }
  if (n >= 1024) return 4;
  if (n >= 512) return 2;
  return 1;
}

static bool pf_host_rs_fp16_out_enabled(bool fp16_w) {
  if (!fp16_w) return false;
  static const int on = [] {
    const char* e = std::getenv("VX_PF_TPEP_HOST_RS_FP16_OUT");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  return on != 0;
}

static inline void pf_host_sync_barrier(const PfTpEpView& view, cudaStream_t s) {
  VX_CK(cudaStreamSynchronize(s));
  view.host_barrier_fn(view.host_barrier_ctx);
}

__global__ void __launch_bounds__(256) pf_tpep_ag_hyper_kernel(
    PfTpEpView view, int r0, int n, float* __restrict__ hyper_base) {
  const int hch4 = (view.HC * view.H) >> 2;
  const int n_peers = view.world - 1;
  const int peer_idx = static_cast<int>(blockIdx.x) % n_peers;
  const int tile_x = static_cast<int>(blockIdx.x) / n_peers;
  const int idx4 = tile_x * blockDim.x + threadIdx.x;
  const int lr = blockIdx.y;
  const int p = (view.rank + 1 + peer_idx) % view.world;
  int p_lo = 0, p_n = 0;
  pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
  if (lr >= p_n || idx4 >= hch4) return;
  const size_t off4 = static_cast<size_t>(r0 + p_lo + lr) * hch4 + idx4;
  reinterpret_cast<float4*>(hyper_base)[off4] =
      pf_tp_ld_cv4(reinterpret_cast<const float4*>(view.peer_hyper[p]) + off4);
}

}  // namespace

// =================================================================================================
// Public host launch wrappers
// =================================================================================================
void pf_tpep_init_kernel_attrs(int optin_smem) {
  if (optin_smem >= static_cast<int>(kPfGch6Smem))
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6Smem)));
  if (optin_smem >= static_cast<int>(kPfGch6V4Smem))
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch6_tpep_v4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGch6V4Smem)));
  if (optin_smem >= static_cast<int>(kPfGchCompactSmem))
    VX_CK(cudaFuncSetAttribute(pf_gdn_gch_compact_tpep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPfGchCompactSmem)));
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_kernel<vx::KvMode::F16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_kernel<vx::KvMode::Int8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_kernel<vx::KvMode::F16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_kernel<vx::KvMode::Int8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6))));
  }
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6Bm4F16))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::F16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6Bm4F16))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::Int8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6Bm4F16))));
  }
  if (optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6Bm4HiLo))) {
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::F16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6Bm4HiLo))));
    VX_CK(cudaFuncSetAttribute(pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::Int8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PfAttnSmemG6Bm4HiLo))));
  }
}

void* pf_tpep_prof_begin(int cat, const char* name, cudaStream_t s) {
  if (!pf_tpep_prof_on()) return nullptr;
  int d = 0;
  if (cudaGetDevice(&d) != cudaSuccess || d != 0) return nullptr;
  return new ProfScope(cat, name, s);
}
void pf_tpep_prof_end(void* tok) {
  delete static_cast<ProfScope*>(tok);
}

TpCublasApi& pf_tpep_cublas_api() { return g_cublas_api; }
TpCublasDev& pf_tpep_cublas_dev(int dev) { return g_cublas_dev[dev]; }

bool pf_tpep_cublas_enabled(bool hilo) {
  static const int on = [] {
    const char* s = std::getenv("VX_PF_TPEP_CUBLAS");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  static const int on_hilo = [] {
    const char* s = std::getenv("VX_PF_TPEP_CUBLAS_HILO");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  if (!on) return false;
  return hilo ? (on_hilo != 0) : true;
}

void pf_tpep_cublas_invalidate_x(int dev) {
  if (dev >= 0 && dev < 64) g_cublas_dev[dev].last_raw_x = nullptr;
}

void pf_tpep_cublas_mark_tpep_active(int dev) {
  if (dev >= 0 && dev < 64) g_tpep_active_by_dev[dev].store(true, std::memory_order_relaxed);
}

bool pf_tpep_cublas_is_tpep_active(int dev) {
  return (dev >= 0 && dev < 64) && g_tpep_active_by_dev[dev].load(std::memory_order_relaxed);
}

bool pf_tpep_cublas_ensure_ready(int dev, size_t w_elems, size_t x_elems, bool need_lo, cudaStream_t s) {
  if (dev < 0 || dev >= 64) return false;
  if (w_elems > (8ull << 20)) return false;  // cap W_fp16 at 16 MB (skips head)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  auto& D = g_cublas_dev[dev];
  if (!D.init_done) {
    std::lock_guard lk(D.init_mu);
    if (!D.init_done) {
      bool api_ok = false;
      {
        std::lock_guard alk(g_cublas_api_mu);
        api_ok = g_cublas_api.load();
      }
      if (api_ok) {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        if (free_b >= (28ull << 20)) {
          if (g_cublas_api.create_fn(&D.handle) == 0) {
            if (g_cublas_api.set_math_fn) g_cublas_api.set_math_fn(D.handle, TpCublasApi::MATH_TC);
            const size_t ws_b = (free_b >= (64ull << 20)) ? (4ull << 20) : (2ull << 20);
            if (g_cublas_api.set_ws_fn && cudaMalloc(&D.ws, ws_b) == cudaSuccess) {
              g_cublas_api.set_ws_fn(D.handle, D.ws, ws_b);
            }
            D.usable = true;
          }
        }
      }
      D.init_done = true;
    }
  }
  if (!D.usable) return false;
  if (w_elems > D.w_cap) {
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    const size_t want_e = std::max(w_elems, static_cast<size_t>(3072ull * 2560ull));
    const size_t req_e = (want_e * sizeof(__half) + (4ull << 20) <= free_b) ? want_e : w_elems;
    const size_t req_b = req_e * sizeof(__half);
    if (free_b < req_b + (4ull << 20)) return false;
    __half* nw = nullptr;
    if (cudaMalloc(&nw, req_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (D.w_f16) cudaFree(D.w_f16);
    D.w_f16 = nw;
    D.w_cap = req_e;
  }
  if (x_elems > D.x_cap) {
    const size_t req_b = x_elems * sizeof(__half);
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    if (free_b < req_b + (4ull << 20)) return false;
    __half* nx = nullptr;
    if (cudaMalloc(&nx, req_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (D.x_hi) cudaFree(D.x_hi);
    D.x_hi = nx;
    D.x_cap = x_elems;
    D.last_raw_x = nullptr;
  }
  if (need_lo && x_elems > D.xlo_cap) {
    const size_t req_b = x_elems * sizeof(__half);
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    if (free_b < req_b + (4ull << 20)) return false;
    __half* nl = nullptr;
    if (cudaMalloc(&nl, req_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (D.x_lo) cudaFree(D.x_lo);
    D.x_lo = nl;
    D.xlo_cap = x_elems;
    D.last_raw_x = nullptr;
  }
  return true;
}

void pf_tpep_cublas_prepare_x_and_gemm(TpCublasDev& D, const PfGemmArgs& a, const __half* w_f16,
                                       bool hilo, cudaStream_t s, float alpha) {
  const bool hit = (D.last_raw_x == a.raw_x && D.last_ldx == a.raw_ldx &&
                    D.last_K == a.K && D.last_n == a.n_tok &&
                    D.last_stream == s && (!hilo || D.last_hilo));
  if (!hit) {
    const size_t total4 = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K >> 2);
    const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 255) / 256, 1, 65535));
    pf_tpep_x_to_f16_kernel<<<g, 256, 0, s>>>(a.raw_x, a.raw_ldx, a.n_tok, a.K, D.x_hi, hilo ? D.x_lo : nullptr);
    D.last_raw_x = a.raw_x;
    D.last_ldx = a.raw_ldx;
    D.last_K = a.K;
    D.last_n = a.n_tok;
    D.last_hilo = hilo;
    D.last_stream = s;
  }
  auto& api = g_cublas_api;
  api.set_stream_fn(D.handle, s);
  const float one = 1.0f, zero = 0.0f;
  int rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                          a.M, a.n_tok, a.K, &alpha,
                          w_f16, TpCublasApi::R_16F, a.K,
                          D.x_hi, TpCublasApi::R_16F, a.K,
                          &zero, a.y, TpCublasApi::R_32F, static_cast<int>(a.ldy),
                          TpCublasApi::COMPUTE_32F, TpCublasApi::GEMM_DEFAULT_TC);
  if (rc != 0) fail("prefill tp_ep: cublasGemmEx(hi) failed rc={}", rc);
  if (hilo) {
    rc = api.gemm_ex_fn(D.handle, TpCublasApi::OP_T, TpCublasApi::OP_N,
                        a.M, a.n_tok, a.K, &alpha,
                        w_f16, TpCublasApi::R_16F, a.K,
                        D.x_lo, TpCublasApi::R_16F, a.K,
                        &one, a.y, TpCublasApi::R_32F, static_cast<int>(a.ldy),
                        TpCublasApi::COMPUTE_32F, TpCublasApi::GEMM_DEFAULT_TC);
    if (rc != 0) fail("prefill tp_ep: cublasGemmEx(lo) failed rc={}", rc);
  }
  if (a.epi != EPI_NONE) {
    const size_t tot = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.M);
    const unsigned g = static_cast<unsigned>(std::clamp<size_t>((tot + 255) / 256, 1, 65535));
    pf_tpep_apply_epi_kernel<<<g, 256, 0, s>>>(a.y, a.ldy, a.n_tok, a.M, a.epi);
  }
  if (a.y == D.last_raw_x) D.last_raw_x = nullptr;
}

void pf_launch_hc_q8s(const PfGemmArgs& a, bool is_up, dim3 grid, cudaStream_t s) {
  ProfScope ps(is_up ? 1 : 0, is_up ? "hc_q8s_up" : "hc_q8s_down", s);
  const bool hilo = (a.hilo != 0) && (a.xl != nullptr);
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    pf_tpep_cublas_mark_tpep_active(dev);
    if (pf_tpep_cublas_enabled(hilo) && a.raw_x && a.n_tok >= 16 && (a.K & 7) == 0 && (a.raw_ldx & 3) == 0) {
      const size_t w_e = static_cast<size_t>(a.M) * static_cast<size_t>(a.K);
      const size_t x_e = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K);
      if (pf_tpep_cublas_ensure_ready(dev, w_e, x_e, hilo, s)) {
        auto& D = g_cublas_dev[dev];
        const size_t tot8 = w_e >> 3;
        const unsigned gd = static_cast<unsigned>(std::clamp<size_t>((tot8 + 255) / 256, 1, 65535));
        if (!is_up) pf_deq_q8s_down_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
        else pf_deq_q8s_up_f16_kernel<<<gd, 256, 0, s>>>(a.w, a.row_bytes, a.M, a.K, D.w_f16);
        pf_tpep_cublas_prepare_x_and_gemm(D, a, D.w_f16, hilo, s, 1.0f / 64.0f);
        VX_CK(cudaGetLastError());
        return;
      }
    }
  }
  if (!is_up) {
    const dim3 sk_grid(static_cast<unsigned>((a.M + 31) / 32), grid.y);
    if (hilo) pf_gemm_q8s_down_kernel<true><<<sk_grid, kPfThreads, kQ8sDownSmem, s>>>(a);
    else pf_gemm_q8s_down_kernel<false><<<sk_grid, kPfThreads, kQ8sDownSmem, s>>>(a);
  } else {
    if (hilo) pf_gemm_q8s_up_kernel<true><<<grid, kPfThreads, kQ8sUpSmem, s>>>(a);
    else pf_gemm_q8s_up_kernel<false><<<grid, kPfThreads, kQ8sUpSmem, s>>>(a);
  }
  VX_CK(cudaGetLastError());
}

void pf_launch_gdn_gch_tpep(bool use_gch6, dim3 grid, cudaStream_t s,
                            const PfGroup* groups, const exec::RequestSlot* slots, Pools p, int gl,
                            const float* conv_out, const float* a_in, const float* b_in,
                            const float* A, const float* dt_bias, Dims d, float* o_out,
                            int gch_min, unsigned* flag) {
  int dev = 0; if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  ProfScope ps(2, "gdn_gch6_tpep", s);
  static const int env_v4 = [] {
    const char* e = std::getenv("VX_PF_TPEP_GDN_V4");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  if (use_gch6 && env_v4 != 0)
    pf_gdn_gch6_tpep_v4_kernel<<<dim3(grid.x, grid.y, 4u), 256, kPfGch6V4Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
  else if (use_gch6)
    pf_gdn_gch6_tpep_kernel<<<grid, 256, kPfGch6Smem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
  else
    pf_gdn_gch_compact_tpep_kernel<<<grid, 256, kPfGchCompactSmem, s>>>(groups, slots, p, gl, conv_out, a_in, b_in, A, dt_bias, d, o_out, gch_min, flag);
  VX_CK(cudaGetLastError());
}

bool pf_tpep_qsa_attn_tc_g6_supported(vx::KvMode kv_mode, int cc_major, int optin_smem) {
  const char* env = std::getenv("VX_PF_TPEP_ATTN_TC_G6");
  const bool on = !env || !*env || std::atoi(env) != 0;
  return on && (kv_mode == vx::KvMode::F16 || kv_mode == vx::KvMode::Int8) &&
         cc_major >= 7 && optin_smem >= static_cast<int>(sizeof(PfAttnSmemG6));
}

bool pf_tpep_sp_enabled() {
  static const int on = [] {
    const char* s = std::getenv("VX_PF_TPEP_SP");
    return (s && *s) ? std::atoi(s) : 1;
  }();
  return on != 0;
}

bool pf_tpep_fp16_wire_enabled(bool hilo) {
  if (hilo) return false;  // lossless hilo ALWAYS uses FP32 NVLink wire
  static const int on = [] {
    const char* s = std::getenv("VX_PF_TPEP_FP16_WIRE");
    return (s && *s) ? std::atoi(s) : 1;  // opt-in pf_hi defaults to FP16 wire
  }();
  return on != 0;
}

bool pf_tpep_cublas_fmt_supported(uint32_t type) {
  switch (type) {
    case T_F16: case T_BF16: case T_Q8_0: case T_Q6_K: case T_Q4_K:
    case T_Q5_K: case T_IQ4_XS: case T_IQ4_NL: case T_Q4_0: case T_Q5_0:
      return true;
    default:
      return false;
  }
}

bool pf_tpep_can_skip_prep_dense(int dev, bool hilo, int n_tok, int K, size_t max_w_elems,
                                 bool all_supported, cudaStream_t s) {
  if (!all_supported || dev < 0 || dev >= 64) return false;
  pf_tpep_cublas_mark_tpep_active(dev);
  if (!pf_tpep_cublas_enabled(hilo) || n_tok < 16 || (K & 31) != 0) return false;
  return pf_tpep_cublas_ensure_ready(dev, max_w_elems, static_cast<size_t>(n_tok) * static_cast<size_t>(K), hilo, s);
}

void pf_launch_qsa_attn_tc_g6(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, Dims d, float* att,
                              bool hilo) {
  int dev = 0; if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  ProfScope ps(3, "qsa_attn_tc_g6", s);
  static const int env_1limb = [] {
    const char* e = std::getenv("VX_PF_TPEP_QSA_1LIMB");
    return (e && *e) ? std::atoi(e) : -1;  // -1 = auto (!hilo), 0 = force 2-limb, 1 = force 1-limb
  }();
  static const int env_bm4 = [] {
    const char* e = std::getenv("VX_PF_TPEP_QSA_BM4");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  const bool use_1limb = (env_1limb >= 0) ? (env_1limb != 0) : (!hilo);
  const size_t bm4_smem = use_1limb ? sizeof(PfAttnSmemG6Bm4F16) : sizeof(PfAttnSmemG6Bm4HiLo);
  int optin_smem = 0;
  if (dev >= 0 && dev < 64) {
    static int cached_optin[64] = {};
    optin_smem = cached_optin[dev];
    if (optin_smem == 0) {
      int v = 0;
      if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || v <= 0)
        (void)cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlock, dev);
      cached_optin[dev] = v > 0 ? v : 49152;
      optin_smem = cached_optin[dev];
    }
  }
  const bool use_bm4 = (env_bm4 != 0) && (grid.x >= 2) && (optin_smem >= static_cast<int>(bm4_smem));
  if (use_bm4) {
    const dim3 g4((grid.x + 3u) / 4u, grid.y);
    if (p.kv_mode == vx::KvMode::F16) {
      if (use_1limb) pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::F16, false><<<g4, 256, sizeof(PfAttnSmemG6Bm4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      else pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::F16, true><<<g4, 256, sizeof(PfAttnSmemG6Bm4HiLo), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    } else if (p.kv_mode == vx::KvMode::Int8) {
      if (use_1limb) pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::Int8, false><<<g4, 256, sizeof(PfAttnSmemG6Bm4F16), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
      else pf_qsa_attn_tc_g6_bm4_kernel<vx::KvMode::Int8, true><<<g4, 256, sizeof(PfAttnSmemG6Bm4HiLo), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    } else {
      fail("prefill: pf_qsa_attn_tc_g6 unsupported kv mode");
    }
  } else if (p.kv_mode == vx::KvMode::F16) {
    if (use_1limb) pf_qsa_attn_tc_g6_kernel<vx::KvMode::F16, false><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_g6_kernel<vx::KvMode::F16, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else if (p.kv_mode == vx::KvMode::Int8) {
    if (use_1limb) pf_qsa_attn_tc_g6_kernel<vx::KvMode::Int8, false><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    else pf_qsa_attn_tc_g6_kernel<vx::KvMode::Int8, true><<<grid, 256, sizeof(PfAttnSmemG6), s>>>(hdr, rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
  } else {
    fail("prefill: pf_qsa_attn_tc_g6 unsupported kv mode");
  }
  VX_CK(cudaGetLastError());
}

bool pf_tpep_is_bucketed_ntiles(const int32_t* n_tiles) {
  if (!n_tiles) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  return g_tpep_ntiles_by_dev[dev].load(std::memory_order_relaxed) == n_tiles;
}

bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles) {
  if (!n_tiles) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  return g_tpep_t64_ntiles_by_dev[dev].load(std::memory_order_relaxed) == n_tiles;
}

void pf_tpep_split_t64_to_t32(PfGemmArgs& a, dim3& grid, cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  const int need = std::max(64, static_cast<int>(grid.y) * 2);
  auto& S = g_tpep_split_dev[dev];
  {
    std::lock_guard lk(S.mu);
    if (!S.ntiles32) VX_CK(cudaMalloc(&S.ntiles32, 8 * sizeof(int32_t)));
    if (S.cap < need) {
      if (S.tiles32) cudaFree(S.tiles32);
      VX_CK(cudaMalloc(&S.tiles32, static_cast<size_t>(need) * sizeof(PfTile)));
      S.cap = need;
    }
  }
  pf_tpep_split_t64_to_t32_kernel<<<1, 1, 0, s>>>(a.tiles, a.n_tiles, S.tiles32, S.ntiles32, S.cap);
  a.tiles = S.tiles32;
  a.n_tiles = S.ntiles32;
  grid.y = static_cast<unsigned>(std::min<int>(S.cap, static_cast<int>(grid.y) * 2));
}

void pf_tpep_moe_plan(const int32_t* chosen, int cells, int ep_lo, int ep_hi, const uint64_t* eptr,
                      int32_t* cnt, int32_t* off, int32_t* fill, PfTile* tiles, int32_t* n_tiles,
                      unsigned long long* route, unsigned int* flags, int32_t* order, cudaStream_t s) {
  ProfScope ps(4, "moe_plan", s);
  const int n_local = ep_hi - ep_lo;
  if (n_local <= 0 || n_local > 512) fail("prefill tp_ep: unsupported local expert count {}", n_local);
  static const int env_t64 = [] {
    const char* e = std::getenv("VX_PF_TPEP_MOE_T64");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  const bool use_t64 = (env_t64 != 0);
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    g_tpep_ntiles_by_dev[dev].store(n_tiles, std::memory_order_relaxed);
    g_tpep_t64_ntiles_by_dev[dev].store(use_t64 ? n_tiles : nullptr, std::memory_order_relaxed);
    pf_tpep_cublas_mark_tpep_active(dev);
    pf_tpep_cublas_invalidate_x(dev);
  }
  const int bdim = n_local <= 128 ? 128 : (n_local <= 256 ? 256 : 512);
  pf_tpep_moe_hist_kernel<<<(cells + 255) / 256, 256, 0, s>>>(chosen, cells, ep_lo, ep_hi, cnt);
  if (use_t64) {
    pf_tpep_moe_plan_t64_kernel<<<1, bdim, 0, s>>>(cnt, eptr, off, fill, tiles, n_tiles, route, ep_lo, n_local, flags, order);
  } else {
    pf_tpep_moe_plan_kernel<<<1, bdim, 0, s>>>(cnt, eptr, off, fill, tiles, n_tiles, route, ep_lo, n_local, flags, order);
  }
  pf_tpep_moe_scatter_kernel<<<(cells + 255) / 256, 256, 0, s>>>(chosen, cells, ep_lo, ep_hi, off, fill, order);
  VX_CK(cudaGetLastError());
}

void pf_tpep_silu_mul_dyn(const float* g, const float* u, int ff, float* h, int max_npos,
                          const int32_t* n_tiles, const int32_t* order, cudaStream_t s) {
  if (max_npos <= 0) return;
  ProfScope ps(5, "silu_mul_dyn", s);
  if ((ff & 3) == 0) {
    const int ff4 = ff >> 2;
    const int bdim = ff4 <= 160 ? 160 : 256;
    pf_tpep_silu_mul_dyn_f4_kernel<<<dim3((ff4 + bdim - 1) / bdim, std::min(max_npos, 65535)), bdim, 0, s>>>(g, u, ff4, h, n_tiles, order);
  } else {
    pf_tpep_silu_mul_dyn_kernel<<<dim3((ff + 255) / 256, std::min(max_npos, 65535)), 256, 0, s>>>(g, u, ff, h, n_tiles, order);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_prep_x_dyn(const float* x, int K, int max_npos, const int32_t* n_tiles, const int32_t* order,
                        __half* xh, __half* xl, float* xs, float* xsum, cudaStream_t s) {
  if (max_npos <= 0) return;
  ProfScope ps(6, "prep_x_dyn", s);
  pf_tpep_prep_x_dyn_kernel<<<max_npos, 128, 0, s>>>(x, K, n_tiles, order, xh, xl, xs, xsum);
  VX_CK(cudaGetLastError());
}

void pf_tpep_hc_mix_sp(const float* mw, const float* normed, Dims d, int n_loc,
                       float* wire_out, float* fp32_loc_out, bool hilo, cudaStream_t s) {
  if (n_loc <= 0) return;
  const int h4 = d.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const dim3 g((h4 + bdim - 1) / bdim, n_loc);
  if (pf_tpep_fp16_wire_enabled(hilo))
    pf_tpep_hc_mix_sp_kernel<true><<<g, bdim, 0, s>>>(mw, normed, d.H, d.HC, n_loc, wire_out, fp32_loc_out);
  else
    pf_tpep_hc_mix_sp_kernel<false><<<g, bdim, 0, s>>>(mw, normed, d.H, d.HC, n_loc, wire_out, fp32_loc_out);
  VX_CK(cudaGetLastError());
}

void pf_tpep_ag_mixed(const PfTpEpView& view, int slot, uint64_t seq, int n, float* mixed,
                      bool hilo, cudaStream_t s) {
  if (n <= 0) return;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const int max_n_loc = (n + view.world - 1) / view.world;
  const int fslot = static_cast<int>(seq & 3ull);
  const bool fp16_w = pf_tpep_fp16_wire_enabled(hilo);
  __half* x_hi_out = nullptr;
  __half* x_lo_out = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
    auto& D = g_cublas_dev[dev];
    const size_t x_e = static_cast<size_t>(n) * static_cast<size_t>(view.H);
    if (pf_tpep_cublas_enabled(hilo) && D.usable && D.x_hi && D.x_cap >= x_e &&
        (!hilo || (D.x_lo && D.xlo_cap >= x_e))) {
      x_hi_out = D.x_hi;
      x_lo_out = hilo ? D.x_lo : nullptr;
      D.last_raw_x = mixed;
      D.last_ldx = view.H;
      D.last_K = view.H;
      D.last_n = n;
      D.last_hilo = hilo;
      D.last_stream = s;
    } else {
      D.last_raw_x = nullptr;
    }
  }
  if (view.host_mode != 0 && view.host_barrier_fn) {
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    const size_t row_b = static_cast<size_t>(view.H) * (fp16_w ? 2ull : 4ull);
    char* hcat = reinterpret_cast<char*>(view.host_red_buf[slot]);
    PfHostDmaDev* D = pf_host_dma_ctx();
    __half* f16_stage = x_hi_out;
    if (fp16_w && !f16_stage && dev >= 0 && dev < 64) {
      auto& CD = g_cublas_dev[dev];
      if (CD.x_hi && CD.x_cap >= static_cast<size_t>(n) * static_cast<size_t>(view.H)) {
        f16_stage = CD.x_hi;
        CD.last_raw_x = nullptr;
      }
    }
    const bool can_pipe = (D != nullptr) && (!fp16_w || f16_stage != nullptr);
    if (can_pipe) {
      const int S = pf_host_pipe_slices(n, false);
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
      // Unpack/copy own n_loc rows on compute stream s (overlaps with D2H on s_d2h, saves 25% H2D)
      if (n_loc > 0) {
        if (fp16_w) {
          pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
              reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
              mixed + static_cast<size_t>(r_lo) * view.H,
              x_hi_out ? (x_hi_out + static_cast<size_t>(r_lo) * view.H) : nullptr);
        } else {
          VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                                static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
        }
      }
      char* dst_base = fp16_w ? reinterpret_cast<char*>(f16_stage) : reinterpret_cast<char*>(mixed);
      for (int k = 0; k <= S; ++k) {
        if (k < S) {
          const int k_lo = (n_loc * k) / S;
          const int k_cnt = (n_loc * (k + 1)) / S - k_lo;
          if (k_cnt > 0) {
            VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo + k_lo) * row_b,
                                  reinterpret_cast<const char*>(view.local_ybuf[slot]) + static_cast<size_t>(k_lo) * row_b,
                                  static_cast<size_t>(k_cnt) * row_b, cudaMemcpyDeviceToHost, D->s_d2h));
          }
          VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
        }
        if (k > 0) {
          const int kp = k - 1;
          VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
          view.host_barrier_fn(view.host_barrier_ctx);
          for (int q = 0; q < view.world; ++q) {
            if (q == view.rank) continue;
            int q_lo = 0, q_n = 0;
            pf_tpep_sp_range(q, view.world, n, q_lo, q_n);
            const int k_lo = (q_n * kp) / S;
            const int k_cnt = (q_n * (kp + 1)) / S - k_lo;
            if (k_cnt > 0) {
              const size_t off_b = static_cast<size_t>(q_lo + k_lo) * row_b;
              VX_CK(cudaMemcpyAsync(dst_base + off_b, hcat + off_b,
                                    static_cast<size_t>(k_cnt) * row_b, cudaMemcpyHostToDevice, D->s_h2d));
            }
          }
        }
      }
      VX_CK(cudaEventRecord(D->ev_h2d, D->s_h2d));
      VX_CK(cudaStreamWaitEvent(s, D->ev_h2d, 0));
      if (fp16_w) {
        pf_tpep_unpack_f16_remote_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(f16_stage), h4, n, r_lo, r_lo + n_loc, mixed);
      } else if (dev >= 0 && dev < 64) {
        g_cublas_dev[dev].last_raw_x = nullptr;
      }
      VX_CK(cudaGetLastError());
      return;
    }
    if (n_loc > 0) {
      VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo) * row_b, view.local_ybuf[slot],
                            static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToHost, s));
    }
    pf_host_sync_barrier(view, s);
    if (fp16_w) {
      if (n_loc > 0) {
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
            mixed + static_cast<size_t>(r_lo) * view.H,
            x_hi_out ? (x_hi_out + static_cast<size_t>(r_lo) * view.H) : nullptr);
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, r_lo), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, r_lo, mixed, x_hi_out);
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, tail_n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, tail_n,
            mixed + static_cast<size_t>(tail_lo) * view.H,
            x_hi_out ? (x_hi_out + static_cast<size_t>(tail_lo) * view.H) : nullptr);
      }
    } else {
      if (n_loc > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                              static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(mixed, hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(tail_lo) * view.H, hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
      }
      if (dev >= 0 && dev < 64) g_cublas_dev[dev].last_raw_x = nullptr;
    }
    VX_CK(cudaGetLastError());
    return;
  }
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  {
    ProfScope ps(10, "sp_ag_mixed", s);
    const int tiles_x = ((fp16_w ? (view.H >> 3) : h4) + bdim - 1) / bdim;
    const dim3 g(static_cast<unsigned>(view.world * tiles_x), max_n_loc);
    if (fp16_w) pf_tpep_ag_mixed_kernel<true><<<g, bdim, 0, s>>>(view, slot, n, mixed, x_hi_out, nullptr);
    else pf_tpep_ag_mixed_kernel<false><<<g, bdim, 0, s>>>(view, slot, n, mixed, x_hi_out, x_lo_out);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_ag_ffn(const PfTpEpView& view, int slot, uint64_t seq, int n, int k_keep, float* mixed,
                    int32_t* chosen, float* wts, float* sg, bool hilo, cudaStream_t s) {
  if (n <= 0) return;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const int max_n_loc = (n + view.world - 1) / view.world;
  const int fslot = static_cast<int>(seq & 3ull);
  const bool fp16_w = pf_tpep_fp16_wire_enabled(hilo);
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  if (view.host_mode != 0 && view.host_barrier_fn) {
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    const size_t row_b = static_cast<size_t>(view.H) * (fp16_w ? 2ull : 4ull);
    char* hcat = reinterpret_cast<char*>(view.host_red_buf[slot]);
    PfHostDmaDev* D = pf_host_dma_ctx();
    __half* f16_stage = nullptr;
    if (fp16_w && dev >= 0 && dev < 64) {
      auto& CD = g_cublas_dev[dev];
      if (CD.x_hi && CD.x_cap >= static_cast<size_t>(n) * static_cast<size_t>(view.H)) {
        f16_stage = CD.x_hi;
        CD.last_raw_x = nullptr;
      }
    }
    const bool can_pipe = (D != nullptr) && (!fp16_w || f16_stage != nullptr);
    if (can_pipe) {
      const int S = pf_host_pipe_slices(n, false);
      VX_CK(cudaEventRecord(D->ev_ready, s));
      VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
      if (n_loc > 0) {
        if (fp16_w) {
          pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
              reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
              mixed + static_cast<size_t>(r_lo) * view.H, nullptr);
        } else {
          VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                                static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
        }
      }
      char* dst_base = fp16_w ? reinterpret_cast<char*>(f16_stage) : reinterpret_cast<char*>(mixed);
      for (int k = 0; k <= S; ++k) {
        if (k < S) {
          if (k == 0 && n_loc > 0) {
            const size_t rstride = static_cast<size_t>((n_loc * k_keep + 31) & ~31);
            VX_CK(cudaMemcpyAsync(view.host_meta_ch[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot],
                                  static_cast<size_t>(n_loc) * k_keep * sizeof(int32_t), cudaMemcpyDeviceToHost, D->s_d2h));
            VX_CK(cudaMemcpyAsync(view.host_meta_wt[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot] + rstride,
                                  static_cast<size_t>(n_loc) * k_keep * sizeof(float), cudaMemcpyDeviceToHost, D->s_d2h));
            VX_CK(cudaMemcpyAsync(view.host_meta_sg[slot] + static_cast<size_t>(r_lo), view.local_rbuf[slot] + 2 * rstride,
                                  static_cast<size_t>(n_loc) * sizeof(float), cudaMemcpyDeviceToHost, D->s_d2h));
          }
          const int k_lo = (n_loc * k) / S;
          const int k_cnt = (n_loc * (k + 1)) / S - k_lo;
          if (k_cnt > 0) {
            VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo + k_lo) * row_b,
                                  reinterpret_cast<const char*>(view.local_ybuf[slot]) + static_cast<size_t>(k_lo) * row_b,
                                  static_cast<size_t>(k_cnt) * row_b, cudaMemcpyDeviceToHost, D->s_d2h));
          }
          VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
        }
        if (k > 0) {
          const int kp = k - 1;
          VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
          view.host_barrier_fn(view.host_barrier_ctx);
          if (kp == 0) {
            VX_CK(cudaMemcpyAsync(chosen, view.host_meta_ch[slot], static_cast<size_t>(n) * k_keep * sizeof(int32_t), cudaMemcpyHostToDevice, D->s_h2d));
            VX_CK(cudaMemcpyAsync(wts, view.host_meta_wt[slot], static_cast<size_t>(n) * k_keep * sizeof(float), cudaMemcpyHostToDevice, D->s_h2d));
            VX_CK(cudaMemcpyAsync(sg, view.host_meta_sg[slot], static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, D->s_h2d));
          }
          for (int q = 0; q < view.world; ++q) {
            if (q == view.rank) continue;
            int q_lo = 0, q_n = 0;
            pf_tpep_sp_range(q, view.world, n, q_lo, q_n);
            const int k_lo = (q_n * kp) / S;
            const int k_cnt = (q_n * (kp + 1)) / S - k_lo;
            if (k_cnt > 0) {
              const size_t off_b = static_cast<size_t>(q_lo + k_lo) * row_b;
              VX_CK(cudaMemcpyAsync(dst_base + off_b, hcat + off_b,
                                    static_cast<size_t>(k_cnt) * row_b, cudaMemcpyHostToDevice, D->s_h2d));
            }
          }
        }
      }
      VX_CK(cudaEventRecord(D->ev_h2d, D->s_h2d));
      VX_CK(cudaStreamWaitEvent(s, D->ev_h2d, 0));
      if (fp16_w) {
        pf_tpep_unpack_f16_remote_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(f16_stage), h4, n, r_lo, r_lo + n_loc, mixed);
      }
      VX_CK(cudaGetLastError());
      return;
    }
    if (n_loc > 0) {
      const size_t rstride = static_cast<size_t>((n_loc * k_keep + 31) & ~31);
      VX_CK(cudaMemcpyAsync(hcat + static_cast<size_t>(r_lo) * row_b, view.local_ybuf[slot],
                            static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(view.host_meta_ch[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot],
                            static_cast<size_t>(n_loc) * k_keep * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(view.host_meta_wt[slot] + static_cast<size_t>(r_lo) * k_keep, view.local_rbuf[slot] + rstride,
                            static_cast<size_t>(n_loc) * k_keep * sizeof(float), cudaMemcpyDeviceToHost, s));
      VX_CK(cudaMemcpyAsync(view.host_meta_sg[slot] + static_cast<size_t>(r_lo), view.local_rbuf[slot] + 2 * rstride,
                            static_cast<size_t>(n_loc) * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    pf_host_sync_barrier(view, s);
    if (fp16_w) {
      if (n_loc > 0) {
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, n_loc,
            mixed + static_cast<size_t>(r_lo) * view.H, nullptr);
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, r_lo), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, r_lo, mixed, nullptr);
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
        pf_tpep_unpack_f16_to_mixed_kernel<<<dim3((h4 + bdim - 1) / bdim, tail_n), bdim, 0, s>>>(
            reinterpret_cast<const uint2*>(view.local_ybuf[slot]), h4, tail_n,
            mixed + static_cast<size_t>(tail_lo) * view.H, nullptr);
      }
    } else {
      if (n_loc > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(r_lo) * view.H, view.local_ybuf[slot],
                              static_cast<size_t>(n_loc) * row_b, cudaMemcpyDeviceToDevice, s));
      }
      if (r_lo > 0) {
        VX_CK(cudaMemcpyAsync(mixed, hcat, static_cast<size_t>(r_lo) * row_b, cudaMemcpyHostToDevice, s));
      }
      const int tail_lo = r_lo + n_loc;
      const int tail_n = n - tail_lo;
      if (tail_n > 0) {
        VX_CK(cudaMemcpyAsync(mixed + static_cast<size_t>(tail_lo) * view.H, hcat + static_cast<size_t>(tail_lo) * row_b,
                              static_cast<size_t>(tail_n) * row_b, cudaMemcpyHostToDevice, s));
      }
    }
    VX_CK(cudaMemcpyAsync(chosen, view.host_meta_ch[slot], static_cast<size_t>(n) * k_keep * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(wts, view.host_meta_wt[slot], static_cast<size_t>(n) * k_keep * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaMemcpyAsync(sg, view.host_meta_sg[slot], static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, s));
    VX_CK(cudaGetLastError());
    return;
  }
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  {
    ProfScope ps(10, "sp_ag_mixed", s);
    const int tiles_x = ((fp16_w ? (view.H >> 3) : h4) + bdim - 1) / bdim;
    const dim3 g(static_cast<unsigned>(view.world * tiles_x), max_n_loc);
    if (fp16_w) pf_tpep_ag_mixed_kernel<true><<<g, bdim, 0, s>>>(view, slot, n, mixed, nullptr, nullptr);
    else pf_tpep_ag_mixed_kernel<false><<<g, bdim, 0, s>>>(view, slot, n, mixed, nullptr, nullptr);
    pf_tpep_ag_ffn_meta_kernel<<<dim3(view.world, max_n_loc), 32, 0, s>>>(view, slot, n, k_keep, chosen, wts, sg);
  }
  VX_CK(cudaGetLastError());
}

static void pf_tpep_host_dma_rs_inject(const PfTpEpView& view, int slot, int n, int r_lo, int n_loc,
                                       bool fp16_w, const float* inj_loc, float* hy, cudaStream_t s) {
  const size_t row_in_b = static_cast<size_t>(view.H) * (fp16_w ? 2ull : 4ull);
  const bool rs_fp16_out = pf_host_rs_fp16_out_enabled(fp16_w);
  const size_t row_out_b = static_cast<size_t>(view.H) * (rs_fp16_out ? 2ull : 4ull);
  const size_t rbuf_cap_b = static_cast<size_t>(view.ar_cap_rows) * static_cast<size_t>(view.H / std::max(1, view.world)) * sizeof(float);
  PfHostDmaDev* D = pf_host_dma_ctx();
  const bool can_skip_pipe = (D != nullptr) && (view.local_rbuf[slot] != nullptr) && (view.world >= 2) &&
                             (static_cast<size_t>(n_loc) * row_out_b <= rbuf_cap_b);
  if (can_skip_pipe) {
    const int S = pf_host_pipe_slices(n, true);
    VX_CK(cudaEventRecord(D->ev_ready, s));
    VX_CK(cudaStreamWaitEvent(D->s_d2h, D->ev_ready, 0));
    const char* src_y = reinterpret_cast<const char*>(view.local_ybuf[slot]);
    char* dst_y = reinterpret_cast<char*>(view.peer_ybuf[view.rank][slot]);
    char* hred = reinterpret_cast<char*>(view.host_red_buf[slot]);
    char* dev_rem = reinterpret_cast<char*>(view.local_rbuf[slot]);
    for (int k = 0; k <= S; ++k) {
      if (k < S) {
        if (S == 1) {
          if (r_lo > 0) {
            VX_CK(cudaMemcpyAsync(dst_y, src_y, static_cast<size_t>(r_lo) * row_in_b, cudaMemcpyDeviceToHost, D->s_d2h));
          }
          const int tail_lo = r_lo + n_loc;
          const int tail_n = n - tail_lo;
          if (tail_n > 0) {
            const size_t off_b = static_cast<size_t>(tail_lo) * row_in_b;
            VX_CK(cudaMemcpyAsync(dst_y + off_b, src_y + off_b, static_cast<size_t>(tail_n) * row_in_b, cudaMemcpyDeviceToHost, D->s_d2h));
          }
        } else {
          for (int q = 0; q < view.world; ++q) {
            if (q == view.rank) continue;
            int q_lo = 0, q_n = 0;
            pf_tpep_sp_range(q, view.world, n, q_lo, q_n);
            const int k_lo = (q_n * k) / S;
            const int k_cnt = (q_n * (k + 1)) / S - k_lo;
            if (k_cnt > 0) {
              const size_t off_b = static_cast<size_t>(q_lo + k_lo) * row_in_b;
              VX_CK(cudaMemcpyAsync(dst_y + off_b, src_y + off_b, static_cast<size_t>(k_cnt) * row_in_b, cudaMemcpyDeviceToHost, D->s_d2h));
            }
          }
        }
        VX_CK(cudaEventRecord(D->ev_d2h[k & 1], D->s_d2h));
      }
      if (k > 0) {
        const int kp = k - 1;
        VX_CK(cudaEventSynchronize(D->ev_d2h[kp & 1]));
        view.host_barrier_fn(view.host_barrier_ctx);
        const int p_lo = (n_loc * kp) / S;
        const int p_cnt = (n_loc * (kp + 1)) / S - p_lo;
        if (p_cnt > 0) {
          const size_t off_e = static_cast<size_t>(r_lo + p_lo) * static_cast<size_t>(view.H);
          const size_t cnt_e = static_cast<size_t>(p_cnt) * static_cast<size_t>(view.H);
          char* my_red = hred + static_cast<size_t>(r_lo + p_lo) * row_out_b;
          pf_host_rs_other_dispatch(view, slot, off_e, cnt_e, fp16_w, rs_fp16_out, my_red);
          VX_CK(cudaMemcpyAsync(dev_rem + static_cast<size_t>(p_lo) * row_out_b, my_red,
                                static_cast<size_t>(p_cnt) * row_out_b, cudaMemcpyHostToDevice, D->s_h2d));
        }
      }
    }
    VX_CK(cudaEventRecord(D->ev_h2d, D->s_h2d));
    VX_CK(cudaStreamWaitEvent(s, D->ev_h2d, 0));
    if (n_loc > 0) {
      const int h4 = view.H >> 2;
      const int bdim = (h4 % 160 == 0) ? 160 : 128;
      const dim3 g((h4 + bdim - 1) / bdim, n_loc);
      if (fp16_w && rs_fp16_out)
        pf_tpep_local_add_inject_kernel<true, true><<<g, bdim, 0, s>>>(view.local_ybuf[slot], view.local_rbuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
      else if (fp16_w && !rs_fp16_out)
        pf_tpep_local_add_inject_kernel<true, false><<<g, bdim, 0, s>>>(view.local_ybuf[slot], view.local_rbuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
      else
        pf_tpep_local_add_inject_kernel<false, false><<<g, bdim, 0, s>>>(view.local_ybuf[slot], view.local_rbuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
    }
    VX_CK(cudaGetLastError());
    return;
  }
  VX_CK(cudaMemcpyAsync(view.peer_ybuf[view.rank][slot], view.local_ybuf[slot],
                        static_cast<size_t>(n) * row_in_b, cudaMemcpyDeviceToHost, s));
  pf_host_sync_barrier(view, s);
  if (n_loc > 0) {
    const size_t off_e = static_cast<size_t>(r_lo) * static_cast<size_t>(view.H);
    const size_t cnt_e = static_cast<size_t>(n_loc) * static_cast<size_t>(view.H);
    float* my_red = view.host_red_buf[slot] + off_e;
    pf_host_rs_dispatch(view, slot, off_e, cnt_e, fp16_w, my_red);
    VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], my_red, cnt_e * sizeof(float), cudaMemcpyHostToDevice, s));
    const int h4 = view.H >> 2;
    const int bdim = (h4 % 160 == 0) ? 160 : 128;
    pf_tpep_local_inject_kernel<<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
        view.local_ybuf[slot], view.H, view.HC, r_lo, n_loc, inj_loc, hy);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n, const float* inj_loc,
                       float* hy, bool hilo, cudaStream_t s) {
  if (n <= 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  int r_lo = 0, n_loc = 0;
  pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
  if (view.host_mode != 0 && view.host_barrier_fn) {
    pf_tpep_host_dma_rs_inject(view, slot, n, r_lo, n_loc, pf_tpep_fp16_wire_enabled(hilo), inj_loc, hy, s);
    return;
  }
  const int fslot = static_cast<int>(seq & 3ull);
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  if (n_loc > 0) {
    ProfScope ps(8, "sp_rs_inj", s);
    const int h4 = view.H >> 2;
    const int bdim = (h4 % 160 == 0) ? 160 : 128;
    pf_tpep_rs_inject_kernel<false><<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
        view, slot, n, r_lo, n_loc, inj_loc, hy);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_moe_combine_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                   unsigned long long* yfx, const float* sg, const float* shared,
                                   int sh_sharded, const float* inj_loc, float* hy, bool hilo, cudaStream_t s) {
  if (n <= 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  const int add_sh = (sh_sharded != 0 || view.rank == 0) ? 1 : 0;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const bool fp16_w = pf_tpep_fp16_wire_enabled(hilo);
  const bool dma_host = (view.host_mode != 0 && view.host_barrier_fn != nullptr);
  float* prep_dst = dma_host ? view.local_ybuf[slot] : view.peer_ybuf[view.rank][slot];
  {
    ProfScope ps(12, "moe_prep_ybuf", s);
    if (fp16_w)
      pf_tpep_moe_prep_ybuf_f16_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
          yfx, sg, shared, add_sh, h4, n, prep_dst);
    else
      pf_tpep_moe_prep_ybuf_f4_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
          yfx, sg, shared, add_sh, h4, n, prep_dst);
  }
  int r_lo = 0, n_loc = 0;
  pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
  if (dma_host) {
    pf_tpep_host_dma_rs_inject(view, slot, n, r_lo, n_loc, fp16_w, inj_loc, hy, s);
    return;
  }
  const int fslot = static_cast<int>(seq & 3ull);
  { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot, seq); }
  if (n_loc > 0) {
    ProfScope ps(8, "sp_rs_inj", s);
    if (fp16_w)
      pf_tpep_rs_inject_kernel<true><<<dim3(((view.H >> 3) + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
          view, slot, n, r_lo, n_loc, inj_loc, hy);
    else
      pf_tpep_rs_inject_kernel<false><<<dim3((h4 + bdim - 1) / bdim, n_loc), bdim, 0, s>>>(
          view, slot, n, r_lo, n_loc, inj_loc, hy);
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_pack_ybuf(const float* src, float* dst, int H, int n, bool fp16_wire, cudaStream_t s) {
  if (n <= 0) return;
  const int h4 = H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const dim3 g((h4 + bdim - 1) / bdim, n);
  if (fp16_wire) pf_tpep_pack_ybuf_kernel<true><<<g, bdim, 0, s>>>(src, dst, h4, n);
  else pf_tpep_pack_ybuf_kernel<false><<<g, bdim, 0, s>>>(src, dst, h4, n);
  VX_CK(cudaGetLastError());
}

void pf_tpep_allgather_hyper(const PfTpEpView& view, uint64_t seq0, int r0, int n, float* hyper_base, cudaStream_t s) {
  if (n <= 0 || view.world <= 1) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  const int fslot0 = static_cast<int>(seq0 & 3ull);
  const int fslot1 = static_cast<int>((seq0 + 1ull) & 3ull);
  const int hch4 = (view.HC * view.H) >> 2;
  const int max_n_loc = (n + view.world - 1) / view.world;
  const int tiles_x = (hch4 + 255) / 256;
  if (view.host_mode != 0 && view.host_barrier_fn) {
    const size_t hch_b = static_cast<size_t>(view.HC) * static_cast<size_t>(view.H) * sizeof(float);
    char* hhyp = reinterpret_cast<char*>(view.peer_hyper[0]);
    char* dhyp = reinterpret_cast<char*>(hyper_base);
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    if (n_loc > 0) {
      VX_CK(cudaMemcpyAsync(hhyp + static_cast<size_t>(r0 + r_lo) * hch_b,
                            dhyp + static_cast<size_t>(r0 + r_lo) * hch_b,
                            static_cast<size_t>(n_loc) * hch_b, cudaMemcpyDeviceToHost, s));
    }
    pf_host_sync_barrier(view, s);
    for (int p = 0; p < view.world; ++p) {
      if (p == view.rank) continue;
      int p_lo = 0, p_n = 0;
      pf_tpep_sp_range(p, view.world, n, p_lo, p_n);
      if (p_n > 0) {
        VX_CK(cudaMemcpyAsync(dhyp + static_cast<size_t>(r0 + p_lo) * hch_b,
                              hhyp + static_cast<size_t>(r0 + p_lo) * hch_b,
                              static_cast<size_t>(p_n) * hch_b, cudaMemcpyHostToDevice, s));
      }
    }
    pf_host_sync_barrier(view, s);
    return;
  }
  pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot0, seq0);
  pf_tpep_ag_hyper_kernel<<<dim3(static_cast<unsigned>((view.world - 1) * tiles_x), max_n_loc), 256, 0, s>>>(
      view, r0, n, hyper_base);
  pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, fslot1, seq0 + 1ull);
  VX_CK(cudaGetLastError());
}

void pf_tpep_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                              const float* inj, float* hyper, cudaStream_t s) {
  if (n <= 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess) pf_tpep_cublas_invalidate_x(dev);
  const int h4 = view.H >> 2;
  if (view.host_mode != 0 && view.host_barrier_fn) {
    const size_t tot_e = static_cast<size_t>(n) * static_cast<size_t>(view.H);
    VX_CK(cudaMemcpyAsync(view.peer_ybuf[view.rank][slot], view.local_ybuf[slot],
                          tot_e * sizeof(float), cudaMemcpyDeviceToHost, s));
    pf_host_sync_barrier(view, s);
    int r_lo = 0, n_loc = 0;
    pf_tpep_sp_range(view.rank, view.world, n, r_lo, n_loc);
    if (n_loc > 0) {
      const size_t off_e = static_cast<size_t>(r_lo) * static_cast<size_t>(view.H);
      const size_t cnt_e = static_cast<size_t>(n_loc) * static_cast<size_t>(view.H);
      pf_host_rs_dispatch(view, slot, off_e, cnt_e, false, view.host_red_buf[slot] + off_e);
    }
    view.host_barrier_fn(view.host_barrier_ctx);
    VX_CK(cudaMemcpyAsync(view.local_ybuf[slot], view.host_red_buf[slot],
                          tot_e * sizeof(float), cudaMemcpyHostToDevice, s));
    const int bdim = (h4 % 160 == 0) ? 160 : 128;
    pf_tpep_local_inject_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
        view.local_ybuf[slot], view.H, view.HC, 0, n, inj, hyper);
    pf_host_sync_barrier(view, s);
    VX_CK(cudaGetLastError());
    return;
  }
  const int mode = pf_tpep_ar_mode();
  const bool can_rs_ag = (mode == 1) && (view.peer_rbuf[view.rank][slot] != nullptr) && (h4 % view.world == 0);
  if (can_rs_ag) {
    const int slice4 = h4 / view.world;
    const int rs_bdim = std::min(160, ((slice4 + 31) / 32) * 32);
    { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, slot, seq); }
    { ProfScope ps(8, "ar_rs", s); pf_tpep_rs_kernel<<<dim3((slice4 + rs_bdim - 1) / rs_bdim, n), rs_bdim, 0, s>>>(view, slot, n); }
    { ProfScope ps(9, "ar_bar2", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, 2 + slot, seq); }
    {
      ProfScope ps(10, "ar_ag_inj", s);
      if (slice4 <= 160) {
        const int ag_bdim = ((slice4 + 31) / 32) * 32;
        pf_tpep_ag_inject_1peer_kernel<<<dim3(view.world, n), ag_bdim, 0, s>>>(view, slot, n, inj, hyper);
      } else {
        pf_tpep_ag_inject_kernel<<<dim3((h4 + 127) / 128, n), 128, 0, s>>>(view, slot, n, inj, hyper);
      }
    }
  } else {
    { ProfScope ps(7, "ar_bar1", s); pf_tpep_barrier_kernel<<<1, 32, 0, s>>>(view, slot, seq); }
    { ProfScope ps(11, "ar_pull_inj", s); pf_tpep_pull_inject_kernel<<<dim3((h4 + 127) / 128, n), 128, 0, s>>>(view, slot, n, inj, hyper); }
  }
  VX_CK(cudaGetLastError());
}

void pf_tpep_moe_combine_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                          unsigned long long* yfx, const float* sg, const float* shared,
                                          int sh_sharded, const float* inj, float* hyper, cudaStream_t s) {
  if (n <= 0) return;
  const int add_sh = (sh_sharded != 0 || view.rank == 0) ? 1 : 0;
  const int h4 = view.H >> 2;
  const int bdim = (h4 % 160 == 0) ? 160 : 128;
  const bool dma_host = (view.host_mode != 0 && view.host_barrier_fn != nullptr);
  {
    ProfScope ps(12, "moe_prep_ybuf", s);
    pf_tpep_moe_prep_ybuf_f4_kernel<<<dim3((h4 + bdim - 1) / bdim, n), bdim, 0, s>>>(
        yfx, sg, shared, add_sh, h4, n, dma_host ? view.local_ybuf[slot] : view.peer_ybuf[view.rank][slot]);
  }
  pf_tpep_allreduce_inject(view, slot, seq, n, inj, hyper, s);
}

void pf_tpep_gather_logits(const PfTpEpView& view, int lslot, uint64_t seq, int n,
                           float* logits_local, cudaStream_t s) {
  if (n <= 0) return;
  if (view.host_mode != 0 && view.host_barrier_fn) {
    if (view.rank < view.world - 1) {
      VX_CK(cudaMemcpy2DAsync(view.term_logits + view.tp_head_off, static_cast<size_t>(view.vocab_full) * sizeof(float),
                              logits_local, static_cast<size_t>(view.tp_head_nrows) * sizeof(float),
                              static_cast<size_t>(view.tp_head_nrows) * sizeof(float), static_cast<size_t>(n),
                              cudaMemcpyDeviceToHost, s));
      pf_host_sync_barrier(view, s);
      if (pf_tpep_prof_on() && view.rank == 0) tp_prof().dump_and_reset("pass_end");
    } else {
      pf_host_sync_barrier(view, s);
      if (logits_local && view.tp_head_off > 0) {
        VX_CK(cudaMemcpy2DAsync(logits_local, static_cast<size_t>(view.vocab_full) * sizeof(float),
                                view.term_logits, static_cast<size_t>(view.vocab_full) * sizeof(float),
                                static_cast<size_t>(view.tp_head_off) * sizeof(float), static_cast<size_t>(n),
                                cudaMemcpyHostToDevice, s));
      }
    }
    VX_CK(cudaGetLastError());
    return;
  }
  if (view.rank < view.world - 1) {
    const size_t total4 = static_cast<size_t>(n) * static_cast<size_t>(view.tp_head_nrows >> 2);
    const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 1023) / 1024, 1, 80));
    pf_tpep_push_logits_kernel<<<g, 256, 0, s>>>(view, n, logits_local);
    pf_tpep_signal_logits_kernel<<<1, 32, 0, s>>>(view, lslot, seq);
    if (pf_tpep_prof_on() && view.rank == 0) tp_prof().dump_and_reset("pass_end");
  } else {
    pf_tpep_wait_logits_kernel<<<1, 32, 0, s>>>(view, lslot, seq);
    if (view.host_mode != 0 && logits_local && view.tp_head_off > 0) {
      const size_t total4 = static_cast<size_t>(n) * static_cast<size_t>(view.tp_head_off >> 2);
      const unsigned g = static_cast<unsigned>(std::clamp<size_t>((total4 + 1023) / 1024, 1, 80));
      pf_tpep_pull_logits_kernel<<<g, 256, 0, s>>>(view, n, logits_local);
    }
  }
  VX_CK(cudaGetLastError());
}
}  // namespace vx::gpu
