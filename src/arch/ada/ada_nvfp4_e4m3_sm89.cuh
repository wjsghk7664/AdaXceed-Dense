#pragma once
// src/arch/ada/ada_nvfp4_e4m3_sm89.cuh
// AdaXceed Engine B Bridge: L2-Resident QAT `NVFP4` (4.50 bpw) & `MXFP8` (33 B) -> Block-128 `FP8 E4M3` Fusion
// feeding Ada's Full-Rate 660-733 TFLOPS FP8 Tensor Core (`ada_fp8_gemm_sm89.cuh`).
//
// Why this matters for Consumer Ada (RTX 4060..4090):
//   - Existing Blackwell QAT `NVFP4` & `Win16G`/`Win12G` (`NVFP4+VTQ`) hub checkpoints previously had to unpack
//     to FP16 and run at GeForce half-rate FP16-FP32 (165 TFLOPS on RTX 4090).
//   - Fusing 8 x 16-element `UE4M3` micro-scaled `E2M1` sub-blocks per K=128 block into a single block-128
//     `FP8 E4M3` strip (`peak_w = 4.0`, measured SQNR delta = -0.36 dB) cuts strip memory in HALF (1 B/elem),
//     pins the strip inside Ada's 24-72 MB L2 cache (`plan_l2_strip_rows`), and unlocks FULL-RATE
//     `mma.m16n8k32.f16.e4m3.e4m3.f16` (660.6 TFLOPS on RTX 4090 = 4x vs FP16-FP32 / 2x vs FP16-FP16)!

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "arch/ada/ada_fp8_gemm_sm89.cuh"
#include "arch/ada/ada_l2_policy.cuh"
#include "arch/ada/ada_policy.h"
#include "gpu/arch_policy.cuh"
#include "quant/nvfp4.h"

namespace vx::arch::ada {

inline constexpr int kNvfp4BlockBytesAda = 36;  // Canonical 64 elems = 4B UE4M3 scales + 32B E2M1 nibbles
inline constexpr int kNvfp4TileBytesAda = 288;  // NVFP4-SP [8x64] = 32B scales + 256B payload
inline constexpr int kMxfp8BlockBytesAda = 33;  // Canonical 32 elems = 1B UE8M0 scale + 32B E4M3 codes

// Fuse `n_rows` of `NVFP4` (either `NVFP4-SP` [8x64] super-tiles or canonical 36B blocks) into
// block-128 `FP8 E4M3` strip (`w_codes[n_rows, K]`, `w_scales[n_rows, K/128]`), normalized to `peak_w = 4.0f`.
// 1 warp processes 1 row x 128 elements (2 x 64-elem blocks = 8 x 16-elem sub-blocks; 4 lanes/sub-block, 4 elems/lane).
static __global__ void __launch_bounds__(256, 4) k_fuse_nvfp4_to_e4m3_128_sm89(
    const uint8_t* __restrict__ weight, int N_total, int row_offset, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out, bool is_sp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int nb64 = K >> 6;
  const int full_rows = N_total & ~7;
  const int total_jobs = n_rows * nb128;

  const int half64 = lane >> 4;        // 0 or 1 (which 64-elem block inside 128)
  const int sub16 = (lane >> 2) & 3;   // 0..3 (which 16-elem sub-block inside 64)
  const int l4 = lane & 3;             // 0..3 (4 elements = 2 bytes of packed E2M1 nibbles)

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int r_loc = job / nb128;
    const int b128 = job - r_loc * nb128;
    const int g_row = row_offset + r_loc;
    const int b64 = b128 * 2 + half64;

    uint8_t sb_u8 = 0u;
    uint16_t nib4 = 0u;
    if (g_row < N_total) {
      if (is_sp && g_row < full_rows) {
        const int mt = g_row >> 3;
        const int rj = g_row & 7;
        const uint8_t* td = weight + (static_cast<size_t>(mt) * nb64 + b64) * kNvfp4TileBytesAda;
        sb_u8 = __ldg(td + rj * 4 + sub16);
        nib4 = __ldg(reinterpret_cast<const uint16_t*>(td + 32 + rj * 32 + sub16 * 8) + l4);
      } else {
        const uint8_t* blk = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * nb64 * kNvfp4TileBytesAda +
               (static_cast<size_t>(g_row - full_rows) * nb64 + b64) * kNvfp4BlockBytesAda)
            : (weight + (static_cast<size_t>(g_row) * nb64 + b64) * kNvfp4BlockBytesAda);
        sb_u8 = __ldg(blk + sub16);
        nib4 = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + sub16 * 8) + l4);
      }
    }

    // 1-cycle HW UE4M3 -> f16x2 on sm_89+!
    const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sb_u8));
    const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));

    // Exact E2M1x4 -> 2x half2 (single 4-way HW PRMT + 2x cvt.rn.f16x2.e4m3x2 on sm_89!)
    uint32_t h01_u, h23_u;
    vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(nib4, h01_u, h23_u);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01_u));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23_u));

    const float v0 = f01.x * sc;
    const float v1 = f01.y * sc;
    const float v2 = f23.x * sc;
    const float v3 = f23.y * sc;

    // Warp-wide max across 128 elements -> single block-128 scale normalized to `kAdaFp8WgtPeak` (4.0f).
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float blk_sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8WgtPeak / amax) : 0.0f;

    const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    const int col = (b128 << 7) + (lane << 2);
    *reinterpret_cast<uint32_t*>(w_codes_out + static_cast<size_t>(r_loc) * K + col) =
        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
    if (lane == 0) {
      w_scales_out[static_cast<size_t>(b128) * static_cast<size_t>(n_rows) + r_loc] = blk_sc;
    }
  }
}

// Fuse `n_rows` of canonical `MXFP8` (`33 B` per 32 elems: 1B UE8M0 + 32B E4M3) into block-128 `FP8 E4M3` strip.
// Enables Ada sm_89 50L QAT Vision Tower & MXFP8 weights to run at full 660-733 TFLOPS FP8 TC!
static __global__ void __launch_bounds__(256, 4) k_fuse_mxfp8_to_e4m3_128_sm89(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int total_jobs = n_rows * nb128;

  const int sb32 = lane >> 3;       // 0..3 (which 32-elem MXFP8 block inside 128)
  const int l8 = lane & 7;          // 0..7 (4 E4M3 bytes per lane)

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int r_loc = job / nb128;
    const int b128 = job - r_loc * nb128;
    const uint8_t* blk = weight + static_cast<size_t>(r_loc) * rb +
                         static_cast<size_t>(b128 * 4 + sb32) * kMxfp8BlockBytesAda;
    const uint8_t e8m0 = __ldg(blk);
    const float sc = (e8m0 == 0xFFu)
                         ? 0.0f
                         : ((e8m0 == 0u) ? 5.877471754e-39f
                                         : __uint_as_float(static_cast<uint32_t>(e8m0) << 23));

    const uint8_t* p4 = blk + 1 + l8 * 4;
    const uint16_t raw01 = static_cast<uint16_t>(__ldg(p4 + 0)) | (static_cast<uint16_t>(__ldg(p4 + 1)) << 8);
    const uint16_t raw23 = static_cast<uint16_t>(__ldg(p4 + 2)) | (static_cast<uint16_t>(__ldg(p4 + 3)) << 8);
    const uint32_t h01 = vx::gpu::cvt_e4m3x2_to_f16x2_u32(raw01);
    const uint32_t h23 = vx::gpu::cvt_e4m3x2_to_f16x2_u32(raw23);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));

    const float v0 = f01.x * sc;
    const float v1 = f01.y * sc;
    const float v2 = f23.x * sc;
    const float v3 = f23.y * sc;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float blk_sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8WgtPeak / amax) : 0.0f;

    const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    const int col = (b128 << 7) + (lane << 2);
    *reinterpret_cast<uint32_t*>(w_codes_out + static_cast<size_t>(r_loc) * K + col) =
        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
    if (lane == 0) {
      w_scales_out[static_cast<size_t>(b128) * static_cast<size_t>(n_rows) + r_loc] = blk_sc;
    }
  }
}

// End-to-end adaptive L2-Resident `NVFP4 -> E4M3/128` Full-Rate Ada FP8 Prefill / Batched GEMM launcher.
// Automatically sizes strip rows to stay inside Ada's L2 cache (`plan_l2_strip_rows`) and pins
// quantized activations + weight strip in L2 (`AdaL2PersistGuard`).
template <typename OutSegT>
inline bool launch_ada_nvfp4_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* d_w, int N_total, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes, bool is_sp) {
  if (N_total <= 0 || K <= 0 || M < 16 || (K & 127) != 0 || !d_w || !d_scratch) return false;
  if (!d_x_f16 && !d_x_f32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(dev, stream);
  const AdaEnvConfig& env = cached_ada_env_config();
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                           tel.cc() >= 89 && tel.compiled_has_fp8)) {
    return false;
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  // Each row (activation or weight strip) uses K bytes of E4M3 codes + (K/128)*4 bytes of FP32 scales ~= K * 1.03125 B.
  const size_t w_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 16ull;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 32ull;
  const size_t min_w_need = w_row_bytes_est * static_cast<size_t>(std::min(N_total, 64)) + 1024ull;
  if (scratch_bytes <= min_w_need + a_row_bytes_est * 16ull) return false;

  // Adaptive M-chunking: keep quantized activations <= 50% of scratch so L2 weight strips always have ample headroom,
  // supporting arbitrarily large prefill chunks (M=4096+, K=16384+) cleanly within bounded scratch VRAM.
  const size_t l2_strip_want = (tel.l2_bytes > 0)
                                   ? (std::max<size_t>(size_t(2) * 1024 * 1024, tel.l2_bytes / size_t(4)) + size_t(2) * 1024 * 1024)
                                   : (size_t(8) * 1024 * 1024);
  const size_t w_reserve = std::min(scratch_bytes / 2, std::max(min_w_need, l2_strip_want));
  const size_t act_cap_b = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : (scratch_bytes / 2);
  int m_chunk = static_cast<int>(act_cap_b / a_row_bytes_est);
  if (m_chunk >= 128) m_chunk &= ~127;
  else if (m_chunk >= 64) m_chunk &= ~63;
  m_chunk = std::clamp(m_chunk, 16, M);

  const size_t a_codes_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t act_total_b = a_codes_b + a_scales_b;
  if (scratch_bytes <= act_total_b) return false;

  const size_t rem_bytes = scratch_bytes - act_total_b;
  const int n_strip_max = plan_l2_strip_rows(tel, env, N_total, 1, w_row_bytes_est, rem_bytes, 64);
  if (n_strip_max < 64 && n_strip_max < N_total) return false;

  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  uint8_t* a_codes = base;
  float* a_scales = reinterpret_cast<float*>(base + a_codes_b);
  uint8_t* w_codes = base + act_total_b;
  const size_t w_codes_b = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K));
  if (act_total_b + w_codes_b + static_cast<size_t>(n_strip_max) * nb128 * sizeof(float) > scratch_bytes) {
    return false;
  }
  float* w_scales = reinterpret_cast<float*>(w_codes + w_codes_b);

  // Pin L2 strip workspace (+ quantized activations) inside Ada's L2 cache.
  const size_t l2_ws = act_total_b + w_codes_b;
  AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Prefill, d_scratch, l2_ws);

  auto quant_act_chunk = [&](int m0, int mc) {
    const int act_grid = std::min(4096, (mc * nb128 + 7) / 8);
    if (d_x_f16 != nullptr) {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<half>",
          &k_quantize_act_e4m3_128_sm89<__half>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f16 + static_cast<size_t>(m0) * K, K, mc, K, a_codes, a_scales);
    } else {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<float>",
          &k_quantize_act_e4m3_128_sm89<float>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f32 + static_cast<size_t>(m0) * ldx, ldx, mc, K, a_codes, a_scales);
    }
  };

  if (N_total <= n_strip_max) {
    // Entire fused weight matrix fits in a single L2 strip -> fuse W once and stream M-chunks against it!
    const int fuse_grid = std::min(4096, (N_total * nb128 + 7) / 8);
    ada_launch_kernel_or_throw(
        "k_fuse_nvfp4_to_e4m3_128_sm89",
        &k_fuse_nvfp4_to_e4m3_128_sm89,
        dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
        d_w, N_total, 0, N_total, K, w_codes, w_scales, is_sp);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, N_total, K, 0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed NVFP4 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
    return true;
  }

  const int n_strips = (N_total + n_strip_max - 1) / n_strip_max;
  const int n_strip = std::min(n_strip_max, std::max(64, (((N_total + n_strips - 1) / n_strips) + 127) & ~127));
  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act_chunk(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += n_strip) {
      const int nr = std::min(n_strip, N_total - r0);
      const int fuse_grid = std::min(4096, (nr * nb128 + 7) / 8);
      ada_launch_kernel_or_throw(
          "k_fuse_nvfp4_to_e4m3_128_sm89",
          &k_fuse_nvfp4_to_e4m3_128_sm89,
          dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
          d_w, N_total, r0, nr, K, w_codes, w_scales, is_sp);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, nr, K, r0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed NVFP4 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
  }
  return true;
}

// End-to-end adaptive L2-Resident `MXFP8 -> E4M3/128` Full-Rate Ada FP8 GEMM (Vision Tower / MXFP8 layers).
template <typename OutSegT>
inline bool launch_ada_mxfp8_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* d_w, size_t rb, int N_total, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes) {
  if (N_total <= 0 || K <= 0 || M < 16 || (K & 127) != 0 || !d_w || !d_scratch) return false;
  if (!d_x_f16 && !d_x_f32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(dev, stream);
  const AdaEnvConfig& env = cached_ada_env_config();
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                           tel.cc() >= 89 && tel.compiled_has_fp8)) {
    return false;
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t w_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 16ull;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 32ull;
  const size_t min_w_need = w_row_bytes_est * static_cast<size_t>(std::min(N_total, 64)) + 1024ull;
  if (scratch_bytes <= min_w_need + a_row_bytes_est * 16ull) return false;

  const size_t l2_strip_want = (tel.l2_bytes > 0)
                                   ? (std::max<size_t>(size_t(2) * 1024 * 1024, tel.l2_bytes / size_t(4)) + size_t(2) * 1024 * 1024)
                                   : (size_t(8) * 1024 * 1024);
  const size_t w_reserve = std::min(scratch_bytes / 2, std::max(min_w_need, l2_strip_want));
  const size_t act_cap_b = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : (scratch_bytes / 2);
  int m_chunk = static_cast<int>(act_cap_b / a_row_bytes_est);
  if (m_chunk >= 128) m_chunk &= ~127;
  else if (m_chunk >= 64) m_chunk &= ~63;
  m_chunk = std::clamp(m_chunk, 16, M);

  const size_t a_codes_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t act_total_b = a_codes_b + a_scales_b;
  if (scratch_bytes <= act_total_b) return false;

  const size_t rem_bytes = scratch_bytes - act_total_b;
  const int n_strip_max = plan_l2_strip_rows(tel, env, N_total, 1, w_row_bytes_est, rem_bytes, 64);
  if (n_strip_max < 64 && n_strip_max < N_total) return false;

  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  uint8_t* a_codes = base;
  float* a_scales = reinterpret_cast<float*>(base + a_codes_b);
  uint8_t* w_codes = base + act_total_b;
  const size_t w_codes_b = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K));
  if (act_total_b + w_codes_b + static_cast<size_t>(n_strip_max) * nb128 * sizeof(float) > scratch_bytes) {
    return false;
  }
  float* w_scales = reinterpret_cast<float*>(w_codes + w_codes_b);

  AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Vision, d_scratch, act_total_b + w_codes_b);

  auto quant_act_chunk = [&](int m0, int mc) {
    const int act_grid = std::min(4096, (mc * nb128 + 7) / 8);
    if (d_x_f16 != nullptr) {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<half>",
          &k_quantize_act_e4m3_128_sm89<__half>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f16 + static_cast<size_t>(m0) * K, K, mc, K, a_codes, a_scales);
    } else {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<float>",
          &k_quantize_act_e4m3_128_sm89<float>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f32 + static_cast<size_t>(m0) * ldx, ldx, mc, K, a_codes, a_scales);
    }
  };

  if (N_total <= n_strip_max) {
    const int fuse_grid = std::min(4096, (N_total * nb128 + 7) / 8);
    ada_launch_kernel_or_throw(
        "k_fuse_mxfp8_to_e4m3_128_sm89",
        &k_fuse_mxfp8_to_e4m3_128_sm89,
        dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
        d_w, rb, N_total, K, w_codes, w_scales);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, N_total, K, 0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed MXFP8 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
    return true;
  }

  const int n_strips = (N_total + n_strip_max - 1) / n_strip_max;
  const int n_strip = std::min(n_strip_max, std::max(64, (((N_total + n_strips - 1) / n_strips) + 127) & ~127));
  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act_chunk(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += n_strip) {
      const int nr = std::min(n_strip, N_total - r0);
      const int fuse_grid = std::min(4096, (nr * nb128 + 7) / 8);
      ada_launch_kernel_or_throw(
          "k_fuse_mxfp8_to_e4m3_128_sm89",
          &k_fuse_mxfp8_to_e4m3_128_sm89,
          dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
          d_w + static_cast<size_t>(r0) * rb, rb, nr, K, w_codes, w_scales);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, nr, K, r0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed MXFP8 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
  }
  return true;
}

}  // namespace vx::arch::ada

#endif  // defined(__CUDACC__)
