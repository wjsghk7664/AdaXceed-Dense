#pragma once
// CUDA backend hook for Qwen4 / Qwen3-VL ViT vision encoding.
// Declared host-only so vxhost has zero dependency on CUDA; vxcuda registers the implementation.
#include <cstdint>
#include <string>
#include <vector>

namespace vx::vision {

enum class VisionArch : uint8_t {
  Qwen4VL = 0,
  Gemma4 = 1,
};

struct VisionLayerWeights {
  // Compact FP16 row-major linear weights [out, in] + FP32 biases/norms.
  std::vector<uint16_t> qkv_w;   // [3*H, H]
  std::vector<float> qkv_b;      // [3*H] (Qwen4VL only)
  std::vector<uint16_t> out_w;   // [H, H]
  std::vector<float> out_b;      // [H] (Qwen4VL only)
  std::vector<float> ln1_w;      // [H] (Qwen4VL: ln1_w; Gemma4: input_norm)
  std::vector<float> ln1_b;      // [H] (Qwen4VL only)
  std::vector<float> ln2_w;      // [H] (Qwen4VL: ln2_w; Gemma4: pre_ffn_norm)
  std::vector<float> ln2_b;      // [H] (Qwen4VL only)
  std::vector<uint16_t> up_w;    // [FF, H] (Qwen4VL) or [2*FF, H] fused [gate; up] (Gemma4)
  std::vector<float> up_b;       // [FF] (Qwen4VL only)
  std::vector<uint16_t> dn_w;    // [H, FF]
  std::vector<float> dn_b;       // [H] (Qwen4VL only)
  // Gemma 4 Vision extra RMSNorm weights (empty on Qwen4VL)
  std::vector<float> post_attn_norm_w;  // [H]
  std::vector<float> post_ffn_norm_w;   // [H]
  std::vector<float> q_norm_w;          // [d_head]
  std::vector<float> k_norm_w;          // [d_head]
};

struct VisionCudaRequest {
  VisionArch vision_arch = VisionArch::Qwen4VL;
  int device = 0;
  int n_patches = 0;
  int n_merged = 0;
  int grid_h = 0;      // Gemma 4 spatial pooler height (in patches)
  int grid_w = 0;      // Gemma 4 spatial pooler width (in patches)
  int pool_k = 3;      // Gemma 4 spatial pooling kernel size
  int n_layer = 0;
  int hidden = 0;      // 1152
  int n_head = 0;      // 16
  int d_head = 0;      // 72
  int inter = 0;       // 4304
  int merge_dim = 0;   // 4608 (= hidden * merge_size^2) for Qwen4VL
  int out_dim = 0;     // 2048 (Qwen4) or 2816 (Gemma 4 26B-A4B)
  int patch_dim = 0;   // 768 (= 3 * 16 * 16)
  float ln_eps = 1e-6f;
  bool use_gelu_tanh = true;

  // Inputs (host pointers):
  const float* patches = nullptr;      // [n_patches, patch_dim] FP32
  const float* pos_emb = nullptr;      // [n_patches, hidden] FP32
  const float* rope_cos = nullptr;     // Qwen4VL: [n_patches, d_head/2]; Gemma4: [n_patches, d_head]
  const float* rope_sin = nullptr;     // Qwen4VL: [n_patches, d_head/2]; Gemma4: [n_patches, d_head]

  // Weights (host pointers):
  const uint16_t* patch_w = nullptr;   // [hidden, patch_dim] FP16 (W0 + W1 for still images)
  const float* patch_b = nullptr;      // [hidden] FP32 (optional on Gemma 4)
  const VisionLayerWeights* layers = nullptr;  // [n_layer]
  const float* post_ln_w = nullptr;    // [hidden] FP32 (optional)
  const float* post_ln_b = nullptr;    // [hidden] FP32 (optional)
  const uint16_t* mm0_w = nullptr;     // Qwen4VL: [merge_dim, merge_dim] FP16
  const float* mm0_b = nullptr;        // Qwen4VL: [merge_dim] FP32
  const uint16_t* mm2_w = nullptr;     // Qwen4VL: [out_dim, merge_dim] FP16; Gemma4: [out_dim, hidden] FP16
  const float* mm2_b = nullptr;        // Qwen4VL: [out_dim] FP32 (optional on Gemma 4)
  const float* std_bias = nullptr;     // Gemma 4 optional [hidden] FP32
  const float* std_scale = nullptr;    // Gemma 4 optional [hidden] FP32

  // Output (host buffer pre-allocated to [n_merged * out_dim] FP32):
  float* out_embeds = nullptr;
};

using CudaVisionForwardFn = bool (*)(const VisionCudaRequest& req, std::string* err_out);

// Registered by vxcuda (vision_cuda.cu). Returns true if CUDA executed the forward pass;
// returns false (populating err_out) if CUDA is unavailable or VRAM is exhausted so the caller
// can cleanly fall back to multi-threaded CPU FP32 without crashing.
void register_cuda_vision_forward(CudaVisionForwardFn fn);
CudaVisionForwardFn get_cuda_vision_forward();

#ifdef VX_HAVE_CUDA
// Implemented in src/vision/vision_cuda.cu (vxcuda). Calling this guarantees MSVC/LD pulls in vision_cuda.cu.obj.
void init_cuda_vision_backend();
#endif

}  // namespace vx::vision
