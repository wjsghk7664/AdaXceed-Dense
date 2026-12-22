#pragma once
// 3-Way + VRAM-Gated GeGLU-Sparse Overlapped Hybrid Inference Engine for AmpereXceed-Dense v0.2 (`sm_86` / `sm_80`).
//
// Executes Gemma 4 & Multi-Family Dense Transformers across:
//   1. GPU Static VRAM (All Attention + Norms + INT8/FP16 SWA-Ring & Global KV Cache + Head + Static FFN + Optional GeGLU Router)
//   2. Stream-1 Double-Buffered Async PCIe H2D DMA (Overflow FFN DMA Slice -> Ping-Pong GPU Tensor Core Execution)
//   3. Dual-NUMA Memory-Controller Pinned `vpmaddubsw` INT8-AVX2 `CpuFfnPool` (Zero-Copy Mapped Host Join + ~80 ns Spin-Doorbell)
//
// Also natively executes:
//   - Chunked Prefill (`prefill()`) streaming ALL overflow FFN slices double-buffered over PCIe H2D into
//     `sm_86` `mma.m16n8k32` INT8 IMMA Tensor Cores (`0` CPU GEMM bottleneck during prefill!).
//   - Rollback-Free Speculative Tree Verification (`evaluate_tree()` + `commit_tree_path()`, `M = 1..32` nodes).
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "dense/engine/paged_kv.h"
#include "dense/model/dense_model.h"
#include "dense/model/lora.h"
#include "dense/plan/dense_planner.h"
#include "dense/ref/dense_ref.h"

namespace axd::fitq {
struct Fitq1DenseWeights;
}

namespace axd::engine {

inline constexpr int kMaxSpecWindow = 32;
inline constexpr int kPrefillChunkSize = 512;
inline constexpr int kMaxBatchSlots = 32;
inline constexpr int kMaxBatchTokens = 256;

struct EngineConfig {
  int device = 0;
  std::vector<int> devices;     // Optional Multi-GPU Pipeline Parallelism ordinals (empty = single `device`)
  int max_context = 4096;
  int max_slots = 1;            // Number of concurrent KV cache slots (1..32; >1 enables Continuous Batching)
  int paged_kv_pool_tokens = 0; // >0 with max_slots > 1 enables Dynamic Paged KV + Zero-Copy Radix Prefix Sharing
  int cpu_threads = 0;          // 0 = auto memory-controller NUMA physical cores
  bool exact_fp32_fitq = false; // true = exact FP32 rotated FITQ on GPU & CPU, false = fast Tensor Core / dp4a + vpmaddubsw
  bool allow_imma = true;       // true = use Volta sm_70 FP16 WMMA or Ampere sm_80+ INT8 IMMA Tensor Core for M >= 8 & Prefill
  bool force_wmma_fp16 = false; // true = force Volta sm_70 FP16 WMMA Tensor Core path even on sm_80+ (for kcheck parity)
  int kv_int8_override = -1;    // -1 = follow SplitPlan.opts.kv_fp8_or_q8, 0 = force FP16 KV, 1 = force INT8 KV
  bool kv_fp4 = false;          // true = NVFP4-E2M1 + FWHT-32 4-bit KV cache (-44.6% VRAM vs INT8, -72% vs FP16!)
  bool fast_bench_init = false; // true = skip transpose re-encoding when benchmarking synthetic full-31B footprint
  uint64_t reserved_vram_after_engine = 0;  // Optional VRAM reserved for post-init modules (e.g. VisionEncoder mmproj) so prefill max_batch doesn't starve them
  int prefill_superchunk_micro = 0;         // 0 = auto (`max_batch`), >0 = override micro-tile for Layer-First Super-Chunk tests
  std::vector<model::LoraAdapter> lora_adapters;  // Optional runtime LoRA adapters (`y += scale * B(Ax)`)
};

struct TreeWindow {
  // M <= kMaxSpecWindow candidate tokens. Node 0 is always the root (last unforwarded accepted token).
  // For m > 0, `parent[m]` is in `[0, m - 1]`.
  std::vector<int32_t> tokens;
  std::vector<int32_t> parent;
};

struct BatchSeqWindow {
  int slot_id = 0;               // [0 .. max_slots - 1]
  std::vector<int32_t> tokens;   // 1..kMaxSpecWindow tokens for this slot (1 = AR, >1 = speculative chain/tree)
  std::vector<int32_t> parent;   // empty = linear causal chain; else local parent[m] in [0, m - 1]
};

struct BatchSlotCommit {
  int slot_id = 0;
  std::vector<int32_t> accepted_nodes;  // local node indices [0 .. tokens.size() - 1]
};

struct BatchPrefillSlice {
  int slot_id = 0;                 // [0 .. max_slots - 1]
  std::span<const int32_t> tokens; // Prompt chunk tokens to prefill for this slot
  bool compute_logits = false;     // True iff this slice finishes the slot's prompt (only last token runs LM head!)
};

struct Top20Row {
  static constexpr int kK = 20;
  float vals[kK] = {};
  int32_t ids[kK] = {};
};

struct TopLogprobItem {
  int32_t id = 0;
  float logprob = 0.0f;
};

struct RowLogprobsResult {
  float chosen_logprob = 0.0f;
  std::vector<TopLogprobItem> top;
};

struct GpuLogitQuery {
  static constexpr int kMaxEdges = 64;
  int count = 0;
  int32_t row[kMaxEdges] = {};
  int32_t tok[kMaxEdges] = {};
};

struct GpuRowProbStats {
  float row_max[kMaxSpecWindow] = {};
  double row_Z[kMaxSpecWindow] = {};
  float edge_prob[GpuLogitQuery::kMaxEdges] = {};
};

struct GpuSparseSub {
  static constexpr int kMaxEntries = 64;
  int count = 0;
  int32_t ids[kMaxEntries] = {};
  float probs[kMaxEntries] = {};
};

struct EngineStats {
  uint64_t prefill_tokens = 0;
  double prefill_ms = 0.0;
  uint64_t decode_steps = 0;
  uint64_t decode_tokens = 0;
  double decode_ms = 0.0;
  int pf_pinned_layers = 0;
  int unpacked_i8_layers = 0;
  double last_step_cpu_ms = 0.0;
  double last_step_xwait_ms = 0.0;
};

struct SharedHeadView {
  int device = -1;
  const uint8_t* d_weight = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int n_vocab = 0;
  int n_embd = 0;
  bool fitq_sp = false;
  bool adapair_s8 = false;
  float scale2 = 1.0f;

  // Native FITQ 1.0 (`.fitq`) LM head view (valid when `is_fitq1 == true`):
  bool is_fitq1 = false;
  bool fitq1_is_plain8 = false;
  uint8_t fitq1_code = 0;
  const uint16_t* d_fitq1_s_row = nullptr;
  const uint32_t* d_fitq1_sign_in = nullptr;
  const uint32_t* d_fitq1_out_signs = nullptr;
  float fitq1_unit = 0.0f;
  int32_t fitq1_c256 = 0;
  int fitq1_rot_in = 1;
  int fitq1_rot_out = 1;
};

struct MultimodalEmbedSpan {
  int token_offset = 0;             // Start index inside `prompt_tokens`
  int num_tokens = 0;               // Number of consecutive placeholder tokens to overwrite
  const float* embeds_f32 = nullptr; // Host [num_tokens, n_embd] FP32 embeddings (already perception-normed)
  int hidden_size = 0;              // Must match target `spec.n_embd` when > 0
  size_t num_elems = 0;             // Total elements in `embeds_f32` buffer (>= num_tokens * n_embd when > 0)
};

using PrefillTapCallback = std::function<void(const uint16_t* d_taps_bf16, int start_pos, int num_tokens)>;

class EngineBackend;

class HybridDenseEngine {
 public:
  HybridDenseEngine(const ref::RawDenseWeights& weights,
                    const plan::SplitPlan& split_plan,
                    const EngineConfig& cfg = {});
  HybridDenseEngine(const fitq::Fitq1DenseWeights& weights,
                    const plan::SplitPlan& split_plan,
                    const EngineConfig& cfg = {});
  ~HybridDenseEngine();
  HybridDenseEngine(const HybridDenseEngine&) = delete;
  HybridDenseEngine& operator=(const HybridDenseEngine&) = delete;

  void reset_kv();
  void truncate_kv(int new_seq_len);
  bool can_reuse_kv_prefix(int prefix_len) const;
  int seq_len() const;
  int max_slots() const;
  void reset_slot_kv(int slot_id);
  void truncate_slot_kv(int slot_id, int new_seq_len);
  bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const;
  int slot_seq_len(int slot_id) const;
  int device() const;
  bool uses_int8_kv() const;
  bool uses_fp4_kv() const;
  bool uses_paged_kv() const;
  PagedKvStats paged_kv_stats() const;
  const model::DenseModelSpec& spec() const;
  const plan::SplitPlan& split_plan() const;
  const EngineStats& stats() const;

  // Dynamic Paged KV + Radix Prefix Sharing helpers (no-op / returns 0 when contiguous KV mode is active):
  // Prepares `slot_id` for `prompt_tokens`, returning zero-copy shared prefix token count (multiple of 16).
  int prepare_slot_prefix(int slot_id, std::span<const int32_t> prompt_tokens, bool allow_prefix_share = true);
  // Seals committed tokens into the Radix Prefix Cache for instant sharing with future concurrent requests.
  void commit_slot_prefix_tokens(int slot_id, std::span<const int32_t> tokens, bool cacheable = true);
  // Releases active references held by `slot_id` (leaving sealed blocks cached for LRU reuse).
  void release_slot_kv(int slot_id);

  // Extracts normalized final hidden-state embedding `[n_embd]` for `POST /v1/embeddings` (skips LM head!).
  void extract_embedding(std::span<const int32_t> tokens,
                         float* out_embd,
                         bool mean_pool = false,
                         bool l2_normalize = true);

  // Chunked prefill of `prompt_tokens[0 .. N-1]`. Leaves KV cache committed for all `N` tokens and returns
  // greedy next token (and optionally copies final token's `[n_vocab]` logits to `last_logits_out` if non-null).
  // Optional `mm_spans` inject pre-encoded multimodal embeddings directly into `inputs_embeds` after text embedding.
  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out = nullptr,
                  std::span<const MultimodalEmbedSpan> mm_spans = {},
                  bool keep_device_logits = false);

  // Slot-addressed chunked prefill into KV slot `slot_id` (`0 <= slot_id < max_slots()`).
  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out = nullptr,
                       std::span<const MultimodalEmbedSpan> mm_spans = {},
                       bool keep_device_logits = false);

  // True Batched Multi-Slot Prefill: packs multiple prefilling slot chunks (total tokens <= `max_batch_tokens()`)
  // into ONE single GPU forward pass (reads model weights ONCE for all concurrent prompts!).
  // Writes greedy next token to `argmax_out[i]` for every slice `i` with `compute_logits == true` (0 otherwise).
  // When `keep_device_logits == true`, packs logits of all `compute_logits == true` slices contiguously in
  // `d_logits_[0 .. n_finished - 1]` (in order of `slices`) and returns `n_finished`.
  int prefill_batch(std::span<const BatchPrefillSlice> slices,
                    int32_t* argmax_out,
                    bool keep_device_logits = false);

  // Maximum total tokens accepted by one `prefill_batch()` forward pass (`<= kPrefillChunkSize`).
  int max_batch_tokens() const;
  // True when the active backend implements native single-pass multi-slot batched prefill (`d_logits_` packed 0..n_fin-1).
  bool supports_batched_prefill() const;

  // Single-token decode step (`M = 1`): commits `token_id` at `seq_len()`, returns greedy argmax next token,
  // and optionally copies `[n_vocab]` logits to `logits_out`.
  int32_t decode_one(int32_t token_id, float* logits_out = nullptr, bool keep_device_logits = false);

  // Speculative Tree Window Verification (`M = 1..32`):
  // When `top20_out != nullptr`, computes exact GPU Top-20 `(val, id)` per node (`2.5 KB` D2H, zero full-vocab D2H!).
  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out = nullptr,
                     Top20Row* top20_out = nullptr,
                     bool keep_device_logits = false);

  // Multi-Sequence Batched Evaluation (`C` concurrent slots, total `M <= kMaxBatchTokens`):
  // Evaluates Pure AR (`1` token/slot) and/or Multi-Slot Speculative Windows (`2..32` tokens/slot) in ONE batched pass!
  // Writes per-token greedy argmax to `argmax_out[0 .. M-1]`. When `keep_device_logits` is true and `M <= max_logit_rows()`,
  // leaves scaled/raw logits resident on GPU for exact GPU sampling (`query_gpu_tree_probs` / `sample_gpu_residual_row` / `copy_logit_row`).
  void evaluate_batch(std::span<const BatchSeqWindow> windows,
                      int32_t* argmax_out,
                      bool keep_device_logits = false);

  // Commits accepted speculative/AR paths for all slots from the most recent `evaluate_batch()` call in ONE fused launch.
  void commit_batch_paths(std::span<const BatchSlotCommit> commits);

  // Maximum resident GPU logit rows available after `evaluate_batch(..., keep_device_logits=true)`.
  int max_logit_rows() const;

  // Query GPU softmax probabilities for an arbitrary contiguous slice `[row_offset .. row_offset + M)` of resident `d_logits_`.
  void query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                   const GpuLogitQuery& q, GpuRowProbStats& out,
                                   const uint64_t* const* row_masks = nullptr, int mask_words = 0);

  // Copies a single post-multiplier/post-softcap logit row (`n_vocab` floats) from resident GPU `d_logits_` via pinned staging.
  void copy_logit_row(int row, float* dst_host);

  // Exact GPU-side log-softmax logprob for `chosen_tok` + top-K (`0..20`) logprobs on resident `d_logits_` row (`~200 B` D2H!).
  RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k);

  // Exact GPU-side softmax normalization & edge probability lookup on resident `d_logits_` (`~384 B` D2H, zero full-vocab copy!).
  // Optional `row_masks[m]` points to `mask_words` uint64 bitset words of grammar-allowed tokens for node `m`.
  void query_gpu_tree_probs(int M, float temperature, float min_p,
                            const GpuLogitQuery& q, GpuRowProbStats& out,
                            const uint64_t* const* row_masks = nullptr, int mask_words = 0);

  // Exact GPU-side probability lookup for up to 64 arbitrary token IDs on a single row (for SpecInfer multi-branch backup residual Z).
  void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                               float row_max, double row_Z,
                               const int32_t* tok_ids, int n_toks, float* probs_out,
                               const uint64_t* row_mask = nullptr, int mask_words = 0);

  // Exact GPU-side SpecInfer residual categorical sampler (`max(0, p(v) - sub(v))`, fallback to `p(v)` if residual <= 1e-12; `4 B` D2H!).
  int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                  float row_max, double row_Z,
                                  const GpuSparseSub& sub, double u_rand,
                                  const uint64_t* row_mask = nullptr, int mask_words = 0);

  // True when Target's output-head GPU matches `draft_device`, enabling zero-D2H dense residual sampling (`max(0, p - q)` on GPU).
  bool supports_gpu_dense_residual(int draft_device) const;

  // Exact GPU-side SpecInfer dense residual categorical sampler (`max(0, p_target(v) - q_draft(v))`; `4 B` D2H!).
  int32_t sample_gpu_dense_residual_row(int row, const float* d_draft_row,
                                        float draft_mult, float draft_softcap,
                                        float draft_row_max, double draft_row_Z,
                                        float temperature, float min_p,
                                        float target_row_max, double target_row_Z,
                                        double u_rand,
                                        const uint64_t* row_mask = nullptr, int mask_words = 0);

  // Commits the accepted chain `accepted_nodes[0 .. K-1]` from the most recent `evaluate_tree()` call into canonical KV slots.
  void commit_tree_path(std::span<const int32_t> accepted_nodes);

  // Overlaps Layer-0 Async PCIe H2D DMA slab prefetch behind DFlash-2 drafting (`0 ms` exposed Layer-0 PCIe latency!).
  void prefetch_layer0_dma();

  // Configures 0-indexed target layer exit taps (e.g. `{1, 12, 23, 35, 46, 57}` for Gemma 4 31B DFlash).
  void configure_target_taps(std::span<const int32_t> layer_ids, PrefillTapCallback on_prefill_chunk = {});

  // Device pointer to `[M, num_taps * n_embd]` BF16 (`uint16_t`) concatenated hidden states from the last step.
  const uint16_t* tap_buffer_bf16() const;
  int tap_concat_dim() const;

  // Read-only VRAM LM head view & raw host token embedding helper for zero-duplicate DFlash sharing.
  SharedHeadView shared_output_head() const;
  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const;

 private:
  std::unique_ptr<EngineBackend> backend_;
};

}  // namespace axd::engine
