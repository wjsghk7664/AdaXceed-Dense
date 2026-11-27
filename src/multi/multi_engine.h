#pragma once
// Multi-card pipeline: one engine per card, each over a contiguous range of model layers (PP:
// the split is chosen at start-up and fixed while running). Same calls as gpu::Engine, so the CLI's run / check /
// bench code drives either (src/cli/vx_gpu_cmd.cpp).
//   - every window goes through every stage in order; stage K's graph waits on the device for stage K-1's HC streams
//     (src/multi/engine_track.cuh), so the host launches all stages back to back and waits once per stage
//   - each stage has its own expert market (S3 track: VRAM cache of its layers' experts, pinned RAM pool, CPU lane on
//     the CPUs given to it, demand pulls over its own card's link) - the cards' VRAM together is the expert market,
//     each card fetching over its own link
//   - request slots, positions and histories are kept by every stage alike (each engine advances its own copy)
#include <cctype>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/engine.h"
#include "multi/stage.h"

namespace vx::multi {

enum class ParallelMode {
  Auto = 0,
  Pipeline = 1,  // PP: contiguous layer ranges across cards (default on PCIe Gen3 / narrow links / offloading)
  TpEp = 2,      // TP+EP: replicated dense/KV + disjoint [ep_lo, ep_hi) experts + P2P MoE all-reduce (NVLink / >=50 GB/s P2P + full VRAM)
  Hybrid = 3     // Hybrid PP + terminal TP+EP: asymmetric prefix PP stages feeding a terminal NVLink TP+EP group
};

inline std::optional<ParallelMode> try_parse_parallel_mode(std::string_view sv) {
  std::string s(sv);
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "auto") return ParallelMode::Auto;
  if (s == "pp" || s == "pipeline") return ParallelMode::Pipeline;
  if (s == "tp_ep" || s == "tpep" || s == "tp-ep") return ParallelMode::TpEp;
  if (s == "hybrid" || s == "pp_tpep" || s == "pp-tpep" || s == "hybrid_tpep") return ParallelMode::Hybrid;
  return std::nullopt;
}

inline bool try_parse_parallel_mode(std::string_view sv, ParallelMode& out) {
  if (const auto r = try_parse_parallel_mode(sv)) {
    out = *r;
    return true;
  }
  return false;
}

inline bool try_parse_parallel_mode(std::string_view sv, ParallelMode* out) {
  if (const auto r = try_parse_parallel_mode(sv)) {
    if (out) *out = *r;
    return true;
  }
  return false;
}

inline const char* parallel_mode_name(ParallelMode m) {
  switch (m) {
    case ParallelMode::Auto: return "auto";
    case ParallelMode::Pipeline: return "pp";
    case ParallelMode::TpEp: return "tp_ep";
    case ParallelMode::Hybrid: return "hybrid";
  }
  return "pp";
}

struct StageSpec {
  int device = 0;                 // CUDA runtime index
  int layer_begin = 0, layer_end = 0;
  int ep_rank = 0;                // TP+EP rank [0, ep_world)
  int ep_world = 1;               // TP+EP world size (1 = PP / single-stage)
  std::string s3_cpus;            // the stage's S3 CPU lane ("" = S3's default: the card's NUMA node)
  std::vector<int> load_cpus;     // load threads (empty = Config::load_cpus)
  double expert_vram_gb = -1;     // expert cache of the stage (< 0 = what is left on its card)
  // S2 prepares the local Tree buffers (and MTP on the last stage only) before MultiEngine construction.
  // S1's Config carries the owner into on_load before graph capture; the attachment never owns an Engine.
  std::shared_ptr<spec::StageAttachment> spec_stage;
  double expert_ram_gb = -1;      // explicit per-stage expert pool cap; negative inherits the base/S3 option
  uint64_t card_vram = 0;         // effective per-stage card VRAM budget (0 = physical g.vram_total)
  bool sim_vram_applied = false;  // true when card_vram was capped by VX_SIM_STAGE_VRAM_GB / VX_SIM_VRAM_GB
};

struct PipelineConfig {
  gpu::Config base;               // shared options; base.popularity and an S3 q2_mask are in model layer numbers
  std::vector<StageSpec> stages;
  ParallelMode mode = ParallelMode::Pipeline;
  int tp_stage_begin = -1;        // Hybrid mode: index of first terminal TP+EP rank (prefix stages are [0, tp_stage_begin))
  double load_gap_s = 0;          // pause between two stages' loads (big loads on several cards are staggered)
  double stop_gap_s = 0;          // pause between two stages' teardowns
  std::string link = "auto";      // stage links: auto (P2P where the cards allow it, else the host mailbox), p2p, host
};

class MultiEngine {
 public:
  MultiEngine(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const PipelineConfig& c);
  ~MultiEngine();
  MultiEngine(const MultiEngine&) = delete;
  MultiEngine& operator=(const MultiEngine&) = delete;

  void begin_close();  // nonblocking: seal every stage before waiting on any
  void close();        // explicit error-reporting close; idempotent after success

  int open_request();
  void close_request(int req);
  int position(int req) const;
  bool paged_kv_enabled() const;
  int kv_free_pages() const;
  int kv_total_pages() const;
  int kv_pages_needed(int req, int end_pos, int write_from_pos = -1) const;
  void step(const std::vector<gpu::StepRow>& rows, std::vector<int32_t>& next, std::vector<std::vector<float>>* logits, bool timed = false);
  void run_window(const gpu::WindowIn& w, gpu::StepOut& out, bool timed = false);
  void run_windows(const std::vector<gpu::WindowIn>& ws, std::vector<gpu::StepOut>& outs, bool timed = false);

  std::string load_report() const;
  std::string io_report() const;
  std::vector<gpu::LayerTime> layer_times() const;   // model layer order (the stages' layers one after the other)
  std::vector<gpu::Counters> counters() const;       // model layer order
  void reset_counters();
  const kern::Registry& registry() const;            // the first stage's
  double load_seconds() const;
  int timed_steps() const;
  double head_us() const;                            // the last stage's head
  double window_gap_us() const;                      // not defined across cards: 0 (see stage_report)
  const kern::CardKey& card() const;                 // the first stage's
  std::vector<float> dump_kv(int req, int n) const;  // not offered for pipelines
  uint64_t resident_expert_bytes() const;
  uint64_t ram_expert_bytes() const;

  // S4 prefill workspace lending across all stages (~1.8 GB per card reclaimed into dynamic VRAM experts during decode).
  uint64_t release_prefill_workspace();
  void acquire_prefill_workspace();

  bool is_tp_ep() const { return cfg_.mode == ParallelMode::TpEp && st_.size() > 1; }
  bool is_hybrid() const {
    return cfg_.mode == ParallelMode::Hybrid && cfg_.tp_stage_begin > 0 &&
           static_cast<size_t>(cfg_.tp_stage_begin) < st_.size() &&
           (st_.size() - static_cast<size_t>(cfg_.tp_stage_begin)) > 1;
  }
  bool has_tp_ep() const { return is_tp_ep() || is_hybrid(); }
  size_t tp_begin() const { return is_tp_ep() ? 0 : (is_hybrid() ? static_cast<size_t>(cfg_.tp_stage_begin) : st_.size()); }
  size_t tp_world() const { return has_tp_ep() ? (st_.size() - tp_begin()) : 1; }
  bool tp_ep_host_link() const { return tp_ep_host_link_; }
  size_t n_pw_stages() const { return is_hybrid() ? (tp_begin() + 1) : (is_tp_ep() ? 1 : st_.size()); }
  size_t n_stages() const { return st_.size(); }
  gpu::Engine& stage(size_t k) { return *st_[k]; }
  void tp_run(const std::function<void(size_t)>& fn) const;
  const PipelineConfig& config() const { return cfg_; }
  // Per stage since the last call: windows, idle wait for the previous stage, receive copy, own work, send; plus the
  // pipeline's wall time per window measured on the host (launch of stage 0 -> last stage done).
  std::string stage_report(bool reset = true);

 private:
  struct TpLaunchPool;
  std::unique_ptr<TpLaunchPool> tp_pool_;
  PipelineConfig cfg_;
  bool closing_ = false, closed_ = false, tp_ep_host_link_ = false;
  std::vector<std::unique_ptr<gpu::Engine>> st_;
  std::vector<std::string> tmp_files_;
  std::string tier_stats_path_;
  std::vector<std::string> stage_tier_stats_files_;
  double t_load_ = 0;
  double host_window_us_ = 0;
  uint64_t host_windows_ = 0;
};

// TP+EP peer binding & runtime verification (implemented in src/multi/engine_track.cuh).
void link_tp_ep_stages(const std::vector<gpu::Engine*>& stages, bool host_mailbox);
void link_tp_ep_stages(const std::vector<std::unique_ptr<gpu::Engine>>& stages, bool host_mailbox);
std::string check_tp_ep_links(const std::vector<gpu::Engine*>& stages);
std::string check_tp_ep_links(const std::vector<std::unique_ptr<gpu::Engine>>& stages);
void link_pp_to_tpep(gpu::Engine& from, const std::vector<gpu::Engine*>& dsts);
std::string check_pp_to_tpep(gpu::Engine& from, const std::vector<gpu::Engine*>& dsts);
void bind_tp_ep_logits(MultiEngine& me, float* s2_logits);
void bind_tp_ep_mtp_logits(MultiEngine& me, float* s2_mtp_logits);

// "B1,B2,.." -> stage layer ranges over n_layer layers ([0, B1), [B1, B2), .., [Bk, n_layer)).
std::vector<std::pair<int, int>> parse_split(const std::string& s, int n_layer, int n_stages);

}  // namespace vx::multi
