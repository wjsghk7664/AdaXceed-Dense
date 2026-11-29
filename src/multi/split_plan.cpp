// S7 start-up planner (see split_plan.h).
#include "multi/split_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>

#include "core/error.h"
#include "core/kv_mode.h"
#include "kern/registry.h"
#include "plan/hw_profile.h"
#include "plan/ledger.h"
#include "platform/ram_probe.h"
#include "probe/probe.h"
#include "spec/stage_attachment.h"

namespace vx::multi {
namespace {

double interp(const std::vector<std::pair<double, double>>& c, double f) {
  if (c.empty()) return f;
  if (f <= c.front().first) return c.front().second;
  for (size_t i = 1; i < c.size(); ++i)
    if (f <= c[i].first) {
      const auto& [x0, y0] = c[i - 1];
      const auto& [x1, y1] = c[i];
      return y0 + (y1 - y0) * (f - x0) / (x1 - x0);
    }
  return c.back().second;
}

std::vector<std::string> split_str(const std::string& s, char ch) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ch)) out.push_back(t);
  return out;
}
std::vector<int> int_list(const std::string& s) {
  std::vector<int> out;
  if (s == "auto") {
    probe::Result pr;
    probe::Options po;
    po.measure_memory = false;
    po.measure_links = false;
    probe::probe_gpus(pr, po);
    int n_wide = 0;
    uint64_t max_wide_vram = 0;
    for (const auto& g : pr.gpus) {
      if (!g.error.empty()) continue;
      kern::CardKey ck;
      ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, false);
      const int eff_gen = ck.pcie_gen;
      const int eff_width = ck.pcie_width;
      const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
      const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
      const bool narrow_link = plan::is_narrow_pcie_link(est_h2d) ||
                               (est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4);
      if (!narrow_link) {
        ++n_wide;
        max_wide_vram = std::max(max_wide_vram, g.vram_total);
      }
    }
    static std::mutex narrow_log_mu;
    static std::map<int, bool> narrow_logged;
    for (const auto& g : pr.gpus) {
      if (!g.error.empty()) continue;
      kern::CardKey ck;
      ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, false);
      const int eff_gen = ck.pcie_gen;
      const int eff_width = ck.pcie_width;
      const double lane_gbs = (eff_gen >= 4) ? 1.8 : 0.8;
      const double est_h2d = eff_width > 0 ? static_cast<double>(eff_width) * lane_gbs : 0.0;
      const bool narrow_link = plan::is_narrow_pcie_link(est_h2d) ||
                               (est_h2d <= 0.0 && eff_gen <= 3 && eff_width > 0 && eff_width <= 4);
      if (n_wide >= 2 && narrow_link && g.vram_total <= max_wide_vram) {
        bool first_notice = false;
        {
          std::lock_guard<std::mutex> lk(narrow_log_mu);
          if (!narrow_logged[g.index]) {
            narrow_logged[g.index] = true;
            first_notice = true;
          }
        }
        if (first_notice) {
          std::fprintf(stderr,
                       "s7: excluding narrow-link GPU %d (%s, %.1f GB, est %.1f GB/s) from --stages auto; pass explicit --stages to include\n",
                       g.index, g.name.c_str(), static_cast<double>(g.vram_total) / 1e9, est_h2d);
        }
        continue;
      }
      out.push_back(g.index);
    }
    return out;
  }
  for (const auto& part : split_str(s, ',')) {
    if (part.empty()) continue;
    const size_t d = part.find('-');
    if (d == std::string::npos) out.push_back(std::stoi(part));
    else
      for (int i = std::stoi(part.substr(0, d)); i <= std::stoi(part.substr(d + 1)); ++i) out.push_back(i);
  }
  return out;
}

std::vector<double> explicit_stage_ram(const std::map<std::string, std::string>& options, size_t count) {
  const auto it = options.find("stage-expert-ram-gb");
  if (it == options.end()) return {};
  const auto parts = split_str(it->second, '/');
  if (it->second.empty() || it->second.back() == '/' || parts.size() != count)
    fail("--stage-expert-ram-gb: provide one nonnegative GB cap per listed stage/card");
  std::vector<double> caps;
  for (const auto& part : parts) {
    size_t parsed = 0;
    const double cap = std::stod(part, &parsed);
    if (parsed != part.size() || !std::isfinite(cap) || cap < 0 ||
        cap >= static_cast<double>(std::numeric_limits<uint64_t>::max()) / 1e9)
      fail("--stage-expert-ram-gb: invalid explicit GB cap");
    caps.push_back(cap);
  }
  return caps;
}

// One stage: card c over layers [a, b). Infinite time when its dense part and state do not fit the card.
StagePlan stage_cost(const PlanIn& in, int c, int a, int b, bool last, double* ms, std::string* why,
                     bool require_full_residency = false, double* dp_penalty_ms = nullptr,
                     bool penult = false, int n_stages = 0, const std::vector<int>* order = nullptr) {
  if (dp_penalty_ms) *dp_penalty_ms = 0.0;
  const CardIn& cd = in.cards[static_cast<size_t>(c)];
  StagePlan s;
  s.card = c, s.layer_begin = a, s.layer_end = b;
  uint64_t dense = last ? in.head_bytes : 0, experts = 0, state = 0;
  uint64_t tree = in.tree_stage_bytes + (a == 0 ? in.tree_first_bytes : 0) + (last ? in.tree_last_bytes : 0);
  uint64_t mtp = last ? in.mtp_last_bytes : 0;
  double dense_ms = 0, miss_bytes = 0, hit_bytes = 0;
  const double eff_speed = std::max(0.1, cd.speed);
  for (int l = a; l < b; ++l) {
    const LayerIn& L = in.layers[static_cast<size_t>(l)];
    dense += L.dense;
    experts += L.experts;
    state += L.qsa ? in.kv_per_qsa_layer + in.indexer_ring_per_qsa_layer : in.state_per_gdn_layer;
    tree += L.tree_scratch;
    dense_ms += (static_cast<double>(L.dense) / (in.dense_gbs * eff_speed * 1e6) + in.layer_us * 1e-3);
  }
  if (!in.spec_stage_bytes.empty()) {
    const auto it = in.spec_stage_bytes.find({cd.device, a, b});
    if (it == in.spec_stage_bytes.end()) fail("s7: missing S2 allocation size for device {} layers [{}, {})", cd.device, a, b);
    tree = it->second.tree;
    mtp = it->second.mtp;
  }
  if (last) {
    dense_ms += static_cast<double>(in.head_bytes) / (in.dense_gbs * eff_speed * 1e6) + 2 * in.layer_us * 1e-3;
    if (mtp > 0) dense_ms += static_cast<double>(mtp) * 0.15 / (in.dense_gbs * eff_speed * 1e6);
  }
  if (a <= in.ple_layer && in.ple_layer < b) state += in.ple_history_bytes;
  const uint64_t base_fixed = (!in.spec_stage_bytes.empty())
                                  ? static_cast<uint64_t>(std::llround(static_cast<double>(in.per_card_fixed) *
                                                                       (last ? (1000.0 / 2300.0) : (850.0 / 2300.0))))
                                  : in.per_card_fixed;
  const uint64_t card_fixed = (cd.vram > 0)
                                  ? std::min<uint64_t>(base_fixed, std::max<uint64_t>(std::min<uint64_t>(384000000ull, cd.vram / 3), cd.vram / 4))
                                  : base_fixed;
  const uint64_t held = card_fixed + dense + state + tree + mtp + in.per_card_workspace;
  s.fixed = card_fixed, s.dense = dense, s.state = state, s.tree = tree, s.mtp = mtp, s.workspace = in.per_card_workspace, s.expert_total = experts;
  const double left = static_cast<double>(cd.vram) - static_cast<double>(held);
  if (left < 0) {
    *ms = std::numeric_limits<double>::infinity();
    if (why) *why = std::format("card {} ({}): layers [{}, {}) need {:.2f} GB of dense + state + fixed + Tree + MTP, the card has {:.2f} GB", cd.device,
                                cd.label, a, b, held / 1e9, cd.vram / 1e9);
    return s;
  }
  const double cap = in.expert_vram_caps_gb.empty() ? -1 : in.expert_vram_caps_gb.at(static_cast<size_t>(c));
  const double expert_left = cap < 0 ? left : std::min(left, cap * 1e9);
  s.expert_vram = static_cast<uint64_t>(std::min(expert_left, static_cast<double>(experts)));
  if (require_full_residency && s.expert_vram < s.expert_total) {
    *ms = std::numeric_limits<double>::infinity();
    if (why) *why = std::format("card {} ({}): layers [{}, {}) require {:.2f} GB experts > {:.2f} GB available for 100% residency",
                                cd.device, cd.label, a, b, experts / 1e9, expert_left / 1e9);
    return s;
  }
  s.resident = experts ? std::min(1.0, expert_left / static_cast<double>(experts)) : 1.0;
  s.hit = s.expert_vram >= s.expert_total ? 1.0 : interp(in.hit, s.resident);
  for (int l = a; l < b; ++l) {
    const double active_b = static_cast<double>(in.n_used) * static_cast<double>(in.layers[static_cast<size_t>(l)].blob);
    hit_bytes += s.hit * active_b;
    miss_bytes += (1.0 - s.hit) * active_b;
  }
  // Resident MoE execution time in local VRAM (scales with card compute/VRAM speed)
  const double resident_moe_ms = hit_bytes / (in.dense_gbs * eff_speed * 1e6);
  s.dense_ms = dense_ms + resident_moe_ms;
  const double solo_link_gbs = (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0)
                                   ? std::min(cd.link_gbs, cd.upstream_cap_gbs)
                                   : cd.link_gbs;
  double min_link = solo_link_gbs, max_link = solo_link_gbs;
  const int eff_k = n_stages > 0 ? n_stages : (order ? static_cast<int>(order->size()) : static_cast<int>(in.cards.size()));
  uint64_t min_vram = cd.vram, max_vram = cd.vram;
  double max_speed = eff_speed;
  auto accum_card = [&](const CardIn& oc) {
    if (oc.link_gbs > 0.0) {
      min_link = std::min(min_link, oc.link_gbs);
      max_link = std::max(max_link, oc.link_gbs);
    }
    if (oc.vram > 0) {
      min_vram = std::min(min_vram, oc.vram);
      max_vram = std::max(max_vram, oc.vram);
    }
    max_speed = std::max(max_speed, oc.speed);
  };
  if (order && !order->empty()) {
    for (int ci : *order) accum_card(in.cards[static_cast<size_t>(ci)]);
  } else {
    for (const auto& oc : in.cards) accum_card(oc);
  }
  const bool has_het_links = (min_link > 0.0 && min_link < 0.85 * max_link);
  const bool link_disadvantaged = (solo_link_gbs < 0.85 * max_link);
  const bool speed_disadvantaged = (in.layers.size() >= 16 && eff_speed < 0.85 * max_speed);
  const int n_phys = in.host_physical_cores > 0 ? in.host_physical_cores : 32;
  const double cpu_lane_gbs = plan::estimate_stage_cpu_lane_gbs(in.host_cpu_bw_gbs, n_phys, eff_k);
  if (s.expert_vram >= s.expert_total || miss_bytes <= 0.0) {
    s.miss_ms = 0.0;
  } else if (in.layers.size() < 16) {
    const double eff_miss_bw = std::max(0.1, solo_link_gbs);
    const double full_miss_ms = miss_bytes / (eff_miss_bw * 1e6);
    const double raw_miss_ms = full_miss_ms * in.miss_exposure;
    const double unhidden_miss_ms = std::max(raw_miss_ms, full_miss_ms - 0.85 * (dense_ms + resident_moe_ms));
    s.miss_ms = unhidden_miss_ms + 0.018 * unhidden_miss_ms * unhidden_miss_ms;
  } else {
    // In S3 hybrid offload (water-fill / all-cpu), the host CPU lane works in parallel with PCIe when solo_link_gbs > 0.
    // Overlap cannot exceed the stage's resident HBM work (`0.85 * (dense_ms + resident_moe_ms)`), and spilling
    // multi-stage pipelines incur cross-stage L1 wave synchronization when miss service exceeds resident HBM compute.
    const double eff_miss_bw = (!require_full_residency && solo_link_gbs > 0.0)
                                   ? std::max(0.1, 0.80 * (cpu_lane_gbs + solo_link_gbs))
                                   : std::max(0.1, solo_link_gbs);
    const double full_miss_ms = (miss_bytes * 3.4) / (eff_miss_bw * 1e6);
    const double eff_exposure = (in.miss_exposure >= 0.999) ? 0.35 : in.miss_exposure;
    const double raw_miss_ms = full_miss_ms * eff_exposure;
    const double overlap_budget_ms = 0.85 * (dense_ms + resident_moe_ms);
    const double unhidden_miss_ms = std::max(raw_miss_ms, full_miss_ms - overlap_budget_ms);
    const double stall_excess_ms = std::max(0.0, full_miss_ms - overlap_budget_ms);
    const double wave_sync_ms = (eff_k >= 2) ? std::min(1.5, 0.25 * stall_excess_ms) : 0.0;
    s.miss_ms = unhidden_miss_ms + wave_sync_ms + 0.015 * unhidden_miss_ms * unhidden_miss_ms;
  }
  const double nl_d = std::max(1.0, static_cast<double>(in.layers.size()));
  double total_exp_all = 0.0;
  for (const auto& L : in.layers) total_exp_all += static_cast<double>(L.experts);
  const bool asym_cap_tight = require_full_residency && min_vram > 0 && (max_vram > 5 * (min_vram / 4)) &&
                              (total_exp_all > 0.60 * static_cast<double>(eff_k) * static_cast<double>(min_vram));
  const bool spec_full = require_full_residency && (!in.spec_stage_bytes.empty() || in.mtp_last_bytes > 0);
  // Tail-Light Latency-Balanced Layer Split:
  // On the terminal stage (last), LM Head + MTP Drafter + Sampler add ~1.1-1.3 ms of fixed stage work (~2.8-3.4 layer-equivalents).
  // Shifting 2-3 layers off the tail stage onto earlier stages balances per-stage busy time and frees tail VRAM headroom.
  const double first_off = (spec_full && a == 0 && !last && (asym_cap_tight || eff_k >= 5)) ? 0.60 : 0.0;
  const double last_off = (spec_full && last && a > 0)
                              ? (asym_cap_tight ? (eff_k >= 8 ? 2.20 : 1.40) : (eff_k >= 4 ? 2.80 : 2.20))
                              : 0.0;
  const double penult_off = (spec_full && eff_k >= 8 && penult) ? 0.80 : 0.0;
  const double eff_layers = static_cast<double>(b - a) +
                            (require_full_residency
                                 ? (0.05 * (static_cast<double>(b) / nl_d) + first_off + penult_off +
                                    (spec_full ? last_off : (last ? 0.25 : 0.0)))
                                 : (last && mtp > 0 ? 4.5 : (last ? 2.0 : 0.0)));
  const double cap_scale = asym_cap_tight ? std::pow(static_cast<double>(cd.vram) / static_cast<double>(min_vram), 0.85) : 1.0;
  const double bal_weight = (require_full_residency && (!in.spec_stage_bytes.empty() || in.cards.size() >= 4)) ? 0.02 : 1e-4;
  const double bal_ms = bal_weight * (eff_layers * eff_layers) / (std::max(0.25, cd.speed) * std::max(1.0, cap_scale));
  double pen_ms = bal_ms;
  if (require_full_residency && eff_k >= 2 && cd.vram >= 12'000'000'000ull && b > a) {
    // Preserve runtime & prefill headroom on full-residency PP stages: starving a stage below ~1.0 GB
    // (or ~1.8 GB on the terminal Head+MTP+S4-workspace stage) causes dynamic-offload spill and chunk=512 collapse.
    const double free_b = std::max(0.0, expert_left - static_cast<double>(experts));
    const double min_hr = last ? 1.8e9 : 1.0e9;
    if (free_b < min_hr) {
      const double frac = (min_hr - free_b) / min_hr;
      // Bounded tie-break (<= 0.15 ms/stage) so headroom guidance balances near-equal-speed
      // asymmetric rigs (e.g. 16+16+32 GB -> 13+13+22) without distorting steep speed-ratio DP cuts.
      pen_ms += 0.15 * frac * frac;
    }
  }
  const int sat_layer_cap = (!link_disadvantaged && !last && eff_k == 2) ? 26 : ((has_het_links && !link_disadvantaged && !last) ? 26 : 24);
  if (!in.spec_stage_bytes.empty() && !require_full_residency &&
      plan::is_tight_vram_stage(cd.vram) && s.resident < 0.65 && (b - a) > sat_layer_cap) {
    // In L1_PW multi-stage offloading (e.g. PP-2 2x16GB), pushing > 26 layers onto a spilling 16GB stage
    // crosses the S3 CPU worker saturation threshold (fallback chunks spike on back-to-back X+Y windows).
    const double over = static_cast<double>((b - a) - sat_layer_cap);
    pen_ms += 4.0 * over * over;
  }
  if (!in.spec_stage_bytes.empty() && !require_full_residency && min_vram == max_vram && s.resident < 0.999 && b > a) {
    // Latency-balanced pipeline split on equal-VRAM spilling stages (e.g. 2x16GB PP-2):
    // Include the last stage's LM Head + MTP + Drafter busy overhead (~3.2 ms) and penalize per-stage latency variance (T_s^2)
    // so front stages absorb 25~26 layers while the MTP-heavy last stage runs 22~23 layers.
    const double mtp_head_busy_ms = (last && (mtp > 0 || !in.spec_stage_bytes.empty())) ? 3.2 : 0.0;
    const double stage_lat_ms = s.dense_ms + s.miss_ms + mtp_head_busy_ms;
    pen_ms += 0.15 * stage_lat_ms * stage_lat_ms;
  }
  if (!require_full_residency && expert_left > static_cast<double>(experts) && b > a) {
    // In Pass 2 (global offloading regime), any idle VRAM on a full-speed link stage forces an equal number of
    // expert bytes to spill to RAM on other stages. When a stage has a slower link (e.g. PCIe x4 vs x16) or slower compute,
    // allow < 1-layer discrete slack at the 100%-residency boundary so Case 2 can pin it at 0 misses.
    auto layer_need = [&](int idx) -> double {
      const auto& L = in.layers[static_cast<size_t>(idx)];
      if (in.layers.size() < 16) return static_cast<double>(L.experts);
      const uint64_t st_b = L.qsa ? in.kv_per_qsa_layer + in.indexer_ring_per_qsa_layer : in.state_per_gdn_layer;
      return static_cast<double>(L.experts + L.dense + st_b + L.tree_scratch);
    };
    const double next_layer_exp = (b < static_cast<int>(in.layers.size()))
                                      ? layer_need(b)
                                      : (a > 0 ? layer_need(a - 1) : 0.0);
    const double wasted_bytes = expert_left - static_cast<double>(experts);
    const bool allow_slack = link_disadvantaged || speed_disadvantaged || in.layers.size() >= 16;
    if (!speed_disadvantaged && (!allow_slack || wasted_bytes >= next_layer_exp)) {
      pen_ms += (wasted_bytes / 1e9) * 100.0;
    }
  }
  if (dp_penalty_ms) *dp_penalty_ms = pen_ms;
  *ms = s.dense_ms + s.miss_ms + pen_ms;
  return s;
}

thread_local const std::vector<probe::PairTopologyInfo>* tls_topo_pairs = nullptr;

struct ScopedPairTopo {
  const std::vector<probe::PairTopologyInfo>* prev = nullptr;
  explicit ScopedPairTopo(const std::vector<probe::PairTopologyInfo>* p) : prev(tls_topo_pairs) {
    tls_topo_pairs = p;
  }
  void reset(const std::vector<probe::PairTopologyInfo>* p) { tls_topo_pairs = p; }
  ~ScopedPairTopo() { tls_topo_pairs = prev; }
};

const std::vector<probe::PairTopologyInfo>* active_topo_pairs(const PlanIn& in) {
  return !in.topo_pairs.empty() ? &in.topo_pairs : tls_topo_pairs;
}

double pair_p2p_bi_gbs(const std::vector<probe::PairTopologyInfo>* pairs, int dev_a, int dev_b) {
  if (!pairs || dev_a == dev_b) return 0.0;
  for (const auto& p : *pairs) {
    if ((p.dev_a == dev_a && p.dev_b == dev_b) || (p.dev_a == dev_b && p.dev_b == dev_a)) {
      return p.p2p_bi_gbs;
    }
  }
  return 0.0;
}

bool pair_nvlink(const std::vector<probe::PairTopologyInfo>* pairs, int dev_a, int dev_b) {
  if (!pairs || dev_a == dev_b) return false;
  for (const auto& p : *pairs) {
    if ((p.dev_a == dev_a && p.dev_b == dev_b) || (p.dev_a == dev_b && p.dev_b == dev_a)) {
      return p.nvlink_active;
    }
  }
  return false;
}

double stage_hop_ms(const PlanIn& in, int card_a, int card_b) {
  if (card_a == card_b) return 0.0;
  const CardIn& ca = in.cards[static_cast<size_t>(card_a)];
  const CardIn& cb = in.cards[static_cast<size_t>(card_b)];
  if (ca.device >= 0 && ca.device == cb.device) return 0.0;
  const auto* pairs = active_topo_pairs(in);
  const double raw_p2p_bw = pairs
                                ? pair_p2p_bi_gbs(pairs, ca.device, cb.device)
                                : ((ca.p2p_bw_gbs > 0.0 && cb.p2p_bw_gbs > 0.0) ? std::min(ca.p2p_bw_gbs, cb.p2p_bw_gbs) : 0.0);
  const bool has_pair_nvlink = pairs ? pair_nvlink(pairs, ca.device, cb.device) : (ca.nvlink && cb.nvlink);
  const double host_staged_bw = std::min({in.hop_gbs, std::max(0.5, ca.link_gbs), std::max(0.5, cb.link_gbs)});
  const bool degraded_p2p = (raw_p2p_bw > 0.0 && raw_p2p_bw < 0.85 * std::min(ca.link_gbs, cb.link_gbs));
  const double p2p_bw = degraded_p2p ? 0.0 : raw_p2p_bw;
  const double pair_bw = (has_pair_nvlink && !degraded_p2p)
                             ? (p2p_bw > 0.0 ? p2p_bw : 50.0)
                             : (p2p_bw > 0.0 ? p2p_bw : host_staged_bw);
  double h = in.hop_us * 1e-3 + in.rows * 40960.0 / (pair_bw * 1e6);
  const int n0 = ca.numa_node, n1 = cb.numa_node;
  const int p0 = ca.socket_id, p1 = cb.socket_id;
  if (p0 >= 0 && p1 >= 0) {
    if (p0 != p1) h += 0.08;
    else if (n0 >= 0 && n1 >= 0 && n0 != n1) h += 0.02;
  } else if (n0 >= 0 && n1 >= 0 && n0 != n1) {
    h += 0.02;
  }
  return h;
}

bool all_stages_full_resident(const PlanOut& p) {
  if (!p.fits || p.stages.empty()) return false;
  for (const auto& st : p.stages)
    if (st.expert_vram < st.expert_total) return false;
  return true;
}

// Only the already chosen subset/layout is evaluated. The existing subset enumerator and timing order stay unchanged.
void evaluate_startup_budget(const PlanIn& in, PlanOut& out) {
  if (!in.startup_budget) return;
  const auto& cfg = *in.startup_budget;
  plan::Inputs ledger = cfg.ledger;
  ledger.cards.clear();
  ledger.dense = ledger.mtp_bytes = ledger.workspace_bytes = 0;
  ledger.per_card_fixed = 0;
  plan::Candidate placement;
  placement.name = "configured S7 split [calculated]";
  placement.ple_ram = cfg.ple_ram;
  placement.ple_row_cache = cfg.ple_row_cache;
  placement.kv_ctx = ledger.ctx;
  std::vector<int> ids;
  uint64_t auto_nonresident = 0, explicit_ram = 0, requested_explicit_ram = 0;
  uint64_t integrated_used = 0;
  for (const auto& stage : out.stages) {
    const auto& card = in.cards[static_cast<size_t>(stage.card)];
    ledger.cards.push_back({card.vram, card.label, card.integrated});
    ids.push_back(stage.card);
    if (card.integrated) {
      const uint64_t c_used = std::min<uint64_t>(
          card.vram, stage.fixed + stage.dense + stage.state + stage.tree + stage.mtp + stage.workspace + stage.expert_vram);
      integrated_used += c_used;
    }
    ledger.dense += stage.dense;
    ledger.mtp_bytes += stage.mtp;
    ledger.workspace_bytes += stage.fixed + stage.tree + stage.workspace;
    placement.expert_vram += stage.expert_vram;
    const uint64_t nonresident = stage.expert_total - stage.expert_vram;
    const double stage_ram = in.expert_ram_caps_gb.empty() ? cfg.expert_ram_gb : in.expert_ram_caps_gb.at(static_cast<size_t>(stage.card));
    if (stage_ram < 0) {
      auto_nonresident += nonresident;
    } else {
      const uint64_t req_b = static_cast<uint64_t>(stage_ram * 1e9);
      requested_explicit_ram += req_b;
      explicit_ram += std::min(nonresident, req_b);
    }
  }
  placement.mtp = ledger.mtp_bytes ? plan::MtpMode::Body : plan::MtpMode::Off;
  const uint64_t eff_ram_res = (ledger.ram_total > 0)
                                   ? std::min<uint64_t>(ledger.ram_reserved,
                                                        std::max<uint64_t>(std::min<uint64_t>(512000000ull, ledger.ram_total / 2),
                                                                           (ledger.ram_total / 30) * 7))
                                   : ledger.ram_reserved;
  const uint64_t raw_ram_have = ledger.ram_available ? std::min(ledger.ram_total, ledger.ram_available + eff_ram_res) : ledger.ram_total;
  const uint64_t stage_ram_have = raw_ram_have > integrated_used ? raw_ram_have - integrated_used : 0;
  const uint64_t eval_ram_have = plan::evaluate(ledger, placement).ram_have;
  const uint64_t ram_have = std::min(stage_ram_have, eval_ram_have);
  const uint64_t embd_ram = ram_have > eff_ram_res + ledger.host_fixed
                                ? std::min(ledger.token_embd, ram_have - eff_ram_res - ledger.host_fixed)
                                : 0;
  const uint64_t host_base_need = eff_ram_res + ledger.host_fixed + embd_ram + placement.kv_ram + placement.state_ram;
  const uint64_t avail_for_exp_and_ple =
      ram_have > host_base_need + requested_explicit_ram ? ram_have - host_base_need - requested_explicit_ram : 0;
  if (cfg.ple_row_cache) {
    const uint64_t avail_exp = avail_for_exp_and_ple > placement.ple_ram ? avail_for_exp_and_ple - placement.ple_ram : 0;
    placement.expert_ram = explicit_ram + std::min(auto_nonresident, avail_exp);
    const uint64_t rem_after_exp = avail_for_exp_and_ple > placement.expert_ram ? avail_for_exp_and_ple - placement.expert_ram : 0;
    if (requested_explicit_ram == 0 && placement.expert_ram >= auto_nonresident && rem_after_exp >= ledger.ple_table) {
      placement.ple_row_cache = false;
      placement.ple_ram = ledger.ple_table;
    }
  } else {
    const uint64_t auto_taken = std::min(auto_nonresident, avail_for_exp_and_ple);
    placement.expert_ram = explicit_ram + auto_taken;
    const uint64_t rem_after_exp = avail_for_exp_and_ple > auto_taken ? avail_for_exp_and_ple - auto_taken : 0;
    placement.ple_ram = std::min(ledger.ple_table, rem_after_exp);
  }
  const uint64_t host_fixed_need = host_base_need + placement.ple_ram;
  auto status = plan::classify(ledger, placement, cfg.policy);
  status.cards = std::move(ids);
  if (integrated_used > 0 && status.budget.ram_have > stage_ram_have) {
    status.budget.ram_have = stage_ram_have;
    if (status.budget.ram_need > status.budget.ram_have) {
      status.budget.fits = false;
      status.feasible = false;
    }
  }
  if (host_fixed_need + requested_explicit_ram > ram_have) {
    status.feasible = false;
    status.budget.fits = false;
    status.budget.ram_need = host_fixed_need + requested_explicit_ram;
    status.guidance.push_back("explicit stage expert RAM pool caps exceed available host RAM");
  }
  if (!cfg.runtime_options_supported || (status.budget.ssd_expert && !cfg.expert_ssd_supported)) {
    status.feasible = false;
    status.budget.execution_supported = false;
    status.guidance.push_back("configured S3/tier options cannot execute this expert SSD share");
  }
  status.budget.notes.push_back("S7 calculated startup budget; fixed/workspace assumptions are not actual-stage admission");
  out.startup = std::move(status);
  if (!out.startup->feasible) {
    out.fits = false;
    out.why = std::format("whole startup budget: VRAM {:.2f}/{:.2f} GB, RAM {:.2f}/{:.2f} GB, regime {}", 
        out.startup->budget.vram_need / 1e9, out.startup->budget.vram_have / 1e9,
        out.startup->budget.ram_need / 1e9, out.startup->budget.ram_have / 1e9, out.startup->budget.regime);
    for (const auto& note : out.startup->guidance) out.why += "; " + note;
  }
}

void measure_spec_ranges(PlanIn& in, const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                         const gpu::Config& base, const spec::SpecConfig& spec_cfg) {
  if (base.spec_stage) fail("s7: automatic S2 sizing requires the unprepared base config");
  std::vector<std::pair<int, uint64_t>> seen_dev_vram;
  for (const auto& card : in.cards) {
    const std::pair<int, uint64_t> key{card.device, card.vram};
    if (std::find(seen_dev_vram.begin(), seen_dev_vram.end(), key) != seen_dev_vram.end()) continue;
    seen_dev_vram.push_back(key);
    for (int a = 0; a < mb.hp.n_layer; ++a)
      for (int b = a + 1; b <= mb.hp.n_layer; ++b) {
        gpu::Config cfg = base;
        cfg.device = card.device;
        cfg.card.vram = card.vram;
        cfg.layer_begin = a;
        cfg.layer_end = b;
        const auto ledger = spec::internal::measure_stage(mf, mb, cfg, spec_cfg);
        if (ledger.device != cfg.device || ledger.layer_begin != a || ledger.layer_end != b ||
            ledger.last_stage != (b == mb.hp.n_layer) || ledger.mtp_bytes > ledger.total_device_bytes ||
            (b != mb.hp.n_layer && (ledger.has_drafter || ledger.mtp_bytes)))
          fail("s7: S2 allocation size does not match device {} layers [{}, {})", cfg.device, a, b);
        in.spec_stage_bytes[{cfg.device, a, b}] = {ledger.total_device_bytes - ledger.mtp_bytes, ledger.mtp_bytes};
      }
  }
  in.rows = std::min(spec_cfg.max_rows, base.max_rows);
}

PlanOut plan_split_pass(const PlanIn& in, const std::vector<int>& raw_order, bool require_full_residency) {
  const int raw_K = static_cast<int>(raw_order.size()), NL = static_cast<int>(in.layers.size());
  PlanOut out;
  if (raw_K < 1) {
    out.why = "no cards";
    return out;
  }
  if (NL < 1) {
    out.why = "no layers";
    return out;
  }
  std::vector<int> order = raw_order;
  if (raw_K > NL) {
    // Cap stage count per replica to NL (48 layers): select the top NL cards by (vram, link_gbs, speed)
    // while preserving their relative stage order from `raw_order`.
    std::vector<size_t> rank_idx(static_cast<size_t>(raw_K));
    for (int i = 0; i < raw_K; ++i) rank_idx[static_cast<size_t>(i)] = static_cast<size_t>(i);
    std::stable_sort(rank_idx.begin(), rank_idx.end(), [&](size_t ia, size_t ib) {
      const CardIn& ca = in.cards[static_cast<size_t>(raw_order[ia])];
      const CardIn& cb = in.cards[static_cast<size_t>(raw_order[ib])];
      const int64_t la = std::llround(ca.link_gbs * 1e4), lb = std::llround(cb.link_gbs * 1e4);
      const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
      return std::make_tuple(ca.vram, la, sa) > std::make_tuple(cb.vram, lb, sb);
    });
    rank_idx.resize(static_cast<size_t>(NL));
    std::sort(rank_idx.begin(), rank_idx.end());
    order.clear();
    order.reserve(static_cast<size_t>(NL));
    for (size_t idx : rank_idx) order.push_back(raw_order[idx]);
  }
  const int K = static_cast<int>(order.size());
  const double inf = std::numeric_limits<double>::infinity();
  const bool use_l1_blend = (in.requests <= 1 && in.layers.size() >= 16 && !in.spec_stage_bytes.empty() && K >= 3);
  const bool dp_l1_blend = use_l1_blend && !require_full_residency;
  struct PrefixCand {
    double cost = 0.0;
    double sum_stage_ms = 0.0;
    double max_stage_ms = 0.0;
    double sum_hop_ms = 0.0;
    double sum_pen_ms = 0.0;
    std::vector<int> cuts;
    std::map<int, std::pair<double, double>> grp_state;  // grp -> (sum_bw, sum_miss_ms)
  };
  auto dominates = [dp_l1_blend](const PrefixCand& a, const PrefixCand& b) {
    if (a.cost > b.cost + 1e-12) return false;
    if (dp_l1_blend && (a.max_stage_ms > b.max_stage_ms + 1e-12 || a.sum_stage_ms > b.sum_stage_ms + 1e-12)) return false;
    for (const auto& [g, av] : a.grp_state) {
      if (av.first <= 1e-12 && av.second <= 1e-12) continue;
      const auto it = b.grp_state.find(g);
      if (it == b.grp_state.end()) return false;
      if (av.first > it->second.first + 1e-12 || av.second > it->second.second + 1e-12) return false;
    }
    return true;
  };
  // dp[k][j]: Pareto-optimal prefixes covering the first j layers on the first k cards of `order`
  std::vector<std::vector<std::vector<PrefixCand>>> dp(
      static_cast<size_t>(K + 1), std::vector<std::vector<PrefixCand>>(static_cast<size_t>(NL + 1)));
  dp[0][0].push_back(PrefixCand{0.0, 0.0, 0.0, 0.0, 0.0, {0}, {}});
  std::string why;
  for (int k = 1; k <= K; ++k) {
    const int c_curr = order[static_cast<size_t>(k - 1)];
    const CardIn& cd_curr = in.cards[static_cast<size_t>(c_curr)];
    const double hop_k = k > 1 ? stage_hop_ms(in, order[static_cast<size_t>(k - 2)], c_curr) : 0.0;
    auto group_in_suffix = [&](int grp) {
      for (int f = k; f < K; ++f) {
        const CardIn& cf = in.cards[static_cast<size_t>(order[static_cast<size_t>(f)])];
        if (cf.upstream_group == grp && cf.upstream_cap_gbs > 0.0) return true;
      }
      return false;
    };
    for (int j = k; j <= NL - (K - k); ++j)
      for (int i = k - 1; i < j; ++i) {
        if (dp[static_cast<size_t>(k - 1)][static_cast<size_t>(i)].empty()) continue;
        double ms = 0;
        double pen_ms = 0;
        std::string w;
        const StagePlan st_curr = stage_cost(in, c_curr, i, j, j == NL, &ms, &w, require_full_residency, &pen_ms, k == K - 1, K, &order);
        if (ms == inf) {
          if (why.empty()) why = w;
          continue;
        }
        const bool curr_active_grp = !require_full_residency && cd_curr.upstream_group >= 0 &&
                                     cd_curr.upstream_cap_gbs > 0.0 && st_curr.expert_vram < st_curr.expert_total;
        const int grp = cd_curr.upstream_group;
        const double cap_gbs = cd_curr.upstream_cap_gbs;
        const double solo_curr = curr_active_grp ? std::min(cd_curr.link_gbs, cap_gbs) : 0.0;
        for (const auto& prev : dp[static_cast<size_t>(k - 1)][static_cast<size_t>(i)]) {
          double group_delta_ms = 0.0;
          if (curr_active_grp) {
            const auto it = prev.grp_state.find(grp);
            if (it != prev.grp_state.end() && it->second.first > 0.0) {
              const double prev_sum_bw = it->second.first;
              const double prev_sum_miss_ms = it->second.second;
              const double prev_scale = std::max(1.0, prev_sum_bw / cap_gbs);
              const double new_scale = std::max(1.0, (prev_sum_bw + solo_curr) / cap_gbs);
              group_delta_ms = new_scale * (prev_sum_miss_ms + st_curr.miss_ms) - prev_scale * prev_sum_miss_ms - st_curr.miss_ms;
            }
          }
          const double stage_raw_ms = st_curr.dense_ms + st_curr.miss_ms + group_delta_ms;
          PrefixCand cand;
          cand.sum_stage_ms = prev.sum_stage_ms + stage_raw_ms;
          cand.max_stage_ms = std::max(prev.max_stage_ms, stage_raw_ms);
          cand.sum_hop_ms = prev.sum_hop_ms + hop_k;
          cand.sum_pen_ms = prev.sum_pen_ms + pen_ms;
          if (dp_l1_blend) {
            const double eff_k_step = static_cast<double>(k);
            cand.cost = 0.65 * cand.max_stage_ms * eff_k_step + 0.35 * cand.sum_stage_ms + cand.sum_hop_ms + cand.sum_pen_ms;
          } else {
            cand.cost = prev.cost + ms + group_delta_ms + hop_k;
          }
          cand.cuts = prev.cuts;
          cand.cuts.push_back(j);
          for (const auto& [g, gv] : prev.grp_state)
            if (group_in_suffix(g)) cand.grp_state[g] = gv;
          if (curr_active_grp && group_in_suffix(grp)) {
            auto& entry = cand.grp_state[grp];
            entry.first += solo_curr;
            entry.second += st_curr.miss_ms;
          }
          auto& bucket = dp[static_cast<size_t>(k)][static_cast<size_t>(j)];
          bool dominated = false;
          for (const auto& ex : bucket)
            if (dominates(ex, cand)) {
              dominated = true;
              break;
            }
          if (dominated) continue;
          bucket.erase(std::remove_if(bucket.begin(), bucket.end(), [&](const PrefixCand& ex) { return dominates(cand, ex); }),
                       bucket.end());
          bucket.push_back(std::move(cand));
          constexpr size_t kMaxParetoBucket = 16;
          if (bucket.size() > kMaxParetoBucket) {
            std::stable_sort(bucket.begin(), bucket.end(),
                             [](const PrefixCand& a, const PrefixCand& b) { return a.cost < b.cost; });
            bucket.resize(kMaxParetoBucket);
          }
        }
      }
  }
  if (dp[static_cast<size_t>(K)][static_cast<size_t>(NL)].empty()) {
    out.why = why.empty() ? "no split fits" : why;
    return out;
  }
  out.fits = true;
  const auto& best = *std::min_element(
      dp[static_cast<size_t>(K)][static_cast<size_t>(NL)].begin(),
      dp[static_cast<size_t>(K)][static_cast<size_t>(NL)].end(),
      [](const PrefixCand& a, const PrefixCand& b) { return a.cost < b.cost; });
  for (int k = 1; k <= K; ++k) {
    const int i = best.cuts[static_cast<size_t>(k - 1)];
    const int j = best.cuts[static_cast<size_t>(k)];
    double ms = 0;
    out.stages.push_back(stage_cost(in, order[static_cast<size_t>(k - 1)], i, j, j == NL, &ms, nullptr, require_full_residency, nullptr, k == K - 1, K, &order));
  }
  // Apply shared upstream_group bandwidth cap only across stages that simultaneously have miss_bytes > 0.
  std::map<int, std::vector<size_t>> active_by_group;
  for (size_t si = 0; si < out.stages.size(); ++si) {
    const CardIn& cd = in.cards[static_cast<size_t>(out.stages[si].card)];
    if (cd.upstream_group >= 0 && cd.upstream_cap_gbs > 0.0 && out.stages[si].expert_vram < out.stages[si].expert_total) {
      active_by_group[cd.upstream_group].push_back(si);
    }
  }
  for (const auto& [grp, idxs] : active_by_group) {
    if (idxs.size() < 2) continue;  // 0 or 1 active miss stage in the PLX group -> no contention!
    double sum_bw = 0.0, cap_gbs = 0.0;
    for (size_t si : idxs) {
      const CardIn& cd = in.cards[static_cast<size_t>(out.stages[si].card)];
      cap_gbs = cd.upstream_cap_gbs;
      sum_bw += std::min(cd.link_gbs, cd.upstream_cap_gbs);
    }
    if (cap_gbs > 0.0 && sum_bw > cap_gbs) {
      const double scale = sum_bw / cap_gbs;
      for (size_t si : idxs) out.stages[si].miss_ms *= scale;
    }
  }
  double sum_stage_ms = 0.0;
  double max_stage_ms = 0.0;
  double sum_hop_ms = 0.0;
  for (size_t si = 0; si < out.stages.size(); ++si) {
    const double st_ms = out.stages[si].dense_ms + out.stages[si].miss_ms;
    sum_stage_ms += st_ms;
    max_stage_ms = std::max(max_stage_ms, st_ms);
    if (si > 0) sum_hop_ms += stage_hop_ms(in, out.stages[si - 1].card, out.stages[si].card);
  }
  out.token_ms = sum_stage_ms + sum_hop_ms;
  (void)max_stage_ms;
  evaluate_startup_budget(in, out);
  return out;
}

}  // namespace

std::string PlanOut::describe(const PlanIn& in) const {
  if (!fits) return "does not fit: " + why;
  std::string s = std::format("{:.2f} ms/token [{}{}]:", token_ms,
                              mode == ParallelMode::TpEp ? "tp_ep " : "", "model");
  for (const auto& st : stages) {
    const CardIn& c = in.cards[static_cast<size_t>(st.card)];
    s += std::format(" | dev {} [{},{}) f {:.2f} h {:.3f} dense {:.2f} + miss {:.2f} ms", c.device, st.layer_begin, st.layer_end, st.resident,
                     st.hit, st.dense_ms, st.miss_ms);
  }
  s += "\n    ledger per card (GB): card | fixed + dense + state + Tree + MTP + workspace = held | expert cache / its layers' experts";
  for (const auto& st : stages) {
    const CardIn& c = in.cards[static_cast<size_t>(st.card)];
    s += std::format("\n    dev {} ({:.1f} GB) | {:.2f} + {:.2f} + {:.2f} + {:.2f} + {:.2f} + {:.2f} = {:.2f} | {:.2f} / {:.2f}", c.device, c.vram / 1e9,
                     st.fixed / 1e9, st.dense / 1e9, st.state / 1e9, st.tree / 1e9, st.mtp / 1e9, st.workspace / 1e9,
                     (st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace) / 1e9, st.expert_vram / 1e9, st.expert_total / 1e9);
  }
  if (!stages.empty()) {
    const bool full_res = all_stages_full_resident(*this);
    bool any_pinned_full = false, any_offload = false;
    std::map<int, std::pair<int, double>> grp_active;
    for (const auto& st : stages) {
      const CardIn& c = in.cards[static_cast<size_t>(st.card)];
      if (st.expert_vram >= st.expert_total) any_pinned_full = true;
      else any_offload = true;
      if (c.upstream_group >= 0 && c.upstream_cap_gbs > 0.0) {
        auto& entry = grp_active[c.upstream_group];
        entry.second = c.upstream_cap_gbs;
        if (st.expert_vram < st.expert_total) ++entry.first;
      }
    }
    const char* case_tag = full_res ? (stages.size() == 1 ? "Case 4 (single/subset 100% VRAM full-load, 0 misses)"
                                                          : "Case 1 (multi-card 100% VRAM full-load, 0 misses, full-load-first)")
                                    : (any_pinned_full && any_offload
                                           ? "Case 2 (asymmetric offload: sub-card 100% resident 0 misses, fast link pulls misses)"
                                           : "Case 3 (balanced multi-stage offload across links)");
    const CardIn& last_c = in.cards[static_cast<size_t>(stages.back().card)];
    s += std::format("\n    multi-arch policy: {}; Head+MTP on last stage dev {} (speed {:.2f}, {:.1f} GB)", case_tag, last_c.device,
                     last_c.speed, last_c.vram / 1e9);
    for (const auto& [grp, info] : grp_active) {
      if (info.first <= 1)
        s += std::format("; PLX/upstream grp {} ({} active miss stage -> no double penalty, full {:.2f} GB/s)", grp, info.first, info.second);
      else
        s += std::format("; PLX/upstream grp {} ({} active miss stages sharing {:.2f} GB/s cap)", grp, info.first, info.second);
    }
  }
  if (startup) {
    const auto& b = startup->budget;
    s += std::format("\n    whole budget [calculated]: {} property {} VRAM {:.2f}/{:.2f} GB RAM {:.2f}/{:.2f} GB SSD expert {:.2f} PLE {:.2f} KV {:.2f} GB; actual stage admission is separate",
        b.regime, startup->property, b.vram_need / 1e9, b.vram_have / 1e9, b.ram_need / 1e9, b.ram_have / 1e9,
        b.ssd_expert / 1e9, b.ssd_ple / 1e9, b.ssd_kv / 1e9);
  }
  return s;
}

PlanIn plan_input(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const std::vector<CardIn>& cards, int ctx, int requests,
                  int kv_bytes_per_elem, std::optional<KvMode> kv_mode) {
  (void)mf;
  PlanIn in;
  in.cards = cards;
  in.context = ctx;
  in.requests = requests;
  in.kv_bytes_per_elem = kv_bytes_per_elem;
  in.kv_mode = kv_mode;
  const int NL = mb.hp.n_layer;
  in.k_heads = mb.hp.ssm_group;
  in.v_heads = mb.hp.ssm_dt_rank;
  in.q_heads = mb.hp.n_head;
  in.kv_heads = mb.hp.n_head_kv;
  in.hc_count = mb.hp.hc_count;
  in.vocab = mb.hp.n_vocab;
  in.layers.assign(static_cast<size_t>(NL), {});
  for (int l = 0; l < NL; ++l) in.layers[static_cast<size_t>(l)].qsa = mb.kinds[static_cast<size_t>(l)] == model::LayerKind::QSA;
  const char* env_shc_in = std::getenv("VX_TP_SHARD_HC");
  const bool shc_in = env_shc_in && *env_shc_in && std::atoi(env_shc_in) != 0;
  auto is_tp_sharded_dense = [shc_in](const std::string& name) {
    if (name.find("attn_qkv") != std::string::npos || name.find("attn_gate") != std::string::npos ||
        name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos ||
        name.find("ssm_out") != std::string::npos || name.find("ssm_conv1d") != std::string::npos ||
        name.find("attn_q.") != std::string::npos || name.find("attn_k.") != std::string::npos ||
        name.find("attn_v.") != std::string::npos || name.find("attn_output") != std::string::npos ||
        name.find("ffn_gate_shexp") != std::string::npos || name.find("ffn_up_shexp") != std::string::npos ||
        name.find("ffn_down_shexp") != std::string::npos)
      return true;
    if (shc_in && (name.find("hc_attn_down") != std::string::npos || name.find("hc_attn_up") != std::string::npos ||
                   name.find("hc_attn_inject") != std::string::npos || name.find("hc_ffn_down") != std::string::npos ||
                   name.find("hc_ffn_up") != std::string::npos || name.find("hc_ffn_inject") != std::string::npos))
      return true;
    return false;
  };
  for (const auto& t : mb.tensors) {
    if (t.category == model::Category::RoutedExpert && t.layer >= 0) in.layers[static_cast<size_t>(t.layer)].experts += t.info->nbytes;
    else if (t.category == model::Category::Dense) {
      if (t.layer >= 0) {
        in.layers[static_cast<size_t>(t.layer)].dense += t.info->nbytes;
        if (is_tp_sharded_dense(t.info->name)) in.layers[static_cast<size_t>(t.layer)].dense_sharded += t.info->nbytes;
      } else {
        in.head_bytes += t.info->nbytes;
      }
    }
  }
  for (auto& L : in.layers) L.blob = mb.hp.n_expert ? L.experts / static_cast<uint64_t>(mb.hp.n_expert) : 0;
  if (!mb.hp.ple_layers.empty()) in.ple_layer = mb.hp.ple_layers[0];
  plan::StateConfig sc;
  sc.ctx = ctx;
  sc.requests = requests;
  if (kv_mode.has_value()) {
    sc.kv_k_bytes = kv_k_bytes(*kv_mode);
    sc.kv_v_bytes = kv_v_bytes(*kv_mode);
    sc.kv_group_scale_bytes = kv_group_scale_bytes(*kv_mode);
  } else {
    sc.kv_k_bytes = kv_bytes_per_elem;
    sc.kv_v_bytes = kv_bytes_per_elem;
  }
  const auto shape = plan::state_shape(mb);
  const auto sb = plan::state_bytes(shape, sc);
  if (shape.n_qsa) {
    in.kv_per_qsa_layer = sb.kv_per_request * static_cast<uint64_t>(requests) / static_cast<uint64_t>(shape.n_qsa);
    in.indexer_ring_per_qsa_layer = sb.ring_per_request * static_cast<uint64_t>(requests) / static_cast<uint64_t>(shape.n_qsa);
  }
  in.ple_history_bytes = sb.ple_per_request * static_cast<uint64_t>(requests);
  if (shape.n_gdn)
    in.state_per_gdn_layer = (sb.gdn_per_request + sb.conv_per_request) * static_cast<uint64_t>(requests) / static_cast<uint64_t>(shape.n_gdn);
  in.n_used = mb.hp.n_expert_used;
  // h(f) from the expert market's measured hit rates (N = 1, leave-one-out popularity across benchmark prompts):
  // f 0.212 -> 0.783 (16 GB SXM2), f 0.52 -> 0.873 (32 GB SXM2); static trace replay
  // (plan::default_hit_curve: 0.82 / 0.95 there) was optimistic by 2-3x in misses. Between and above: linear to (1, 1).
  in.hit = {{0.0, 0.0}, {0.05, 0.45}, {0.212, 0.783}, {0.52, 0.873}, {0.8, 0.95}, {1.0, 1.0}};
  return in;
}

void configure_startup_budget(PlanIn& in, const gguf::ModelFiles& mf, const model::ModelBinding& mb,
                              const std::map<std::string, std::string>& options, const gpu::Config* base) {
  auto get = [&](const char* key, const std::string& fallback) {
    const auto it = options.find(key); return it == options.end() ? fallback : it->second;
  };
  gpu::Config cfg = base ? *base : gpu::Config{};
  if (options.count("opt-in") || options.count("disable")) {
    kern::validate_selection_csv(get("opt-in", ""), options.count("opt-in") != 0,
                                 get("disable", ""), options.count("disable") != 0);
  }
  if (!base) {
    cfg.expert_vram_gb = std::stod(get("expert-vram-gb", std::to_string(cfg.expert_vram_gb)));
    cfg.expert_ram_gb = std::stod(get("expert-ram-gb", std::to_string(cfg.expert_ram_gb)));
    cfg.ple_cache_gb = std::stod(get("ple-cache-gb", std::to_string(cfg.ple_cache_gb)));
    cfg.ple_direct = get("ple-direct", cfg.ple_direct ? "1" : "0") != "0";
    if (options.count("mode")) {
      const std::string m = get("mode", "default");
      if (m != "exact" && m != "reproducible" && m != "default") fail("--mode {}: exact, reproducible or default", m);
      cfg.sel.mode = (m == "exact") ? kern::Mode::Exact : (m == "reproducible" ? kern::Mode::Reproducible : kern::Mode::Default);
    }
    if (options.count("opt-in")) cfg.sel.opt_in = kern::split_selection_csv(get("opt-in", ""), "--opt-in");
    const std::string dis = get("disable", "");
    if (options.count("disable") && dis != "none") cfg.sel.disable = kern::split_selection_csv(dis, "--disable");
    if (const auto it = options.find("track-opt"); it != options.end() && it->second.starts_with("s3:"))
      cfg.track_opts["s3"] = it->second.substr(3);
    if (options.count("track-off")) cfg.tracks_off = split_str(get("track-off", ""), ',');
  }
  kern::validate_selection_options(cfg.sel);
  if (options.count("kv")) {
    const std::string kv_opt = get("kv", "");
    if (!kv_opt.empty() && kv_opt != "auto") {
      const auto parsed = parse_kv_mode(kv_opt);
      if (!parsed.has_value()) fail("--kv {}: expected f16, k32, f32, i8, or auto", kv_opt);
      cfg.kv_mode = parsed;
    }
  }
  if (in.kv_mode.has_value() && !cfg.kv_mode.has_value()) cfg.kv_mode = in.kv_mode;
  std::map<std::string, std::string> s3;
  if (cfg.track_opts.count("s3"))
    for (const auto& text : split_str(cfg.track_opts.at("s3"), ';')) {
      if (text.empty()) continue;
      const size_t equals = text.find('=');
      s3[text.substr(0, equals)] = equals == std::string::npos ? "1" : text.substr(equals + 1);
    }
  const double vram_gb = s3.count("vram_gb") ? std::stod(s3.at("vram_gb")) : cfg.expert_vram_gb;
  const double ram_gb = s3.count("ram_gb") ? std::stod(s3.at("ram_gb")) : cfg.expert_ram_gb;
  auto valid_gb = [](double value) {
    return std::isfinite(value) && (value < 0 || value <= static_cast<double>(std::numeric_limits<uint64_t>::max()) / 1e9);
  };
  if (!valid_gb(vram_gb) || !valid_gb(ram_gb) || !valid_gb(cfg.ple_cache_gb) || cfg.ple_cache_gb < 0)
    fail("s7: invalid configured startup memory budget");
  StartupBudgetIn budget;
  plan::StateConfig state;
  state.ctx = in.context; state.requests = in.requests;
  state.kv_k_bytes = state.kv_v_bytes = in.kv_bytes_per_elem;
  const char* env_kv_dtype = std::getenv("VX_KV_DTYPE");
  if (base || cfg.kv_mode.has_value() || options.count("kv") || options.count("mode") || options.count("opt-in") ||
      options.count("disable") || (env_kv_dtype && *env_kv_dtype)) {
    const KvMode km = gpu::resolve_kv_mode(cfg);
    state.kv_k_bytes = kv_k_bytes(km);
    state.kv_v_bytes = kv_v_bytes(km);
    state.kv_group_scale_bytes = kv_group_scale_bytes(km);
  }
  const auto shape = plan::state_shape(mb);
  const auto state_budget = plan::state_bytes(shape, state);
  if (shape.n_qsa)
    in.kv_per_qsa_layer = state_budget.kv_per_request * static_cast<uint64_t>(in.requests) / static_cast<uint64_t>(shape.n_qsa);
  budget.ledger = plan::inputs_from_model(mb, state.kv_k_bytes, state.kv_v_bytes);
  budget.ledger.kv_bytes_per_token = state_budget.kv_per_token;  // includes the existing q8 scale term
  budget.ledger.ctx = in.context; budget.ledger.requests = in.requests;
  budget.ledger.per_card_fixed = in.per_card_fixed;
  budget.ledger.hit_curve = in.hit;
  budget.ledger.hit_curve_label = "existing S7 measured hit curve; calculated startup budget";
  // Match the existing vx plan what-if RAM input; a run's real memory comes from the same platform inventory.
  // Integrated/unified-memory stage allocations are deducted per candidate in evaluate_startup_budget().
  if (options.count("ram") || options.count("what-if")) {
    const double gib = std::stod(get("ram", "64"));
    if (!std::isfinite(gib) || gib < 0 || gib > static_cast<double>(std::numeric_limits<uint64_t>::max()) / (1ull << 30))
      fail("s7: invalid startup --ram GiB");
    budget.ledger.ram_total = static_cast<uint64_t>(gib * (1ull << 30));
  } else {
    const auto memory = platform::memory_info();
    const auto rp = platform::ram_probe();
    budget.ledger.ram_total = rp.cg_limit > 0 && rp.cg_limit < memory.total ? rp.cg_limit : memory.total;
    budget.ledger.ram_available = rp.avail > 0 ? rp.avail : memory.available;
  }
  if (options.count("storage")) {
    const auto storage = get("storage", "unknown");
    if (storage == "ssd") budget.policy.storage = plan::Storage::Ssd;
    else if (storage == "hdd") budget.policy.storage = plan::Storage::HddOnly;
    else if (storage != "unknown") fail("--storage: ssd, hdd or unknown");
  } else if (options.count("what-if")) {
    budget.policy.storage = plan::Storage::Ssd;
  } else if (!mf.shards().empty()) {
    const auto storage = platform::storage_for(mf.shards().front().path);
    const bool allow_hdd = cfg.allow_hdd || (options.count("allow-hdd") && get("allow-hdd", "1") != "0");
    // Map Network (NFS/CIFS/9p/virtiofs, e.g. WSL2 drvfs/9p) and Other to Ssd so random-access file shares do not fail with Storage::Unknown.
    if (storage.kind == platform::StorageKind::NVMe || storage.kind == platform::StorageKind::SataSsd ||
        storage.kind == platform::StorageKind::Network || storage.kind == platform::StorageKind::Other || allow_hdd)
      budget.policy.storage = plan::Storage::Ssd;
    else if (storage.kind == platform::StorageKind::Hdd) budget.policy.storage = plan::Storage::HddOnly;
  }
  const double margin = std::stod(get("plan-margin-gb", "0.5"));
  if (!valid_gb(margin) || margin < 0) fail("s7: invalid startup plan margin");
  budget.policy.margin = static_cast<uint64_t>(margin * 1e9);
  budget.policy.hit_threshold = std::stod(get("plan-hit-threshold", "0.8"));
  if (!std::isfinite(budget.policy.hit_threshold) || budget.policy.hit_threshold < 0 || budget.policy.hit_threshold > 1)
    fail("s7: startup hit threshold must be in [0,1]");
  budget.expert_ram_gb = ram_gb;
  budget.expert_vram_track_override = s3.count("vram_gb") != 0;
  budget.ple_row_cache = cfg.ple_direct;
  budget.ple_ram = cfg.ple_direct ? std::min(budget.ledger.ple_table, static_cast<uint64_t>(cfg.ple_cache_gb * 1e9)) : 0;
  const std::string tier = s3.count("tier") ? s3.at("tier") : "auto";
  const bool s3_off = s3.count("off") && s3.at("off") != "0" && s3.at("off") != "false";
  const bool s3_enabled = !s3_off && std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s3") == cfg.tracks_off.end();
  budget.expert_ssd_supported = s3_enabled && tier != "0";
  const auto stage_ram = explicit_stage_ram(options, in.cards.size());
  budget.runtime_options_supported = tier != "1" || ram_gb >= 0 || !stage_ram.empty();
  in.expert_ram_caps_gb = stage_ram.empty() ? std::vector<double>(in.cards.size(), ram_gb) : stage_ram;
  in.expert_vram_caps_gb.assign(in.cards.size(), vram_gb);
  const bool s4_enabled = cfg.prefill_allowed && std::find(cfg.tracks_off.begin(), cfg.tracks_off.end(), "s4") == cfg.tracks_off.end();
  in.per_card_workspace = s4_enabled && cfg.prefill_workspace_bytes >= 0 ? static_cast<uint64_t>(cfg.prefill_workspace_bytes) : 0;
  if (s3.count("reserve_gb")) {
    const double reserve = std::stod(s3.at("reserve_gb"));
    if (!valid_gb(reserve) || reserve < 0) fail("s7: invalid configured S3 workspace reserve");
    in.per_card_workspace = static_cast<uint64_t>(reserve * 1e9);  // existing S3 override replaces its default S4 reserve
  }
  // An unspecified S4 bound remains an original fixed-workspace assumption; actual stage admission does not use this estimate.
  in.startup_budget = std::move(budget);
}

PlanOut plan_split(const PlanIn& in, const std::vector<int>& order) {
  const uint64_t t0_ns = platform::now_ns();
  // 2-Pass Lexicographic Full-Load-First DP:
  // Pass 1 requires 100% expert VRAM residency (resident == 1.0, 0 misses) on every stage.
  // If physically feasible, never allow compute-speed balancing to spill any stage into offloading.
  PlanOut pass1 = plan_split_pass(in, order, true);
  if (pass1.fits) {
    if (const char* dbg = std::getenv("VX_PLAN_DEBUG"); dbg && std::atoi(dbg) != 0)
      std::fprintf(stderr, "s7: plan_split (pass1, K=%zu) elapsed %.3f ms\n", order.size(),
                   static_cast<double>(platform::now_ns() - t0_ns) * 1e-6);
    return pass1;
  }
  // Pass 2: offloading is physically unavoidable for this card sequence; optimize split with S3 cliff & upstream caps.
  PlanOut pass2 = plan_split_pass(in, order, false);
  if (const char* dbg = std::getenv("VX_PLAN_DEBUG"); dbg && std::atoi(dbg) != 0)
    std::fprintf(stderr, "s7: plan_split (pass2, K=%zu) elapsed %.3f ms\n", order.size(),
                 static_cast<double>(platform::now_ns() - t0_ns) * 1e-6);
  return pass2;
}

namespace {

double min_order_p2p_bi_gbs(const PlanIn& in, const std::vector<int>& order) {
  if (order.size() < 2) return 0.0;
  const auto* pairs = active_topo_pairs(in);
  double min_bw = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < order.size(); ++i) {
    const CardIn& ci = in.cards[static_cast<size_t>(order[i])];
    for (size_t j = i + 1; j < order.size(); ++j) {
      const CardIn& cj = in.cards[static_cast<size_t>(order[j])];
      if (ci.device >= 0 && ci.device == cj.device) return 0.0;
      double bw = 0.0;
      if (pairs) bw = pair_p2p_bi_gbs(pairs, ci.device, cj.device);
      if (bw <= 0.0 && ci.p2p_bw_gbs > 0.0 && cj.p2p_bw_gbs > 0.0) bw = std::min(ci.p2p_bw_gbs, cj.p2p_bw_gbs);
      min_bw = std::min(min_bw, bw);
    }
  }
  return std::isfinite(min_bw) ? min_bw : 0.0;
}

}  // namespace

PlanOut plan_tp_ep(const PlanIn& in, const std::vector<int>& order) {
  PlanOut out;
  out.mode = ParallelMode::TpEp;
  const int K = static_cast<int>(order.size());
  const int NL = static_cast<int>(in.layers.size());
  if (K < 2) {
    out.why = "tp_ep requires >= 2 cards";
    return out;
  }
  if (K > 64) {
    out.why = std::format("tp_ep supports at most 64 peers (got {})", K);
    return out;
  }
  if (NL < 1) {
    out.why = "no layers";
    return out;
  }
  const char* env_tpd = std::getenv("VX_TP_DENSE");
  const bool tp_dense_on =
      (!env_tpd || !*env_tpd || std::atoi(env_tpd) != 0) &&
      in.k_heads > 0 && in.k_heads % K == 0 && in.v_heads > 0 && in.v_heads % K == 0 &&
      in.q_heads > 0 && in.q_heads % K == 0 && in.hc_count > 0 && in.hc_count % K == 0 &&
      in.vocab > 0 && in.vocab % K == 0 && (in.vocab / K) % 4 == 0;
  uint64_t dense_repl = in.ple_layer >= 0 ? in.ple_bytes : 0;
  uint64_t dense_sh = 0;
  uint64_t state_all = in.ple_layer >= 0 ? in.ple_history_bytes : 0;
  uint64_t experts_all = 0;
  uint64_t tree_scratch_all = 0;
  double routed_active_bytes = 0.0;
  const int kv_div = tp_dense_on ? std::min(K, std::max(1, in.kv_heads)) : 1;
  for (int l = 0; l < NL; ++l) {
    const LayerIn& L = in.layers[static_cast<size_t>(l)];
    if (tp_dense_on && L.dense_sharded > 0) {
      dense_sh += L.dense_sharded;
      dense_repl += (L.dense > L.dense_sharded) ? (L.dense - L.dense_sharded) : 0;
    } else {
      dense_repl += L.dense;
    }
    experts_all += L.experts;
    if (L.qsa) {
      state_all += (in.kv_per_qsa_layer + static_cast<uint64_t>(kv_div) - 1) / static_cast<uint64_t>(kv_div) +
                   in.indexer_ring_per_qsa_layer;
    } else {
      state_all += tp_dense_on ? ((in.state_per_gdn_layer + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K))
                               : in.state_per_gdn_layer;
    }
    tree_scratch_all += L.tree_scratch;
    routed_active_bytes += static_cast<double>(L.blob) * static_cast<double>(std::max(1, in.n_used));
  }
  const char* env_shc_p = std::getenv("VX_TP_SHARD_HC");
  const bool shc_p = env_shc_p && *env_shc_p && std::atoi(env_shc_p) != 0;
  // When HC is replicated (default), default-on hc_q8 re-quantizes BF16 HC down/up -> Q8_0 (saves ~47% of ~1.27 GB = ~0.58 GB).
  const uint64_t hc_q8_discount = (tp_dense_on && !shc_p && dense_repl > 800'000'000ull) ? 550'000'000ull : 0ull;
  const uint64_t dense_repl_eff = dense_repl > hc_q8_discount ? (dense_repl - hc_q8_discount) : dense_repl;
  const uint64_t dense_all = dense_repl_eff + (tp_dense_on ? ((dense_sh + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K)) : 0);
  const uint64_t head_per_rank = tp_dense_on ? ((in.head_bytes + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K)) : in.head_bytes;
  const uint64_t slice_experts = (experts_all + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K);
  const double p2p_bw = std::max(5.0, min_order_p2p_bi_gbs(in, order));
  const double reduce_ms_per_layer = tp_dense_on
      ? (shc_p ? (0.014 + (static_cast<double>(std::max(1, in.rows)) * 43520.0 * static_cast<double>(K - 1)) / (p2p_bw * 1e6))
               : (0.005 + (static_cast<double>(std::max(1, in.rows)) * 20480.0 * static_cast<double>(K - 1)) / (p2p_bw * 1e6)))
      : (0.002 + (static_cast<double>(std::max(1, in.rows)) * 8192.0 * static_cast<double>(K - 1)) / (p2p_bw * 1e6));

  double max_stage_ms = 0.0;
  out.stages.reserve(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    const int c_idx = order[static_cast<size_t>(k)];
    const CardIn& cd = in.cards[static_cast<size_t>(c_idx)];
    const bool terminal = (k == K - 1);
    StagePlan st;
    st.card = c_idx;
    st.layer_begin = 0;
    st.layer_end = NL;
    // TP+EP skips S1/S2 miss staging, S3 offload, and S4 workspace; fixed overhead is CUDA context + buffers + graphs.
    st.fixed = tp_dense_on ? std::min<uint64_t>(in.per_card_fixed, 650'000'000ull) : in.per_card_fixed;
    st.dense = dense_all + ((tp_dense_on || terminal) ? head_per_rank : 0);
    st.state = state_all;
    st.workspace = 0;  // S4 workspace disabled on TP+EP ranks
    const char* env_tpm = std::getenv("VX_TP_MTP");
    const bool tp_mtp_on = tp_dense_on && (!env_tpm || !*env_tpm || std::atoi(env_tpm) != 0);
    const auto spec_it = in.spec_stage_bytes.find({cd.device, 0, NL});
    if (spec_it != in.spec_stage_bytes.end()) {
      st.tree = spec_it->second.tree;
      const uint64_t raw_mtp = spec_it->second.mtp ? spec_it->second.mtp : in.mtp_last_bytes;
      if (tp_mtp_on && raw_mtp > 0) {
        st.mtp = (raw_mtp + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K) + 120'000'000ull;
      } else {
        st.mtp = terminal ? spec_it->second.mtp : 0;
      }
    } else {
      st.tree = in.tree_stage_bytes + tree_scratch_all + (k == 0 ? in.tree_first_bytes : 0) +
                (terminal ? in.tree_last_bytes : 0);
      if (tp_mtp_on && in.mtp_last_bytes > 0) {
        st.mtp = (in.mtp_last_bytes + static_cast<uint64_t>(K) - 1) / static_cast<uint64_t>(K) + 120'000'000ull;
      } else {
        st.mtp = terminal ? in.mtp_last_bytes : 0;
      }
    }
    st.expert_total = slice_experts;
    const uint64_t held = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace;
    if (held >= cd.vram) {
      out.fits = false;
      out.why = std::format("tp_ep rank {} (dev {}) held {:.2f} GB exceeds VRAM {:.2f} GB",
                            k, cd.device, held / 1e9, cd.vram / 1e9);
      out.stages.clear();
      return out;
    }
    uint64_t avail_exp = cd.vram - held;
    if (static_cast<size_t>(c_idx) < in.expert_vram_caps_gb.size() &&
        in.expert_vram_caps_gb[static_cast<size_t>(c_idx)] >= 0.0) {
      avail_exp = std::min<uint64_t>(
          avail_exp, static_cast<uint64_t>(in.expert_vram_caps_gb[static_cast<size_t>(c_idx)] * 1e9));
    }
    st.expert_vram = std::min<uint64_t>(avail_exp, st.expert_total);
    st.resident = st.expert_total > 0 ? static_cast<double>(st.expert_vram) / static_cast<double>(st.expert_total) : 1.0;
    st.hit = st.resident >= 0.999999 ? 1.0 : interp(in.hit, st.resident);
    const double spd = std::max(0.1, cd.speed);
    const double read_bytes = static_cast<double>(st.dense) + routed_active_bytes / static_cast<double>(K);
    st.dense_ms = read_bytes / (in.dense_gbs * spd * 1e6) + static_cast<double>(NL) * (in.layer_us * 1e-3 + reduce_ms_per_layer);
    if (st.expert_vram < st.expert_total) {
      const double miss_bytes = (1.0 - st.hit) * (routed_active_bytes / static_cast<double>(K));
      st.miss_ms = miss_bytes / (std::max(0.5, cd.link_gbs) * 1e6);
    }
    max_stage_ms = std::max(max_stage_ms, st.dense_ms + st.miss_ms);
    out.stages.push_back(st);
  }
  out.fits = true;
  out.token_ms = max_stage_ms;
  return out;
}

ParallelMode select_parallel_mode(const PlanIn& in, const std::vector<int>& order,
                                  double* out_min_p2p_gbs, bool* out_tp_ep_fits) {
  const double min_p2p = min_order_p2p_bi_gbs(in, order);
  const PlanOut tp_plan = plan_tp_ep(in, order);
  const bool full_vram = tp_plan.fits && all_stages_full_resident(tp_plan);
  if (out_min_p2p_gbs) *out_min_p2p_gbs = min_p2p;
  if (out_tp_ep_fits) *out_tp_ep_fits = full_vram;

  ParallelMode req = in.parallel_mode;
  if (req == ParallelMode::Auto) {
    if (const char* env_pm = std::getenv("VX_PARALLEL_MODE"); env_pm && *env_pm) {
      ParallelMode parsed = ParallelMode::Auto;
      if (try_parse_parallel_mode(env_pm, parsed)) req = parsed;
    }
  }
  if (order.size() < 2) return ParallelMode::Pipeline;
  if (req == ParallelMode::Pipeline) return ParallelMode::Pipeline;
  if (req == ParallelMode::TpEp) return ParallelMode::TpEp;

  const size_t K = order.size();
  const bool valid_nv_k = (K == 2 || K == 4 || K == 8);
  // NVLink / Gen5-P2P full-VRAM: auto-select TP+EP for power-of-2 worlds (2, 4, 8).
  if (min_p2p >= 50.0 && full_vram && valid_nv_k) return ParallelMode::TpEp;
  // Pure-PCIe Host-L3 Multi-SM Zero-Bounce + NUMA-local TP+EP (72dace1):
  // Proven 2.01-2.31x serving, +19-28% TG, and 1.53x 32K prefill over PP on Gen3 x16 single-switch & Cross-NUMA SYS.
  // Require full-VRAM residency, K in {2, 4}, non-narrow PCIe link (>= 6.0 GB/s), and near-homogeneous VRAM/speed.
  if (full_vram && (K == 2 || K == 4)) {
    double min_link = 1e9, min_spd = 1e9, max_spd = 0.0;
    uint64_t min_v = UINT64_MAX, max_v = 0;
    for (int c_idx : order) {
      const CardIn& cd = in.cards[static_cast<size_t>(c_idx)];
      min_link = (cd.link_gbs > 0.0) ? std::min(min_link, cd.link_gbs) : 0.0;
      min_spd = std::min(min_spd, cd.speed);
      max_spd = std::max(max_spd, cd.speed);
      min_v = std::min(min_v, cd.vram);
      max_v = std::max(max_v, cd.vram);
    }
    const bool fast_pcie = (min_link >= 6.0);
    const bool hom_vram = (max_v > 0 && static_cast<double>(min_v) >= 0.85 * static_cast<double>(max_v));
    const bool hom_spd = (max_spd > 0.0 && min_spd >= 0.70 * max_spd);
    if (fast_pcie && hom_vram && hom_spd) return ParallelMode::TpEp;
  }
  return ParallelMode::Pipeline;
}

namespace {

double plan_imbalance_score(const PlanIn& in, const PlanOut& po) {
  double sum_sq = 0.0;
  const int k_st = static_cast<int>(po.stages.size());
  const bool spec_imb = !in.spec_stage_bytes.empty() || in.mtp_last_bytes > 0;
  for (size_t idx = 0; idx < po.stages.size(); ++idx) {
    const auto& st = po.stages[idx];
    double l = static_cast<double>(st.layer_end - st.layer_begin);
    if (spec_imb && k_st > 1) {
      if (idx == 0) l += 0.60;
      else if (idx + 1 == po.stages.size()) l += (k_st >= 8 ? 2.20 : 1.40);
      else if (k_st >= 8 && idx + 2 == po.stages.size()) l += 1.10;
    }
    sum_sq += l * l;
  }
  return sum_sq;
}

auto unified_plan_sort_key(const PlanIn& in, const PlanOut& p, const std::map<int, int>* dev_share_cnt = nullptr) {
  const bool fits = p.fits;
  const bool full = fits && all_stages_full_resident(p);
  const bool fin = fits && std::isfinite(p.token_ms);
  int adj_same = 0;
  for (size_t k = 0; k + 1 < p.stages.size(); ++k) {
    const int da = in.cards[static_cast<size_t>(p.stages[k].card)].device;
    const int db = in.cards[static_cast<size_t>(p.stages[k + 1].card)].device;
    if (da >= 0 && da == db) ++adj_same;
  }
  int tail_shared = 0;
  if (dev_share_cnt) {
    const size_t ns = p.stages.size();
    const size_t start = ns > 3 ? ns - 3 : 0;
    for (size_t k = start; k < ns; ++k) {
      const int d = in.cards[static_cast<size_t>(p.stages[k].card)].device;
      auto it = dev_share_cnt->find(d);
      if (it != dev_share_cnt->end() && it->second > 1) ++tail_shared;
    }
  }
  double max_st_ms = 0.0;
  for (const auto& st : p.stages) max_st_ms = std::max(max_st_ms, st.dense_ms + st.miss_ms);
  const bool heavy_tail = (in.mtp_last_bytes > 0 || !in.spec_stage_bytes.empty());
  // In L1 pipelined speculative decoding (heavy_tail == true, K >= 2), ~65% of windows end with a doomed
  // overlapped successor: any earlier stage slower than the terminal stage triggers deferred undos and a
  // settle stall of max(0, max_{k < K-1} T_k - T_{K-1}) before the fresh window enters the pipeline.
  // Rank candidates by effective L1 cadence (p.token_ms + 0.65 * settle_stall_ms) while keeping
  // PlanOut::token_ms untouched as pure serial sum_stage_ms + sum_hop_ms.
  double settle_stall_ms = 0.0;
  if (fin && heavy_tail && p.stages.size() >= 2) {
    double prefix_max_ms = 0.0;
    for (size_t k = 0; k + 1 < p.stages.size(); ++k) {
      prefix_max_ms = std::max(prefix_max_ms, p.stages[k].dense_ms + p.stages[k].miss_ms);
    }
    const double last_ms = p.stages.back().dense_ms + p.stages.back().miss_ms;
    settle_stall_ms = std::max(0.0, prefix_max_ms - last_ms);
  }
  const double rank_ms = fin ? (p.token_ms + 0.65 * settle_stall_ms) : std::numeric_limits<double>::max();
  const double off_rank_st_ms = fin ? (max_st_ms + 0.65 * settle_stall_ms) : std::numeric_limits<double>::max();
  const int64_t ms_bucket = !fin ? std::numeric_limits<int64_t>::max()
                                 : static_cast<int64_t>(std::llround(rank_ms * 4.0));
  const int64_t off_max_st_bucket = (!full && fin)
                                        ? static_cast<int64_t>(std::llround(off_rank_st_ms * 20.0))
                                        : 0;
  int starved_stages = 0;
  if (full && p.stages.size() >= 2) {
    for (size_t idx = 0; idx < p.stages.size(); ++idx) {
      const auto& st = p.stages[idx];
      const uint64_t cv = in.cards[static_cast<size_t>(st.card)].vram;
      if (cv < 12'000'000'000ull) continue;
      const uint64_t used = st.fixed + st.dense + st.state + st.tree + st.mtp + st.workspace + st.expert_total;
      const uint64_t free_b = cv > used ? (cv - used) : 0ull;
      const uint64_t min_hr = (idx + 1 == p.stages.size()) ? 1'500'000'000ull : 750'000'000ull;
      if (free_b < min_hr) ++starved_stages;
    }
  }
  const size_t full_stages = full ? p.stages.size() : 0u;
  // When terminal stage carries MTP/spec overhead, prefer largest-VRAM card LAST (both full-VRAM and
  // offloading) to absorb Head+MTP+terminal S4 workspace and eliminate front-stage L1 settle stalls;
  // without MTP and with ample headroom, preserve 32G-first tie-break.
  const int64_t tail_pref = (!p.stages.empty() && (full || heavy_tail))
                                ? (heavy_tail
                                       ? -static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.back().card)].vram >> 10)
                                       : static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.back().card)].vram >> 10))
                                : 0;
  const int64_t head_pref = (!p.stages.empty() && (full || heavy_tail))
                                ? (heavy_tail
                                       ? static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.front().card)].vram >> 10)
                                       : -static_cast<int64_t>(in.cards[static_cast<size_t>(p.stages.front().card)].vram >> 10))
                                : 0;
  const int64_t imb_bucket = fin ? static_cast<int64_t>(std::llround(plan_imbalance_score(in, p) * 100.0))
                                 : std::numeric_limits<int64_t>::max();
  const double exact_ms = rank_ms;
  return std::make_tuple(fits ? 0 : 1, full ? 0 : 1, adj_same, tail_shared, starved_stages, ms_bucket,
                         off_max_st_bucket, full_stages, tail_pref, head_pref, imb_bucket, exact_ms, p.stages.size());
}

}  // namespace

std::vector<PlanOut> plan_candidates(const PlanIn& in, int keep) {
  const int n = static_cast<int>(in.cards.size());
  std::vector<PlanOut> all;
  auto pkg_of_card = [&](int c) {
    const int s = in.cards[static_cast<size_t>(c)].socket_id;
    return s >= 0 ? s : 999;
  };
  auto better_plan = [&](const PlanOut& a, const PlanOut& b) {
    return unified_plan_sort_key(in, a) < unified_plan_sort_key(in, b);
  };
  std::vector<std::vector<int>> subsets;
  if (n <= 10) {
    for (int mask = 1; mask < (1 << n); ++mask) {
      std::vector<int> s;
      for (int c = 0; c < n; ++c)
        if (mask & (1 << c)) s.push_back(c);
      subsets.push_back(std::move(s));
    }
  } else {
    for (int c = 0; c < n; ++c) subsets.push_back({c});
    std::vector<int> by_vram(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) by_vram[static_cast<size_t>(c)] = c;
    std::stable_sort(by_vram.begin(), by_vram.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t la = std::llround(ca.link_gbs * 1e4), lb = std::llround(cb.link_gbs * 1e4);
      const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
      return std::make_tuple(ca.vram, la, sa) > std::make_tuple(cb.vram, lb, sb);
    });
    const int max_k = in.layers.empty() ? n : std::min(n, static_cast<int>(in.layers.size()));
    for (int k = 2; k <= max_k; ++k) {
      std::vector<int> s(static_cast<size_t>(k));
      for (int c = 0; c < k; ++c) s[static_cast<size_t>(c)] = c;
      subsets.push_back(s);
      std::vector<int> vs(by_vram.begin(), by_vram.begin() + k);
      std::sort(vs.begin(), vs.end());
      if (vs != s) subsets.push_back(std::move(vs));
    }
  }
  for (const auto& base_order : subsets) {

    // Order A: existing PCI / NUMA topology order
    std::vector<int> ord_pci = base_order;
    std::stable_sort(ord_pci.begin(), ord_pci.end(), [&](int a, int b) {
      const int pa = pkg_of_card(a), pb = pkg_of_card(b);
      if (pa != pb) return pa < pb;
      const int na = in.cards[static_cast<size_t>(a)].numa_node, nb = in.cards[static_cast<size_t>(b)].numa_node;
      if (na != nb && na >= 0 && nb >= 0) return na < nb;
      return a < b;
    });

    // Order B: compute speed ascending (fastest card at the last stage for Head + MTP)
    std::vector<int> ord_speed = ord_pci;
    std::stable_sort(ord_speed.begin(), ord_speed.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
      const int64_t la = std::llround(ca.link_gbs * 1e4), lb = std::llround(cb.link_gbs * 1e4);
      return std::make_tuple(sa, ca.vram, la) < std::make_tuple(sb, cb.vram, lb);
    });

    // Order C: VRAM capacity ascending (largest-VRAM card at the last stage for Head + MTP when spilling)
    std::vector<int> ord_vram = ord_pci;
    std::stable_sort(ord_vram.begin(), ord_vram.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
      const int64_t la = std::llround(ca.link_gbs * 1e4), lb = std::llround(cb.link_gbs * 1e4);
      return std::make_tuple(ca.vram, sa, la) < std::make_tuple(cb.vram, sb, lb);
    });

    // VRAM-descending order: VRAM capacity descending (largest-VRAM dual-rank card at Stage 0, fast single-rank card at Stage N-1 when 100% resident)
    std::vector<int> ord_vram_desc = ord_pci;
    std::stable_sort(ord_vram_desc.begin(), ord_vram_desc.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
      const int64_t la = std::llround(ca.link_gbs * 1e4), lb = std::llround(cb.link_gbs * 1e4);
      return std::make_tuple(-static_cast<int64_t>(ca.vram >> 10), sa, la) <
             std::make_tuple(-static_cast<int64_t>(cb.vram >> 10), sb, lb);
    });

    // Order C3: lead socket first, VRAM descending within each socket
    int lead_pkg = 999;
    uint64_t max_vram_seen = 0;
    for (int c_idx : ord_pci) {
      const uint64_t v = in.cards[static_cast<size_t>(c_idx)].vram;
      if (v > max_vram_seen) {
        max_vram_seen = v;
        lead_pkg = pkg_of_card(c_idx);
      }
    }
    std::vector<int> ord_pkg_vram_desc = ord_pci;
    std::stable_sort(ord_pkg_vram_desc.begin(), ord_pkg_vram_desc.end(), [&](int a, int b) {
      const int pa = pkg_of_card(a), pb = pkg_of_card(b);
      if (pa != pb) {
        if (pa == lead_pkg) return true;
        if (pb == lead_pkg) return false;
        return pa < pb;
      }
      return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
    });

    // Order C4: non-lead sockets first, lead socket last, VRAM ascending within each socket (<=1 cross-socket hop, largest VRAM last)
    std::vector<int> ord_pkg_vram_asc = ord_pci;
    std::stable_sort(ord_pkg_vram_asc.begin(), ord_pkg_vram_asc.end(), [&](int a, int b) {
      const int pa = pkg_of_card(a), pb = pkg_of_card(b);
      if (pa != pb) {
        if (pa == lead_pkg) return false;
        if (pb == lead_pkg) return true;
        return pa < pb;
      }
      return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
    });

    // Order D: effective PCIe link bandwidth ascending (accounts for PLX shared upstream cap)
    auto eff_link = [](const CardIn& c) {
      return (c.upstream_group >= 0 && c.upstream_cap_gbs > 0.0)
                 ? std::min(c.link_gbs, c.upstream_cap_gbs * 0.5)
                 : c.link_gbs;
    };
    std::vector<int> ord_link = ord_pci;
    std::stable_sort(ord_link.begin(), ord_link.end(), [&](int a, int b) {
      const auto& ca = in.cards[static_cast<size_t>(a)];
      const auto& cb = in.cards[static_cast<size_t>(b)];
      const int64_t la = std::llround(eff_link(ca) * 1e4), lb = std::llround(eff_link(cb) * 1e4);
      const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
      return std::make_tuple(la, sa, ca.vram) < std::make_tuple(lb, sb, cb.vram);
    });

    std::vector<std::vector<int>> unique_orders;
    auto add_ord = [&](const std::vector<int>& o) {
      if (std::find(unique_orders.begin(), unique_orders.end(), o) == unique_orders.end())
        unique_orders.push_back(o);
    };
    for (auto& cand_ord : {ord_pci, ord_speed, ord_vram, ord_vram_desc, ord_pkg_vram_desc, ord_pkg_vram_asc, ord_link}) add_ord(cand_ord);
    if (base_order.size() <= 3) {
      std::vector<int> perm = base_order;
      std::sort(perm.begin(), perm.end());
      do {
        add_ord(perm);
      } while (std::next_permutation(perm.begin(), perm.end()));
    }

    PlanOut best_for_subset;
    for (const auto& ord : unique_orders) {
      PlanOut p = plan_split(in, ord);
      if (!p.fits) continue;
      if (!best_for_subset.fits || better_plan(p, best_for_subset)) best_for_subset = std::move(p);
    }
    if (best_for_subset.fits) all.push_back(std::move(best_for_subset));
  }
  std::sort(all.begin(), all.end(), better_plan);
  if (static_cast<int>(all.size()) > keep) all.resize(static_cast<size_t>(keep));
  return all;
}

PlanOut select_auto_stage_plan(const PlanIn& in) {
  if (in.layers.empty() || in.cards.empty()) return {};
  const auto cands = plan_candidates(in, 1);
  if (!cands.empty() && cands.front().fits) return cands.front();
  return {};
}

std::vector<int> select_auto_stages(const PlanIn& in) {
  if (!in.layers.empty()) {
    const PlanOut best = select_auto_stage_plan(in);
    if (best.fits) {
      std::vector<int> out;
      out.reserve(best.stages.size());
      for (const auto& stage : best.stages) out.push_back(stage.card);
      return out;
    }
  }
  int n_wide = 0;
  uint64_t max_wide_vram = 0;
  for (const auto& c : in.cards) {
    if (!plan::is_narrow_pcie_link(c.link_gbs)) {
      ++n_wide;
      max_wide_vram = std::max(max_wide_vram, c.vram);
    }
  }
  static std::mutex narrow_log_mu;
  static std::map<int, bool> narrow_logged;
  std::vector<int> out;
  for (size_t i = 0; i < in.cards.size(); ++i) {
    const auto& c = in.cards[i];
    if (n_wide >= 2 && plan::is_narrow_pcie_link(c.link_gbs) && c.vram <= max_wide_vram) {
      bool first_notice = false;
      {
        std::lock_guard<std::mutex> lk(narrow_log_mu);
        if (!narrow_logged[c.device]) {
          narrow_logged[c.device] = true;
          first_notice = true;
        }
      }
      if (first_notice) {
        std::fprintf(stderr,
                     "s7: excluding narrow-link card %d (%s, %.1f GB, %.1f GB/s) from auto stage selection; pass explicit --stages to include\n",
                     c.device, c.label.c_str(), static_cast<double>(c.vram) / 1e9, c.link_gbs);
      }
      continue;
    }
    out.push_back(static_cast<int>(i));
  }
  std::stable_sort(out.begin(), out.end(), [&](int a, int b) {
    const auto& ca = in.cards[static_cast<size_t>(a)];
    const auto& cb = in.cards[static_cast<size_t>(b)];
    const int64_t sa = std::llround(ca.speed * 1e4), sb = std::llround(cb.speed * 1e4);
    const int64_t la = std::llround(ca.link_gbs * 1e4), lb = std::llround(cb.link_gbs * 1e4);
    return std::make_tuple(ca.vram, sa, la) > std::make_tuple(cb.vram, sb, lb);
  });
  return out;
}

PipelineConfig pipeline_from_options(const std::map<std::string, std::string>& o, const gpu::Config& base, const gguf::ModelFiles& mf,
                                     const model::ModelBinding& mb, const spec::SpecConfig* spec_cfg) {
  auto get = [&](const char* k, const std::string& d) {
    const auto it = o.find(k);
    return it == o.end() ? d : it->second;
  };
  PipelineConfig pc;
  pc.base = base;
  if (o.count("opt-in") || o.count("disable")) {
    kern::validate_selection_csv(get("opt-in", ""), o.count("opt-in") != 0,
                                 get("disable", ""), o.count("disable") != 0);
    if (o.count("opt-in")) pc.base.sel.opt_in = kern::split_selection_csv(get("opt-in", ""), "--opt-in");
    if (o.count("disable")) {
      const std::string dis = get("disable", "");
      pc.base.sel.disable = (dis == "none") ? std::vector<std::string>{} : kern::split_selection_csv(dis, "--disable");
    }
  }
  kern::validate_selection_options(pc.base.sel);
  if (o.count("kv")) {
    const std::string kv_opt = get("kv", "");
    if (!kv_opt.empty() && kv_opt != "auto") {
      pc.base.kv_mode = parse_kv_mode(kv_opt);
      if (!pc.base.kv_mode.has_value()) {
        fail("--kv {}: expected f16, k32, f32, i8, or auto", kv_opt);
      }
    }
  }
  const std::vector<int> devs = int_list(get("stages", ""));
  if (devs.empty()) fail("--stages: list the CUDA devices of the stages, e.g. 0,1");
  const int n = static_cast<int>(devs.size());
  const auto stage_ram = explicit_stage_ram(o, devs.size());  // validate before any inventory or stage preparation
  const auto cpus = split_str(get("stage-cpus", ""), '/');
  if (!cpus.empty() && cpus.size() != devs.size())
    fail("s7: stage-cpus needs {} entries (/ separated), got {}", devs.size(), cpus.size());
  const auto lcpus = split_str(get("stage-load-cpus", ""), '/');
  if (!lcpus.empty() && lcpus.size() != devs.size())
    fail("s7: stage-load-cpus needs {} entries (/ separated), got {}", devs.size(), lcpus.size());
  const auto vram = split_str(get("stage-expert-vram-gb", ""), '/');
  if (!vram.empty() && vram.size() != devs.size())
    fail("s7: stage-expert-vram-gb needs {} entries (/ separated), got {}", devs.size(), vram.size());
  const std::string split = get("split", "auto");
  ParallelMode req_pm = ParallelMode::Auto;
  if (const char* env_pm = std::getenv("VX_PARALLEL_MODE"); env_pm && *env_pm) {
    if (!try_parse_parallel_mode(env_pm, req_pm))
      fail("VX_PARALLEL_MODE={}: expected auto, pp, tp_ep, or hybrid", env_pm);
  }
  if (o.count("parallel")) {
    const std::string pm_str = get("parallel", "");
    if (!pm_str.empty()) {
      const bool numeric = std::all_of(pm_str.begin(), pm_str.end(), [](unsigned char ch) { return ch >= '0' && ch <= '9'; });
      if (!numeric && !try_parse_parallel_mode(pm_str, req_pm))
        fail("--parallel {}: expected auto, pp, tp_ep, hybrid, or a replica count", pm_str);
    }
  }
  std::vector<std::pair<int, int>> ranges;
  std::vector<int> chosen_order(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) chosen_order[static_cast<size_t>(i)] = i;
  probe::Options po;
  if (get("stages", "") != "auto") po.devices = devs;
  const probe::Result pr = probe::load_or_run_cached(po, &probe::probe_gpus);
  for (const auto& mbw : pr.membw) {
    if (mbw.node < 0 && mbw.read_gbs > pc.base.cached_cpu_bw_gbs) pc.base.cached_cpu_bw_gbs = mbw.read_gbs;
  }
  std::map<int, int> dev_share_cnt;
  for (int d : devs) dev_share_cnt[d]++;
  std::vector<double> sim_link_gbs;
  if (const char* el = std::getenv("VX_SIM_STAGE_LINK_GBS"); el && *el) {
    for (const auto& tok : split_str(el, ','))
      if (!tok.empty()) sim_link_gbs.push_back(std::stod(tok));
  } else if (const char* el1 = std::getenv("VX_SIM_LINK_GBS"); el1 && *el1) {
    for (const auto& tok : split_str(el1, ','))
      if (!tok.empty()) sim_link_gbs.push_back(std::stod(tok));
  }
  const bool quiet_preselect = o.count("vx_quiet_preselect") > 0;
  std::vector<uint64_t> card_vram_by_idx(static_cast<size_t>(n), 0);
  std::vector<bool> sim_vram_by_idx(static_cast<size_t>(n), false);
  std::vector<bool> wddm_stage_by_idx(static_cast<size_t>(n), false);
  for (int idx = 0; idx < n; ++idx) {
    const int d = devs[static_cast<size_t>(idx)];
    uint64_t v = 0;
    std::string drv_model;
    for (const auto& g : pr.gpus)
      if (g.index == d) {
        v = g.vram_total;
        drv_model = g.driver_model;
      }
    if (!v) fail("--stages: no CUDA device {}", d);
    const int share = std::max(1, dev_share_cnt[d]);
    if (share > 1) v /= static_cast<uint64_t>(share);
    const uint64_t sim_v = gpu::sim_vram_bytes_for_device(idx, v);
    if (sim_v > 0 && sim_v != v) {
      v = sim_v;
      sim_vram_by_idx[static_cast<size_t>(idx)] = true;
      if (!quiet_preselect) {
        std::printf("s7: [SIM_VRAM stage %d (device %d): %.2f GiB]\n", idx, d, static_cast<double>(v) / 1073741824.0);
      }
    } else {
#if defined(_WIN32)
      if (drv_model != "tcc") {
        v = std::min<uint64_t>(v, gpu::wddm_proc_cap_bytes(v, false) / static_cast<uint64_t>(share));
        wddm_stage_by_idx[static_cast<size_t>(idx)] = true;
      }
#else
      (void)drv_model;
#endif
    }
    card_vram_by_idx[static_cast<size_t>(idx)] = v;
  }
#if defined(_WIN32)
  if (n > 1) {
    uint64_t sum_wddm_vram = 0;
    int n_wddm = 0;
    for (int idx = 0; idx < n; ++idx) {
      if (wddm_stage_by_idx[static_cast<size_t>(idx)]) {
        sum_wddm_vram += card_vram_by_idx[static_cast<size_t>(idx)];
        ++n_wddm;
      }
    }
    if (n_wddm > 1) {
      const auto mi = platform::memory_info();
      if (mi.commit_avail > 0) {
        const uint64_t wddm_commit_cap =
            mi.commit_avail > (4ULL << 30) ? (mi.commit_avail - (4ULL << 30)) : (mi.commit_avail * 3ULL / 4ULL);
        if (sum_wddm_vram > wddm_commit_cap && sum_wddm_vram > 0) {
          const double scale = static_cast<double>(wddm_commit_cap) / static_cast<double>(sum_wddm_vram);
          for (int idx = 0; idx < n; ++idx) {
            if (wddm_stage_by_idx[static_cast<size_t>(idx)]) {
              card_vram_by_idx[static_cast<size_t>(idx)] =
                  static_cast<uint64_t>(static_cast<double>(card_vram_by_idx[static_cast<size_t>(idx)]) * scale);
            }
          }
        }
      }
    }
  }
#else
  (void)wddm_stage_by_idx;
#endif
  bool prefer_host_link = false;
  if (split == "auto" && req_pm == ParallelMode::Hybrid) {
    if (n < 3) fail("--parallel hybrid requires at least 3 cards, got {}", n);
    const int tp_w = (n >= 5) ? 4 : (n - 1);
    const int n_prefix = n - tp_w;
    const int per_prefix = std::max(1, mb.hp.n_layer / n);
    int cur = 0;
    for (int k = 0; k < n_prefix; ++k) {
      ranges.emplace_back(cur, cur + per_prefix);
      cur += per_prefix;
    }
    for (int k = n_prefix; k < n; ++k) ranges.emplace_back(cur, mb.hp.n_layer);
    pc.mode = ParallelMode::Hybrid;
    pc.tp_stage_begin = n_prefix;
  } else if (split == "auto") {
    const auto ci_auto = platform::cpu_info();
    auto pkg_of_node = [&](int node) {
      if (node < 0) return -1;
      for (const auto& lc : ci_auto.cpus)
        if (lc.numa_node == node) return lc.package;
      return -1;
    };
    std::vector<CardIn> cards;
    std::vector<int> card_sm_clk;
    std::vector<double> solo_h2d;
    struct BwCache { double h2d = 0.0, d2h = 0.0, hbm = 0.0; };
    static std::mutex bw_mu;
    static std::map<int, BwCache> bw_cache;
    static std::map<std::pair<std::vector<int>, std::vector<double>>, probe::MultiGpuProbe> topo_cache;
    static double cached_host_bw_gbs = -1.0;
    probe::MultiGpuProbe mtopo;
    ScopedPairTopo pair_scope(nullptr);
    for (int idx = 0; idx < n; ++idx) {
      const int d = devs[static_cast<size_t>(idx)];
      CardIn c;
      c.device = d;
      int sm_clk = 0;
      for (const auto& g : pr.gpus)
        if (g.index == d) {
          c.label = g.name;
          c.vram = card_vram_by_idx[static_cast<size_t>(idx)];
          c.numa_node = g.numa_node;
          c.socket_id = pkg_of_node(g.numa_node);
          c.arch_cc = g.cc_major * 10 + g.cc_minor;
          c.integrated = g.integrated;
          sm_clk = g.sm_clock_max_mhz;
          // Reuse cached probe H2D/D2H/HBM first; fall back to direct DMA measurement only if missing.
          double h2d = 0.0, d2h = 0.0, hbm = 0.0;
          for (const auto& lm : pr.links) {
            if (lm.gpu == d) {
              h2d = lm.h2d_gbs;
              d2h = lm.d2h_gbs;
              hbm = lm.hbm_gbs;
              break;
            }
          }
          if (h2d == 0.0 && d2h == 0.0 && hbm == 0.0) {
            std::lock_guard<std::mutex> lk(bw_mu);
            auto it_bw = bw_cache.find(d);
            if (it_bw != bw_cache.end()) {
              h2d = it_bw->second.h2d;
              d2h = it_bw->second.d2h;
              hbm = it_bw->second.hbm;
            }
          }
          if (h2d == 0.0 && d2h == 0.0 && hbm == 0.0) {
            probe::measure_device_bandwidth(d, h2d, d2h, hbm);
            std::lock_guard<std::mutex> lk(bw_mu);
            bw_cache[d] = {h2d, d2h, hbm};
          }
          kern::CardKey ck;
          ck.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max, h2d > 0.0);
          const int eff_gen = ck.pcie_gen;
          const int eff_width = ck.pcie_width;
          const double lane = eff_gen >= 4 ? 1.97 : eff_gen == 3 ? 0.985 : 0.5;
          const double nom_link = eff_width > 0 ? 0.81 * lane * eff_width : 6.4;
          const double h2d_q = std::round(h2d * 5.0) * 0.2;
          const double hbm_q = std::round(hbm / 25.0) * 25.0;
          c.link_gbs = h2d_q > 0.0 ? h2d_q : nom_link;
          if (!sim_link_gbs.empty()) {
            const double sl = sim_link_gbs[std::min<size_t>(static_cast<size_t>(idx), sim_link_gbs.size() - 1)];
            if (sl > 0.0) c.link_gbs = sl;
          }
          const double est_hbm = plan::estimate_unprobed_hbm_gbs(
              g.cc_major, g.cc_minor, c.vram, g.mem_clock_max_mhz, g.integrated);
          c.vram_bw_gbs = hbm_q > 0.0 ? hbm_q : est_hbm;
          const double bw_ratio = c.vram_bw_gbs / 825.0;
          const double clk_ratio = g.sm_clock_max_mhz > 0 ? (static_cast<double>(g.sm_clock_max_mhz) / 1530.0) : bw_ratio;
          c.speed = (hbm_q > 0.0 && g.sm_clock_max_mhz > 0) ? (0.65 * bw_ratio + 0.35 * clk_ratio)
                                                            : (hbm_q > 0.0 ? bw_ratio : (0.65 * bw_ratio + 0.35 * clk_ratio));
        }
      if (!c.vram) fail("--stages: no CUDA device {}", d);
      solo_h2d.push_back(c.link_gbs);
      cards.push_back(c);
      card_sm_clk.push_back(sm_clk);
    }
    // Snap single-shot HBM bandwidth measurement jitter across cards of the same architecture (within 2.5% of arch max
    // and only when SM clock is also within 3% so PCIe V100 1380 MHz and SXM2 V100 1530 MHz retain distinct speeds).
    for (size_t i = 0; i < cards.size(); ++i) {
      double max_bw = cards[i].vram_bw_gbs, max_spd = cards[i].speed;
      int max_clk = card_sm_clk[i];
      for (size_t j = 0; j < cards.size(); ++j) {
        if (cards[j].arch_cc == cards[i].arch_cc && cards[j].vram_bw_gbs > max_bw) {
          max_bw = cards[j].vram_bw_gbs;
          max_spd = cards[j].speed;
          max_clk = card_sm_clk[j];
        }
      }
      const bool clk_close = (card_sm_clk[i] <= 0 || max_clk <= 0) ||
                             (std::abs(card_sm_clk[i] - max_clk) <= 0.03 * static_cast<double>(max_clk));
      if (max_bw > 0.0 && std::abs(cards[i].vram_bw_gbs - max_bw) <= 0.025 * max_bw && clk_close) {
        cards[i].vram_bw_gbs = max_bw;
        cards[i].speed = max_spd;
      }
    }
    if (devs.size() >= 2) {
      bool have_topo = false;
      const auto topo_key = std::make_pair(devs, solo_h2d);
      {
        std::lock_guard<std::mutex> lk(bw_mu);
        auto it_tp = topo_cache.find(topo_key);
        if (it_tp != topo_cache.end()) {
          mtopo = it_tp->second;
          have_topo = true;
        }
      }
      if (!have_topo) {
        mtopo = probe::probe_multi_topology(devs, pr.gpus, solo_h2d);
        std::lock_guard<std::mutex> lk(bw_mu);
        topo_cache[topo_key] = mtopo;
      }
      pair_scope.reset(&mtopo.pairs);
      for (size_t i = 0; i < cards.size(); ++i) {
        cards[i].upstream_group = mtopo.upstream_group[i];
        cards[i].upstream_cap_gbs = mtopo.upstream_cap_gbs[i];
        cards[i].nvlink = mtopo.has_nvlink[i];
        cards[i].p2p_bw_gbs = 0.0;
        cards[i].topo_note = mtopo.topo_notes[i];
      }
    }
    double host_dram_bw_gbs = pc.base.cached_cpu_bw_gbs;
    if (const char* shbw = std::getenv("VX_SIM_HOST_BW_GBS"); shbw && *shbw) {
      host_dram_bw_gbs = std::max(0.0, std::atof(shbw));
    } else if (host_dram_bw_gbs <= 0.0) {
      {
        std::lock_guard<std::mutex> lk(bw_mu);
        host_dram_bw_gbs = cached_host_bw_gbs;
      }
      if (host_dram_bw_gbs < 0.0) {
        probe::Options hpo;
        hpo.measure_memory = true;
        hpo.measure_links = false;
        const probe::Result hpr = probe::probe_host(hpo);
        double measured_bw = 0.0;
        for (const auto& mbw : hpr.membw) {
          if (mbw.node < 0) measured_bw = std::max(measured_bw, mbw.read_gbs);
        }
        std::lock_guard<std::mutex> lk(bw_mu);
        cached_host_bw_gbs = measured_bw;
        host_dram_bw_gbs = measured_bw;
      }
    }
    if (host_dram_bw_gbs > 0.0 && pc.base.cached_cpu_bw_gbs <= 0.0) pc.base.cached_cpu_bw_gbs = host_dram_bw_gbs;
    const KvMode km = gpu::resolve_kv_mode(pc.base);
    PlanIn in = plan_input(mf, mb, cards, pc.base.max_context, pc.base.max_requests, kv_k_bytes(km), km);
    in.host_cpu_bw_gbs = host_dram_bw_gbs;
    in.host_physical_cores = ci_auto.physical_cores;
    in.topo_pairs = mtopo.pairs;
    in.parallel_mode = req_pm;
    configure_startup_budget(in, mf, mb, o, &pc.base);
    const auto vram_caps = split_str(get("stage-expert-vram-gb", ""), '/');
    for (size_t k = 0; !in.startup_budget->expert_vram_track_override && k < vram_caps.size() && k < in.cards.size(); ++k)
      if (!vram_caps[k].empty()) {
        const double cap = std::stod(vram_caps[k]);
        if (!std::isfinite(cap) || (cap >= 0 && cap > static_cast<double>(std::numeric_limits<uint64_t>::max()) / 1e9))
          fail("s7: invalid per-stage expert VRAM cap");
        in.expert_vram_caps_gb[k] = cap;
      }
    if (spec_cfg) measure_spec_ranges(in, mf, mb, pc.base, *spec_cfg);
    const bool is_auto_stages =
        get("stages", "") == "auto" && cpus.empty() && lcpus.empty() && vram.empty() && stage_ram.empty();
    PlanOut auto_plan;
    if (is_auto_stages) {
      auto_plan = select_auto_stage_plan(in);
      if (auto_plan.fits && !auto_plan.stages.empty()) {
        chosen_order.clear();
        for (const auto& st : auto_plan.stages) chosen_order.push_back(st.card);
      } else {
        const auto auto_ord = select_auto_stages(in);
        if (!auto_ord.empty()) chosen_order = auto_ord;
      }
    }
    const char* env_auto_tpep = std::getenv("VX_AUTO_TP_EP");
    const bool allow_auto_tpep = (!env_auto_tpep || !*env_auto_tpep) ? true : (std::atoi(env_auto_tpep) != 0);
    const ParallelMode sel_mode =
        (req_pm == ParallelMode::Auto && !allow_auto_tpep) ? ParallelMode::Pipeline
                                                           : select_parallel_mode(in, chosen_order);
    // Auto-Hybrid for mixed topologies (e.g. 2x PCIe + 4x NVLink when 4x NVLink alone cannot hold the whole model):
    // Detect an NVLink clique W in {4, 2} with P >= 1 prefix cards and verify full-VRAM Hybrid feasibility.
    bool auto_hybrid_ok = false;
    std::vector<int> auto_hybrid_order;
    std::vector<std::pair<int, int>> auto_hybrid_ranges;
    int auto_hybrid_tp_begin = -1;
    if (req_pm == ParallelMode::Auto && allow_auto_tpep && sel_mode == ParallelMode::Pipeline &&
        chosen_order.size() >= 3) {
      std::vector<int> nv_clique, pcie_prefix;
      for (int c_idx : chosen_order) {
        if (in.cards[static_cast<size_t>(c_idx)].nvlink) nv_clique.push_back(c_idx);
        else pcie_prefix.push_back(c_idx);
      }
      const size_t W = nv_clique.size(), P = pcie_prefix.size();
      if (P >= 1 && (W == 4 || W == 2) && min_order_p2p_bi_gbs(in, nv_clique) >= 50.0) {
        // Verify NVLink clique has homogeneous VRAM and full-VRAM Hybrid fits all layers.
        uint64_t nv_min = UINT64_MAX, nv_max = 0;
        for (int c_idx : nv_clique) {
          nv_min = std::min(nv_min, in.cards[static_cast<size_t>(c_idx)].vram);
          nv_max = std::max(nv_max, in.cards[static_cast<size_t>(c_idx)].vram);
        }
        const int NL = static_cast<int>(in.layers.size());
        const int per_prefix = std::max(1, NL / static_cast<int>(P + W));
        const int tp_start = static_cast<int>(P) * per_prefix;
        if (nv_max > 0 && static_cast<double>(nv_min) >= 0.85 * static_cast<double>(nv_max) && tp_start < NL) {
          // Check prefix PP stages and terminal TP+EP suffix all fit 100% in VRAM.
          bool all_fit = true;
          int cur = 0;
          for (size_t pi = 0; pi < P && all_fit; ++pi) {
            double sms = 0.0;
            const StagePlan pst = stage_cost(in, pcie_prefix[pi], cur, cur + per_prefix, false, &sms, nullptr, true);
            if (!std::isfinite(sms) || pst.expert_vram < pst.expert_total) all_fit = false;
            cur += per_prefix;
          }
          if (all_fit) {
            PlanIn suf = in;
            suf.layers.assign(in.layers.begin() + tp_start, in.layers.end());
            suf.spec_stage_bytes.clear();
            const PlanOut tp_suf = plan_tp_ep(suf, nv_clique);
            if (tp_suf.fits && all_stages_full_resident(tp_suf)) {
              auto_hybrid_ok = true;
              auto_hybrid_order = pcie_prefix;
              auto_hybrid_order.insert(auto_hybrid_order.end(), nv_clique.begin(), nv_clique.end());
              cur = 0;
              for (size_t pi = 0; pi < P; ++pi) {
                auto_hybrid_ranges.emplace_back(cur, cur + per_prefix);
                cur += per_prefix;
              }
              for (size_t wi = 0; wi < W; ++wi) auto_hybrid_ranges.emplace_back(tp_start, NL);
              auto_hybrid_tp_begin = static_cast<int>(P);
            }
          }
        }
      }
    }
    if (auto_hybrid_ok) {
      pc.mode = ParallelMode::Hybrid;
      pc.tp_stage_begin = auto_hybrid_tp_begin;
      chosen_order = std::move(auto_hybrid_order);
      ranges = std::move(auto_hybrid_ranges);
      if (!quiet_preselect) {
        std::printf("s7 planner (auto hybrid): %d prefix PP + %zu terminal NVLink TP+EP (split at layer %d)\n",
                    auto_hybrid_tp_begin, chosen_order.size() - static_cast<size_t>(auto_hybrid_tp_begin),
                    ranges[static_cast<size_t>(auto_hybrid_tp_begin)].first);
      }
    } else if (sel_mode == ParallelMode::TpEp && chosen_order.size() >= 2) {
      PlanOut tp_p = plan_tp_ep(in, chosen_order);
      if (!tp_p.fits) fail("--parallel tp_ep: {}", tp_p.why);
      const char* env_allow_part_tp = std::getenv("VX_ALLOW_PARTIAL_TP_EP");
      const bool allow_part_tp = env_allow_part_tp && *env_allow_part_tp && std::atoi(env_allow_part_tp) != 0;
      if (!allow_part_tp && !all_stages_full_resident(tp_p)) {
        for (size_t rk = 0; rk < tp_p.stages.size(); ++rk) {
          const auto& st = tp_p.stages[rk];
          if (st.expert_vram < st.expert_total) {
            const auto& cd = in.cards[static_cast<size_t>(st.card)];
            fail("--parallel tp_ep requires full per-rank VRAM residency, but rank {} (dev {}) fits only {:.2f}/{:.2f} GB of its expert slice (expert_vram < expert_total); use --parallel pp or --parallel auto",
                 rk, cd.device, st.expert_vram / 1e9, st.expert_total / 1e9);
          }
        }
        fail("--parallel tp_ep requires full per-rank VRAM residency (expert_vram < expert_total); use --parallel pp or --parallel auto");
      }
      pc.mode = ParallelMode::TpEp;
      if (!quiet_preselect) {
        std::printf("s7 planner (tp_ep): %s\n", tp_p.describe(in).c_str());
      }
      chosen_order.clear();
      for (const auto& st : tp_p.stages) {
        chosen_order.push_back(st.card);
        ranges.emplace_back(st.layer_begin, st.layer_end);
      }
    } else {
    PlanOut p;
    if (is_auto_stages && auto_plan.fits) {
      p = std::move(auto_plan);
    } else {
      std::vector<int> ord_vram_asc = chosen_order;
      std::stable_sort(ord_vram_asc.begin(), ord_vram_asc.end(), [&](int a, int b) {
        return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
      });
      std::vector<int> ord_vram_desc = chosen_order;
      std::stable_sort(ord_vram_desc.begin(), ord_vram_desc.end(), [&](int a, int b) {
        if (in.cards[static_cast<size_t>(a)].vram != in.cards[static_cast<size_t>(b)].vram)
          return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
        return in.cards[static_cast<size_t>(a)].link_gbs > in.cards[static_cast<size_t>(b)].link_gbs;
      });
      auto pkg_of_card = [&](int c_idx) {
        return in.cards[static_cast<size_t>(c_idx)].socket_id;
      };
      int lead_pkg = -1;
      uint64_t max_vram_seen = 0;
      for (int c_idx : chosen_order) {
        const uint64_t v = in.cards[static_cast<size_t>(c_idx)].vram;
        if (v > max_vram_seen) {
          max_vram_seen = v;
          lead_pkg = pkg_of_card(c_idx);
        }
      }
      std::vector<int> ord_pkg_vram_desc = chosen_order;
      std::stable_sort(ord_pkg_vram_desc.begin(), ord_pkg_vram_desc.end(), [&](int a, int b) {
        const int pa = pkg_of_card(a), pb = pkg_of_card(b);
        if (pa != pb) {
          if (pa == lead_pkg) return true;
          if (pb == lead_pkg) return false;
          return pa < pb;
        }
        return in.cards[static_cast<size_t>(a)].vram > in.cards[static_cast<size_t>(b)].vram;
      });
      std::vector<int> ord_pkg_vram_asc = chosen_order;
      std::stable_sort(ord_pkg_vram_asc.begin(), ord_pkg_vram_asc.end(), [&](int a, int b) {
        const int pa = pkg_of_card(a), pb = pkg_of_card(b);
        if (pa != pb) {
          if (pa == lead_pkg) return false;
          if (pb == lead_pkg) return true;
          return pa < pb;
        }
        return in.cards[static_cast<size_t>(a)].vram < in.cards[static_cast<size_t>(b)].vram;
      });
      auto interleave_by_device = [&](const std::vector<int>& base_ord) {
        std::map<int, int> seen;
        std::vector<std::vector<int>> passes;
        for (int c_idx : base_ord) {
          const int d = in.cards[static_cast<size_t>(c_idx)].device;
          const size_t p_idx = static_cast<size_t>(seen[d]++);
          if (passes.size() <= p_idx) passes.resize(p_idx + 1);
          passes[p_idx].push_back(c_idx);
        }
        std::vector<int> out;
        out.reserve(base_ord.size());
        for (const auto& pass : passes)
          out.insert(out.end(), pass.begin(), pass.end());
        return out;
      };
      const std::vector<int> ord_interleaved_desc = interleave_by_device(ord_vram_desc);
      const std::vector<int> ord_interleaved_asc = interleave_by_device(ord_vram_asc);
      std::vector<int> ord_interleaved_tail;
      {
        std::vector<int> unshared, shared_all;
        for (int c_idx : ord_vram_desc) {
          const int d = in.cards[static_cast<size_t>(c_idx)].device;
          if (dev_share_cnt[d] <= 1) unshared.push_back(c_idx);
          else shared_all.push_back(c_idx);
        }
        if (!unshared.empty() && !shared_all.empty()) {
          const std::vector<int> shared_interleaved = interleave_by_device(shared_all);
          ord_interleaved_tail.push_back(unshared.front());
          ord_interleaved_tail.insert(ord_interleaved_tail.end(), shared_interleaved.begin(), shared_interleaved.end());
          for (size_t u = 1; u < unshared.size(); ++u) ord_interleaved_tail.push_back(unshared[u]);
        } else {
          ord_interleaved_tail = ord_interleaved_desc;
        }
      }
      auto better_explicit = [&](const PlanOut& cand, const PlanOut& cur) {
        return unified_plan_sort_key(in, cand, &dev_share_cnt) < unified_plan_sort_key(in, cur, &dev_share_cnt);
      };
      p = plan_split(in, chosen_order);
      for (const auto& cand_ord : {ord_vram_asc, ord_vram_desc, ord_pkg_vram_desc, ord_pkg_vram_asc, ord_interleaved_desc, ord_interleaved_asc, ord_interleaved_tail}) {
        if (cand_ord == chosen_order) continue;
        PlanOut pcand = plan_split(in, cand_ord);
        if (better_explicit(pcand, p)) p = std::move(pcand);
      }
    }
    if (!p.fits) fail("--split auto: {}", p.why);
    if (!quiet_preselect) {
      std::printf("s7 planner (split auto): %s\n", p.describe(in).c_str());
    }
    chosen_order.clear();
    for (const auto& st : p.stages) {
      chosen_order.push_back(st.card);
      ranges.emplace_back(st.layer_begin, st.layer_end);
    }
    for (size_t k = 0; k + 1 < chosen_order.size(); ++k) {
      const auto& c_u = in.cards[static_cast<size_t>(chosen_order[k])];
      const auto& c_v = in.cards[static_cast<size_t>(chosen_order[k + 1])];
      const auto* pairs_u = active_topo_pairs(in);
      const double pair_p2p = pairs_u
                                  ? pair_p2p_bi_gbs(pairs_u, c_u.device, c_v.device)
                                  : ((c_u.p2p_bw_gbs > 0.0 && c_v.p2p_bw_gbs > 0.0) ? std::min(c_u.p2p_bw_gbs, c_v.p2p_bw_gbs) : 0.0);
      if (pair_p2p > 0.0 && pair_p2p < 0.85 * std::min(c_u.link_gbs, c_v.link_gbs)) {
        prefer_host_link = true;
      }
    }
    }
  } else if (req_pm == ParallelMode::TpEp) {
    fail("--parallel tp_ep replicates [0, {}) across all ranks and cannot be combined with explicit --split {}",
         mb.hp.n_layer, split);
  } else if (req_pm == ParallelMode::Hybrid) {
    if (n < 3) fail("--parallel hybrid requires at least 3 cards (prefix PP + >=2 terminal TP+EP ranks), got {}", n);
    std::vector<int> bounds{0};
    {
      std::stringstream ss(split);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) bounds.push_back(std::stoi(tok));
      }
    }
    const int n_prefix = static_cast<int>(bounds.size()) - 1;
    if (n_prefix < 1 || n - n_prefix < 2)
      fail("--parallel hybrid --split '{}': need 1..{} prefix boundaries (leaves >=2 terminal TP+EP ranks for {} cards)",
           split, n - 2, n);
    for (int i = 0; i < n_prefix; ++i) {
      if (bounds[static_cast<size_t>(i)] >= bounds[static_cast<size_t>(i + 1)] || bounds[static_cast<size_t>(i + 1)] >= mb.hp.n_layer)
        fail("--parallel hybrid --split '{}': invalid prefix boundary [{}, {}) for {} layers",
             split, bounds[static_cast<size_t>(i)], bounds[static_cast<size_t>(i + 1)], mb.hp.n_layer);
      ranges.emplace_back(bounds[static_cast<size_t>(i)], bounds[static_cast<size_t>(i + 1)]);
    }
    const int tp_lb = bounds.back();
    for (int k = n_prefix; k < n; ++k) ranges.emplace_back(tp_lb, mb.hp.n_layer);
    pc.mode = ParallelMode::Hybrid;
    pc.tp_stage_begin = n_prefix;
  } else {
    ranges = parse_split(split, mb.hp.n_layer, n);
  }
  for (size_t k = 0; k < chosen_order.size(); ++k) {
    const size_t card_idx = static_cast<size_t>(chosen_order[k]);
    StageSpec s;
    s.device = devs[card_idx];
    s.card_vram = card_vram_by_idx[card_idx];
    s.sim_vram_applied = sim_vram_by_idx[card_idx];
    s.layer_begin = ranges[k].first;
    s.layer_end = ranges[k].second;
    if (pc.mode == ParallelMode::TpEp && chosen_order.size() > 1) {
      s.ep_rank = static_cast<int>(k);
      s.ep_world = static_cast<int>(chosen_order.size());
    } else if (pc.mode == ParallelMode::Hybrid && static_cast<int>(k) >= pc.tp_stage_begin) {
      s.ep_rank = static_cast<int>(k) - pc.tp_stage_begin;
      s.ep_world = static_cast<int>(chosen_order.size()) - pc.tp_stage_begin;
    }
    if (card_idx < cpus.size()) s.s3_cpus = cpus[card_idx];
    if (card_idx < lcpus.size()) s.load_cpus = int_list(lcpus[card_idx]);
    if (card_idx < vram.size() && !vram[card_idx].empty()) s.expert_vram_gb = std::stod(vram[card_idx]);
    if (!stage_ram.empty()) s.expert_ram_gb = stage_ram[card_idx];
    pc.stages.push_back(s);
  }
  pc.load_gap_s = std::stod(get("stage-load-gap", "0"));
  pc.stop_gap_s = std::stod(get("stage-stop-gap", "0"));
  pc.link = get("stage-link", prefer_host_link ? "host" : "auto");
  return pc;
}

std::vector<std::pair<int, int>> parse_split(const std::string& s, int n_layer, int n_stages) {
  std::vector<int> b{0};
  if (!s.empty()) {
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) b.push_back(std::stoi(t));
  }
  b.push_back(n_layer);
  if (static_cast<int>(b.size()) != n_stages + 1)
    fail("s7: split '{}' gives {} stages for {} cards", s, b.size() - 1, n_stages);
  std::vector<std::pair<int, int>> r;
  for (size_t i = 0; i + 1 < b.size(); ++i) {
    if (b[i] >= b[i + 1]) fail("s7: split '{}': empty or reversed stage [{}, {})", s, b[i], b[i + 1]);
    r.emplace_back(b[i], b[i + 1]);
  }
  return r;
}

}  // namespace vx::multi

#if defined(VX_HOST_ONLY_STUBS)
namespace vx::probe {
void probe_gpus(Result& r, const Options& o) { probe_gpus_driver_fallback(r, o); }
void measure_device_bandwidth(int, double& h2d_gbs, double& d2h_gbs, double& hbm_gbs) {
  h2d_gbs = d2h_gbs = hbm_gbs = 0.0;
}
MultiGpuProbe probe_multi_topology(const std::vector<int>&, const std::vector<GpuInfo>&,
                                   const std::vector<double>&) {
  return {};
}
}  // namespace vx::probe
namespace vx::spec::internal {
StageLedger measure_stage(const gguf::ModelFiles&, const model::ModelBinding&,
                          const gpu::Config&, const SpecConfig&) {
  return {};
}
}  // namespace vx::spec::internal
#endif
