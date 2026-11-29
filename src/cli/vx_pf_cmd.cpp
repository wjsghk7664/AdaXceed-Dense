// vx prefill / vx pf-kcheck: GPU prefill CLI commands.
//   vx pf-kcheck <model.gguf> [--rows N] [--timing] [engine options]
//   vx pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail] [--logits-out P] [--bits-ref P]
//   vx prefill <model.gguf> --prompts FILE[,FILE..] [--chunk C] [--sub S] [--bufs B] [--single] [--kl-ref R1[,R2..]]
//          [--auto-size [--workspace-gb G] [--t-row-us T]]
//          [--check-chunks C1:S1,C2:S2..] [--check-together] [--decode-check N] [--bench N] [--timing]
//          [--warm-out FILE] [engine options: --max-context --max-requests --expert-vram-gb --expert-ram-gb --popularity
//          --load-cpus --load-threads --vram-margin-gb --mode --kv --verify]
// Prompt files hold comma/space separated token ids (as vx run). --kl-ref compares every position's logits with a
// reference logits file (vx ref / vx run --logits-out format: positions x vocab f32), reading the whole file as one
// prompt (teacher forcing in one prefill). --check-chunks reruns each prompt with other (chunk:sub) sizes and compares
// the logits bit-for-bit; --check-together reads all prompts in one run (packed into the same passes) against
// each alone; --decode-check N prefills all but the last N tokens and teacher-forces those N through the decode path
// (Engine::step) to check the state hand-off. --bench measures TTFT (tokens in -> first token out) per prompt.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "gpu/engine.h"
#include "kern/registry.h"
#include "model/qwen4exp.h"
#include "platform/platform.h"
#include "prefill/prefill.h"
#include "prefill/host_plan.h"
#include "probe/probe.h"

namespace vx {
namespace {

using Opt = std::map<std::string, std::string>;
std::string get(const Opt& o, const std::string& k, const std::string& d = "") {
  auto it = o.find(k);
  return it == o.end() ? d : it->second;
}
bool has(const Opt& o, const std::string& k) { return o.count(k) > 0; }
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(c, p);
    if (q == std::string::npos) q = s.size();
    if (q > p) out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}
std::vector<int> int_list(const std::string& s) {
  std::vector<int> out;
  for (const auto& part : split(s, ',')) {
    const size_t d = part.find('-');
    if (d == std::string::npos) out.push_back(std::stoi(part));
    else
      for (int i = std::stoi(part.substr(0, d)); i <= std::stoi(part.substr(d + 1)); ++i) out.push_back(i);
  }
  return out;
}
std::vector<int32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail("cannot read {}", path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<int32_t> ids;
  std::string cur;
  for (char ch : s) {
    if ((ch >= '0' && ch <= '9') || ch == '-') cur += ch;
    else if (!cur.empty()) ids.push_back(std::stoi(cur)), cur.clear();
  }
  if (!cur.empty()) ids.push_back(std::stoi(cur));
  return ids;
}
double now() { return static_cast<double>(platform::now_ns()) * 1e-9; }

// KL(ref || this) over the whole vocabulary in double + both argmaxes (the formula of vx run --kl-ref)
struct Kl {
  double kl = 0;
  size_t am = 0, ar = 0;
  double lr = 0, lt = 0;  // log-sum-exp of the reference / tested logits
};
Kl kl_ref(const float* ref, const float* lg, size_t V) {
  auto lse = [&](const float* v, size_t& am) {
    double m = v[0];
    am = 0;
    for (size_t j = 1; j < V; ++j)
      if (v[j] > m) m = v[j], am = j;
    double s = 0;
    for (size_t j = 0; j < V; ++j) s += std::exp(static_cast<double>(v[j]) - m);
    return m + std::log(s);
  };
  Kl k;
  const double lr = lse(ref, k.ar), lt = lse(lg, k.am);
  k.lr = lr, k.lt = lt;
  for (size_t j = 0; j < V; ++j) {
    const double a = static_cast<double>(ref[j]) - lr;
    k.kl += std::exp(a) * (a - (static_cast<double>(lg[j]) - lt));
  }
  return k;
}

bool s3_repro_requested(const gpu::Config& c) {
  if (std::find(c.tracks_off.begin(), c.tracks_off.end(), "s3") != c.tracks_off.end()) return false;
  const auto it = c.track_opts.find("s3");
  const char* env = std::getenv("VX_S3");
  std::string src;
  if (it != c.track_opts.end()) {
    if (!it->second.empty() && it->second[0] == '+')
      src = (env && *env ? std::string(env) + ";" : std::string()) + it->second.substr(1);
    else
      src = it->second;
  } else if (env) {
    src = env;
  }
  if (src.empty()) return false;
  std::string repro_val, off_val;
  size_t p = 0;
  while (p <= src.size()) {
    size_t q = src.find(';', p);
    if (q == std::string::npos) q = src.size();
    const std::string kv = src.substr(p, q - p);
    if (!kv.empty()) {
      const size_t eq = kv.find('=');
      const std::string k = eq == std::string::npos ? kv : kv.substr(0, eq);
      const std::string v = eq == std::string::npos ? "1" : kv.substr(eq + 1);
      if (k == "repro") repro_val = v;
      else if (k == "off") off_val = v;
    }
    p = q + 1;
  }
  return off_val != "1" && repro_val == "1";
}

gpu::Config engine_config(const Opt& o, size_t longest, size_t n_prompts) {
  gpu::Config c;
  c.device = std::stoi(get(o, "device", "0"));
  c.max_requests = std::stoi(get(o, "max-requests", std::to_string(std::max<size_t>(2, n_prompts))));
  c.max_context = std::stoi(get(o, "max-context", std::to_string(longest + 64)));
  c.max_rows = std::stoi(get(o, "max-rows", "8"));
  c.expert_vram_gb = std::stod(get(o, "expert-vram-gb", "-1"));
  c.expert_ram_gb = std::stod(get(o, "expert-ram-gb", "-1"));
  c.vram_margin_gb = std::stod(get(o, "vram-margin-gb", "0.5"));
  c.popularity = get(o, "popularity");
  c.load_threads = std::stoi(get(o, "load-threads", "16"));
  if (has(o, "load-cpus")) c.load_cpus = int_list(get(o, "load-cpus"));
  const std::string m = get(o, "mode", "default");
  if (m == "exact") c.sel.mode = kern::Mode::Exact;
  else if (m == "reproducible") c.sel.mode = kern::Mode::Reproducible;
  else if (m == "default") c.sel.mode = kern::Mode::Default;
  else fail("--mode {}: exact, reproducible or default", m);
  c.sel.verify = has(o, "verify");
  const std::string dis = get(o, "disable", "");
  kern::validate_selection_csv(get(o, "opt-in"), has(o, "opt-in"), dis, has(o, "disable"));
  if (has(o, "disable") && dis != "none") c.sel.disable = kern::split_selection_csv(dis, "--disable");
  if (c.sel.mode != kern::Mode::Default && dis != "none" && !c.sel.has_disable("*/dense2", false)) {
    c.sel.disable.push_back("*/dense2");
  }
  if (has(o, "opt-in")) c.sel.opt_in = kern::split_selection_csv(get(o, "opt-in"), "--opt-in");
  if (has(o, "kv")) {
    const std::string kv = get(o, "kv");
    const auto km = parse_kv_mode(kv);
    if (!km && kv != "auto") fail("unknown --kv mode '{}': expected f16, k32, f32, or i8", kv);
    c.kv_mode = km;
  }
  if (has(o, "single") && !c.sel.has_opt_in("pf_hi")) {
    c.sel.opt_in.push_back("pf_hi");  // hi-only activations: the lossy candidate asked for by name
  }
  c.allow_hdd = has(o, "allow-hdd") && get(o, "allow-hdd", "1") != "0";
  if (has(o, "track-off")) c.tracks_off = split(get(o, "track-off"), ',');  // disable registered engine tracks by name (e.g., s3)
  if (has(o, "track-opt"))  // "s3:off=1;cpus=0-7|..." as vx run
    for (const auto& t : split(get(o, "track-opt"), '|')) {
      const size_t colon = t.find(':');
      if (colon == std::string::npos || colon == 0) fail("--track-opt {}: name:key=value;...", t);
      c.track_opts[t.substr(0, colon)] = t.substr(colon + 1);
    }
  if (s3_repro_requested(c)) c.sel.require_batch_invariance = true;
  kern::validate_selection_options(c.sel);
  kern::validate_lossy_env_gates(c.sel, true);
  probe::Result pr;
  probe::Options po;
  po.measure_memory = false;
  po.measure_links = false;
  probe::probe_gpus(pr, po);
  for (const auto& g : pr.gpus)
    if (g.index == c.device) {
      c.card.name = g.name;
      c.card.vram = g.vram_total;
      c.card.cc_major = g.cc_major;
      c.card.cc_minor = g.cc_minor;
      c.card.set_pcie_link(g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
    }
  const uint64_t sim_v = gpu::sim_vram_bytes_for_device(c.device, c.card.vram);
  if (sim_v > 0 && sim_v != c.card.vram) {
    c.card.vram = sim_v;
    c.sim_vram_applied = true;
  }
  return c;
}

gpu::PfConfig pf_config(const Opt& o, const kern::Selection& sel) {
  gpu::PfConfig p;
  p.chunk = std::stoi(get(o, "chunk", "16384"));
  p.sub = std::stoi(get(o, "sub", "4096"));
  p.bufs = std::stoi(get(o, "bufs", "2"));
  const bool env_pf_hi = (std::getenv("VX_PF_HI") && std::atoi(std::getenv("VX_PF_HI")) != 0);
  const bool opt_pf_hi = (sel.mode == kern::Mode::Default && !sel.require_batch_invariance &&
                          !sel.has_disable("pf_hi") && (sel.has_opt_in("pf_hi") || env_pf_hi));
  p.hilo = !has(o, "single") && !opt_pf_hi;
  p.timing = has(o, "timing");
  p.logit_rows = std::stoi(get(o, "logit-rows", "64"));
  p.sel_rows = std::stoi(get(o, "sel-rows", "256"));
  p.workspace_gb = std::stod(get(o, "workspace-gb", "-1"));
  const std::string idx = get(o, "idx", "tc");
  if (idx != "tc" && idx != "exact") fail("--idx {}: tc or exact", idx);
  p.idx_tc = idx == "tc";
  const std::string at = get(o, "attn", "tc");
  if (at != "tc" && at != "simt") fail("--attn {}: tc or simt", at);
  p.attn_tc = at == "tc";
  return p;
}

using gpu::pf_host::pf_workspace_bytes;

void reserve_prefill(gpu::Config& c, double bytes) {
  if (!std::isfinite(bytes) || bytes < 0 || bytes >= static_cast<double>(std::numeric_limits<int64_t>::max()))
    fail("prefill: invalid workspace reservation");
  c.prefill_workspace_bytes = static_cast<int64_t>(bytes);
}

void print_times(const char* what, size_t n, const gpu::PfTimes& t) {
  std::printf("%s: %zu tokens, TTFT %.3f s = %.1f tok/s | passes %d, host %.3f s, GPU span %.3f s, link %.3f s (%.2f GB, %.2f GB/s), "
              "GPU waited for experts %.3f s\n",
              what, n, t.total_s, t.total_s > 0 ? n / t.total_s : 0.0, t.passes, t.host_s, t.gpu_s, t.link_s, t.link_bytes / 1e9,
              t.link_s > 0 ? t.link_bytes / 1e9 / t.link_s : 0.0, t.wait_s);
  if (t.ph_hc + t.ph_attn + t.ph_experts > 0)
    std::printf("  GPU phases (stamped): PLE %.3f s, HC attn %.3f s, attention %.3f s, HC ffn + router + plan %.3f s, experts %.3f s, "
                "shared + combine %.3f s\n",
                t.ph_ple, t.ph_hc, t.ph_attn, t.ph_route, t.ph_experts, t.ph_shared);
  if (!t.layer_s.empty()) {  // per-layer GPU times (QSA layers 3, 7, ..., 47; remaining layers are GDN)
    double gdn = 0, qsa = 0, mx = 0;
    int ng = 0, nq = 0;
    for (size_t l = 0; l < t.layer_s.size(); ++l) {
      (l % 4 == 3 ? qsa : gdn) += t.layer_s[l];
      (l % 4 == 3 ? nq : ng) += 1;
      mx = std::max(mx, t.layer_s[l]);
    }
    std::printf("  layers (GPU, per pass): GDN mean %.1f ms, QSA mean %.1f ms, max %.1f ms\n", ng ? gdn / ng / t.passes * 1e3 : 0.0,
                nq ? qsa / nq / t.passes * 1e3 : 0.0, mx / t.passes * 1e3);
  }
}

int cmd_pf_kcheck(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty()) fail("usage: vx pf-kcheck <model.gguf> [--rows N] [--timing]");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  gpu::Config c = engine_config(o, 256, 1);
  gpu::PfConfig pc = pf_config(o, c.sel);
  pc.chunk = std::min(pc.chunk, 4096);
  pc.sub = std::min(pc.sub, 512);
  reserve_prefill(c, pf_workspace_bytes(mb, pc, c.max_context, c.max_requests));
  gpu::Engine eng(mf, mb, c);
  gpu::Prefiller pf(eng, pc);
  std::printf("%s\n", pf.report().c_str());
  std::fflush(stdout);
  int f = 0;
  try {
    f = pf.kernel_check(std::stoi(get(o, "rows", "64")), has(o, "timing"));
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "prefill primary error: %s\n", e.what());
    std::fflush(stderr);
    throw;
  }
  std::printf("prefill kernel check: %d failure(s)\n", f);
  std::fflush(stdout);
  return f == 0 ? 0 : 2;
}

int cmd_prefill(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx prefill <model.gguf> --prompts FILE[,FILE..] [options] (see src/cli/vx_pf_cmd.cpp)");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  struct P {
    std::string name;
    std::vector<int32_t> ids;
  };
  std::vector<P> ps;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    P p{f, read_ids(f)};
    if (p.ids.empty()) fail("{}: no token ids", f);
    longest = std::max(longest, p.ids.size());
    ps.push_back(std::move(p));
  }
  gpu::Config c = engine_config(o, longest, ps.size());
  gpu::PfConfig pc = pf_config(o, c.sel);
  if (!has(o, "bufs")) {
    double layer_max = 0.0;
    for (auto b : mb.bytes.routed_expert_per_layer) layer_max = std::max(layer_max, static_cast<double>(b));
    const char* env_bufs = std::getenv("VX_PF_BUFS");
    if (env_bufs && (std::atoi(env_bufs) == 1 || std::atoi(env_bufs) == 2)) {
      pc.bufs = std::atoi(env_bufs);
    } else if (gpu::pf_host::pf_should_auto_1buf(layer_max, c.card.vram)) {
      pc.bufs = 1;
    }
  }
  // --auto-size: the workspace budget is fixed before the load (--workspace-gb, else the bound of --chunk / --sub), so
  // the expert cache and with it the stream per pass are known after it; then (chunk, sub-chunk) inside the budget
  const bool auto_size = has(o, "auto-size");
  const double budget = pc.workspace_gb >= 0 ? pc.workspace_gb * 1e9 : pf_workspace_bytes(mb, pc, c.max_context, c.max_requests);
  const double ws = auto_size ? budget : pf_workspace_bytes(mb, pc, c.max_context, c.max_requests);
  reserve_prefill(c, ws);
  std::printf("prefill workspace bound %.2f GB left free next to the %.2f GB margin\n", ws / 1e9, c.vram_margin_gb);
  const double tl = now();
  gpu::Engine eng(mf, mb, c);
  std::printf("load %.1f s\n%s", now() - tl, eng.load_report().c_str());
  if (auto_size) {
    const gpu::PfStream st = gpu::pf_stream(eng);
    const double t_row = std::stod(get(o, "t-row-us", "1000"));
    // the budget, but never more than the card has free after the load (minus 0.3 GB, the Prefiller's own rule): at
    // 256K the KV and the dense weights leave less than the bound even with no expert cached
    const double room = std::min(budget, st.free_bytes - 0.3e9);
    const gpu::PfSize z = gpu::pick_chunk_sub(room, st.link_s, st.layers, t_row, c.max_context, [&](int ch, int sb) {
      gpu::PfConfig q = pc;
      q.chunk = ch;
      q.sub = sb;
      return pf_workspace_bytes(mb, q, c.max_context, c.max_requests, st.layer_max_bytes);
    });
    std::printf("auto size: budget %.2f GB (free %.2f GB), stream %.2f s/pass over %d layers (max layer %.3f GB), t(4096) %.0f us/row -> chunk %d, "
                "sub-chunk %d, %.0f us/row\n",
                room / 1e9, st.free_bytes / 1e9, st.link_s, st.layers, st.layer_max_bytes / 1e9, t_row, z.chunk, z.sub, z.us_per_row);
    std::printf("  candidates (sub-chunk/chunk:us per row):%s\n", z.note.c_str());
    pc.chunk = z.chunk;
    pc.sub = z.sub;
    pc.workspace_gb = room / 1e9;
  }
  gpu::Prefiller pf(eng, pc);
  std::printf("%s\n", pf.report().c_str());
  std::fflush(stdout);
  int fails = 0;
  try {
  if (has(o, "debug-layers")) {  // first N tokens of the first prompt
    const int nd = std::stoi(get(o, "debug-layers"));
    std::vector<int32_t> t(ps[0].ids.begin(), ps[0].ids.begin() + std::min<size_t>(nd, ps[0].ids.size()));
    pf.debug_layers(t);
    return 0;
  }
  const bool keep = has(o, "kl-ref") || has(o, "check-chunks") || has(o, "check-together") || has(o, "check-mixed") || has(o, "check-window") ||
                    has(o, "logits-out");
  // one prompt alone through the prefill (all logits when kept)
  auto read_one = [&](const P& p, int chunk, int sub, gpu::PfTimes* t) {
    gpu::PfRequest r;
    r.req = eng.open_request();
    if (r.req < 0) fail("prefill: no free request slot");
    r.tokens = p.ids;
    r.all_logits = keep;
    std::vector<gpu::PfRequest> v{std::move(r)};
    const gpu::PfTimes tt = pf.run(v, chunk, sub);
    if (t) *t = tt;
    eng.close_request(v[0].req);
    return std::move(v[0]);
  };
  std::vector<gpu::PfRequest> base(ps.size());
  if (keep)
    for (size_t i = 0; i < ps.size(); ++i) {
      gpu::PfTimes t;
      base[i] = read_one(ps[i], 0, 0, &t);
      print_times(std::format("read {}", ps[i].name).c_str(), ps[i].ids.size(), t);
      std::printf("  next token %d\n", base[i].next);
    }
  if (has(o, "logits-out"))
    for (size_t i = 0; i < ps.size(); ++i) {
      std::ofstream f(std::format("{}.{}.f32", get(o, "logits-out"), i), std::ios::binary);
      for (const auto& r : base[i].logits) f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * 4));
    }
  // 1. reference comparison (TF KL + argmax agreement per position)
  if (has(o, "kl-ref")) {
    const auto refs = split(get(o, "kl-ref"), ',');
    if (refs.size() != ps.size()) fail("--kl-ref needs one file per prompt");
    // --kl-dump F: per-position evaluation format (matching src/cli/vx_gpu_cmd.cpp): positions with a next
    // token, NLL of that token, argmax, KL(ref || prefill), and the reference's argmax and NLL.
    std::ofstream dump;
    if (has(o, "kl-dump")) {
      dump.open(get(o, "kl-dump"));
      if (!dump) fail("cannot write {}", get(o, "kl-dump"));
      dump << "seg\tpos\tnll\targmax\tkl\tref_argmax\tref_nll\n";
    }
    for (size_t i = 0; i < ps.size(); ++i) {
      std::ifstream f(refs[i], std::ios::binary);
      if (!f) fail("cannot read {}", refs[i]);
      const auto& lg = base[i].logits;
      const size_t V = lg.empty() ? 0 : lg[0].size();
      std::vector<float> rb(V);
      double sum = 0, mx = 0;
      size_t n = 0, agree = 0, first_dis = SIZE_MAX;
      std::vector<double> kls;
      for (size_t p = 0; p < lg.size(); ++p) {
        if (!f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * 4))) break;
        const Kl k = kl_ref(rb.data(), lg[p].data(), V);
        if (dump && p + 1 < ps[i].ids.size()) {
          const int32_t nx = ps[i].ids[p + 1];
          dump << std::format("{}\t{}\t{:.7f}\t{}\t{:.9g}\t{}\t{:.7f}\n", i, p, k.lt - lg[p][static_cast<size_t>(nx)], k.am, k.kl, k.ar,
                              k.lr - rb[static_cast<size_t>(nx)]);
        }
        sum += k.kl, mx = std::max(mx, k.kl), ++n;
        kls.push_back(k.kl);
        if (k.am == k.ar) ++agree;
        else if (first_dis == SIZE_MAX) first_dis = p;
      }
      std::string b;
      for (size_t p0 = 0; p0 < kls.size(); p0 += 32) {
        double sb = 0;
        size_t nb = 0;
        for (size_t p = p0; p < std::min(kls.size(), p0 + 32); ++p) sb += kls[p], ++nb;
        b += std::format(" [{}-{}] {:.2e}", p0, p0 + nb - 1, sb / static_cast<double>(nb));
      }
      std::printf("     KL by position:%s\n", b.c_str());
      std::sort(kls.begin(), kls.end());
      const double p99 = kls.empty() ? 0 : kls[std::min(kls.size() - 1, static_cast<size_t>(0.99 * kls.size()))];
      const bool ok = n > 0 && sum / n <= 1e-3;
      fails += !ok;
      std::printf("%s kl-ref %s vs prefill of %s: %zu positions, KL mean %.3g p99 %.3g max %.3g, argmax agree %zu/%zu%s\n",
                  ok ? "ok  " : "FAIL", refs[i].c_str(), ps[i].name.c_str(), n, n ? sum / n : 0.0, p99, mx, agree, n,
                  first_dis == SIZE_MAX ? "" : std::format(" (first disagreement at position {})", first_dis).c_str());
    }
  }
  // 2. chunk-size invariance: other (chunk:sub) sizes give the same bits for every position
  auto same = [&](const gpu::PfRequest& a, const gpu::PfRequest& b, size_t& diff, size_t& first) {
    diff = 0, first = SIZE_MAX;
    const size_t np = std::min(a.logits.size(), b.logits.size());
    for (size_t p = 0; p < np; ++p)
      if (std::memcmp(a.logits[p].data(), b.logits[p].data(), a.logits[p].size() * 4) != 0) {
        ++diff;
        if (first == SIZE_MAX) first = p;
      }
    return diff == 0 && a.logits.size() == b.logits.size() && a.next == b.next;
  };
  if (has(o, "check-chunks")) {
    for (const auto& cs : split(get(o, "check-chunks"), ',')) {
      const auto parts = split(cs, ':');
      const int ch = std::stoi(parts.at(0)), sb = parts.size() > 1 ? std::stoi(parts[1]) : 0;
      for (size_t i = 0; i < ps.size(); ++i) {
        const auto r = read_one(ps[i], ch, sb, nullptr);
        size_t diff, first;
        const bool ok = same(base[i], r, diff, first);
        fails += !ok;
        std::printf("%s chunk invariance %s: chunk %d sub %d vs chunk %d sub %d, %zu positions, %zu with any bit difference%s\n",
                    ok ? "ok  " : "FAIL", ps[i].name.c_str(), ch, sb, pc.chunk, pc.sub, r.logits.size(), diff,
                    first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str());
      }
    }
  }
  // 3. all prompts in one run (the same passes) against each alone
  if (has(o, "check-together") && ps.size() > 1) {
    std::vector<gpu::PfRequest> v(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) {
      v[i].req = eng.open_request();
      if (v[i].req < 0) fail("prefill: no free request slot (--max-requests)");
      v[i].tokens = ps[i].ids;
      v[i].all_logits = true;
    }
    std::vector<gpu::PfRequest> rv(v.rbegin(), v.rend());  // reverse order: other rows, other sub-chunk boundaries
    pf.run(rv);
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto& r = rv[ps.size() - 1 - i];
      size_t diff, first;
      const bool ok = same(base[i], r, diff, first);
      fails += !ok;
      std::printf("%s together invariance %s: alone vs %zu prompts in one run (reverse order), %zu positions, %zu with any bit difference%s\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), ps.size(), r.logits.size(), diff,
                  first == SIZE_MAX ? "" : std::format(" (first {})", first).c_str());
      eng.close_request(r.req);
    }
  }
  // 3b. mixed window: prompt 0 read by the prefill while prompt 1's last token rides on the same pass as a decode row;
  // the decode row must give Engine::step's bits, the prefill rows those of prompt 0 alone
  if (has(o, "check-mixed") && ps.size() > 1 && keep) {
    const auto& B = ps[1].ids;
    std::vector<int32_t> head_b(B.begin(), B.end() - 1);
    auto prefill_b = [&]() {
      gpu::PfRequest r;
      r.req = eng.open_request();
      r.tokens = head_b;
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      return v[0].req;
    };
    const int rb = prefill_b();
    std::vector<int32_t> next;
    std::vector<std::vector<float>> lref;
    eng.step({{rb, B.back(), true}}, next, &lref);
    const int32_t next_ref = next[0];
    eng.close_request(rb);
    const int rb2 = prefill_b();
    std::vector<gpu::PfRequest> va(1);
    va[0].req = eng.open_request();
    va[0].tokens = ps[0].ids;
    va[0].all_logits = true;
    std::vector<gpu::PfDecodeRow> dr(1);
    dr[0].req = rb2, dr[0].token = B.back(), dr[0].want_logits = true;
    const gpu::PfTimes tm = pf.run_mixed(va, dr);
    const bool dec_same = dr[0].logits.size() == lref[0].size() &&
                          std::memcmp(dr[0].logits.data(), lref[0].data(), lref[0].size() * 4) == 0 && dr[0].next == next_ref;
    size_t diff, first;
    const bool pf_same = same(base[0], va[0], diff, first);
    fails += !dec_same + !pf_same;
    std::printf("%s mixed window: decode row of %s riding on the prefill of %s vs Engine::step alone: %s (next %d vs %d)\n",
                dec_same ? "ok  " : "FAIL", ps[1].name.c_str(), ps[0].name.c_str(), dec_same ? "same bits" : "DIFFERENT", dr[0].next, next_ref);
    std::printf("%s mixed window: prefill rows of %s with a decode row on the pass vs alone: %zu positions, %zu with any bit difference\n",
                pf_same ? "ok  " : "FAIL", ps[0].name.c_str(), va[0].logits.size(), diff);
    print_times("mixed pass", ps[0].ids.size(), tm);
    eng.close_request(rb2);
    eng.close_request(va[0].req);
  }
  // 3c. window execution check: each prompt as one Prefill window through Engine::run_window against the direct
  // API, bit-for-bit; then a Mixed window (the first prompt's rows + one decode row of the second's request) against the
  // direct API and Engine::step
  if (has(o, "check-window") && keep) {
    auto window_rows = [&](gpu::WindowIn& w, int rq, const std::vector<int32_t>& ids) {
      for (size_t p = 0; p < ids.size(); ++p)
        w.rows.push_back({rq, static_cast<int32_t>(p), 0, p ? static_cast<int32_t>(w.rows.size()) - 1 : -1, ids[p],
                          exec::kRowCommit | exec::kRowLogits});
    };
    auto bits = [&](const std::vector<float>& a, const std::vector<float>& b) {
      return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    };
    for (size_t i = 0; i < ps.size(); ++i) {
      const int rq = eng.open_request();
      gpu::WindowIn w;
      w.kind = gpu::WindowKind::Prefill;
      window_rows(w, rq, ps[i].ids);
      gpu::StepOut out;
      eng.run_window(w, out);
      eng.close_request(rq);
      size_t diff = 0;
      for (size_t p = 0; p < ps[i].ids.size(); ++p) diff += !bits(out.logits[p], base[i].logits[p]);
      const bool ok = diff == 0 && out.next.back() == base[i].next;
      fails += !ok;
      std::printf("%s prefill window %s: Engine::run_window (S4 track) vs the direct API: %zu positions, %zu with any bit difference, next %d vs %d\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), ps[i].ids.size(), diff, out.next.back(), base[i].next);
    }
    if (ps.size() > 1) {
      const auto& B = ps[1].ids;
      std::vector<int32_t> head_b(B.begin(), B.end() - 1);
      auto open_b = [&]() {
        gpu::PfRequest r;
        r.req = eng.open_request();
        r.tokens = head_b;
        std::vector<gpu::PfRequest> v{r};
        pf.run(v);
        return v[0].req;
      };
      const int rb = open_b();
      std::vector<int32_t> next;
      std::vector<std::vector<float>> lref;
      eng.step({{rb, B.back(), true}}, next, &lref);
      eng.close_request(rb);
      const int rb2 = open_b();
      const int ra = eng.open_request();
      gpu::WindowIn w;
      w.kind = gpu::WindowKind::Mixed;
      window_rows(w, ra, ps[0].ids);
      w.groups.push_back({0, static_cast<int32_t>(ps[0].ids.size()), ra, exec::GroupKind::Prefill});
      w.rows.push_back({rb2, static_cast<int32_t>(head_b.size()), 0, -1, B.back(), exec::kRowCommit | exec::kRowLogits});
      w.groups.push_back({static_cast<int32_t>(ps[0].ids.size()), 1, rb2, exec::GroupKind::Decode});
      gpu::StepOut out;
      eng.run_window(w, out);
      size_t diff = 0;
      for (size_t p = 0; p < ps[0].ids.size(); ++p) diff += !bits(out.logits[p], base[0].logits[p]);
      const bool dec_same = bits(out.logits.back(), lref[0]) && out.next.back() == next[0];
      fails += (diff != 0) + !dec_same;
      std::printf("%s mixed window (S4 track): prefill rows of %s vs the direct API: %zu with any bit difference\n", diff ? "FAIL" : "ok  ",
                  ps[0].name.c_str(), diff);
      std::printf("%s mixed window (S4 track): decode row of %s vs Engine::step: %s (next %d vs %d)\n", dec_same ? "ok  " : "FAIL",
                  ps[1].name.c_str(), dec_same ? "same bits" : "DIFFERENT", out.next.back(), next[0]);
      eng.close_request(rb2);
      eng.close_request(ra);
    }
  }
  // 4. hand-off to the decode path: prefill all but the last N tokens, teacher-force those N with Engine::step
  if (has(o, "decode-check")) {
    const int nd = std::stoi(get(o, "decode-check"));
    const auto refs = has(o, "kl-ref") ? split(get(o, "kl-ref"), ',') : std::vector<std::string>{};
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto& ids = ps[i].ids;
      if (static_cast<int>(ids.size()) <= nd) continue;
      gpu::PfRequest r;
      r.req = eng.open_request();
      r.tokens.assign(ids.begin(), ids.end() - nd);
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      std::vector<std::vector<float>> lg;
      for (int k = 0; k < nd; ++k) {
        std::vector<int32_t> next;
        std::vector<std::vector<float>> l1;
        eng.step({{v[0].req, ids[ids.size() - nd + k], true}}, next, &l1);
        lg.push_back(std::move(l1[0]));
      }
      eng.close_request(v[0].req);
      if (refs.empty()) continue;
      std::ifstream f(refs[i], std::ios::binary);
      const size_t V = lg[0].size();
      f.seekg(static_cast<std::streamoff>((ids.size() - nd) * V * 4));
      std::vector<float> rb(V);
      double sum = 0, mx = 0;
      size_t agree = 0;
      for (int k = 0; k < nd; ++k) {
        if (!f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(V * 4))) fail("{}: short", refs[i]);
        const Kl kk = kl_ref(rb.data(), lg[k].data(), V);
        sum += kk.kl, mx = std::max(mx, kk.kl), agree += kk.am == kk.ar;
      }
      const bool ok = sum / nd <= 1e-3;
      fails += !ok;
      std::printf("%s decode hand-off %s: prefill %zu tokens, then %d decode steps: KL mean %.3g max %.3g, argmax agree %zu/%d\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), ids.size() - nd, nd, sum / nd, mx, agree, nd);
    }
  }
  // 4b. the decode path as the oracle at long context (where no CPU reference exists): every token teacher-forced
  // through Engine::step (the S1 path, which matches src/ref to fp32 rounding) against the prefill's logits of the last K
  // positions; with fp16 KV both paths round the same KV, so the difference is the prefill's own arithmetic
  if (has(o, "oracle-decode")) {
    const int K = std::stoi(get(o, "oracle-decode"));
    for (size_t i = 0; i < ps.size(); ++i) {
      const auto& ids = ps[i].ids;
      const size_t n = ids.size(), k0 = n > static_cast<size_t>(K) ? n - K : 0;
      gpu::PfRequest r;
      r.req = eng.open_request();
      r.tokens = ids;
      r.all_logits = true;
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      eng.close_request(v[0].req);
      const int rd = eng.open_request();
      const double t0 = now();
      double sum = 0, mx = 0;
      size_t agree = 0, cnt = 0;
      for (size_t p = 0; p < n; ++p) {
        std::vector<int32_t> next;
        std::vector<std::vector<float>> l1;
        const bool want = p >= k0;
        eng.step({{rd, ids[p], want}}, next, want ? &l1 : nullptr);
        if (!want) continue;
        const Kl kk = kl_ref(l1[0].data(), v[0].logits[p].data(), l1[0].size());
        sum += kk.kl, mx = std::max(mx, kk.kl), agree += kk.am == kk.ar, ++cnt;
      }
      eng.close_request(rd);
      const bool ok = cnt && sum / cnt <= 1e-3;
      fails += !ok;
      std::printf("%s oracle-decode %s: positions %zu..%zu of %zu, KL(decode || prefill) mean %.3g max %.3g, argmax agree %zu/%zu (decode TF %.0f s)\n",
                  ok ? "ok  " : "FAIL", ps[i].name.c_str(), k0, n - 1, n, cnt ? sum / cnt : 0.0, mx, agree, cnt, now() - t0);
    }
  }
  // 5. TTFT benchmark: tokens in -> first token out, last row only
  if (has(o, "bench")) {
    const int rep = std::max(1, std::stoi(get(o, "bench", "2")));  // --bench N: N runs per prompt
    for (size_t i = 0; i < ps.size(); ++i)
      for (int k = 0; k < rep; ++k) {
        gpu::PfRequest r;
        r.req = eng.open_request();
        r.tokens = ps[i].ids;
        std::vector<gpu::PfRequest> v{r};
        const gpu::PfTimes t = pf.run(v);
        eng.close_request(v[0].req);
        print_times(std::format("bench {} #{}", ps[i].name, k).c_str(), ps[i].ids.size(), t);
        std::printf("  next token %d, flags %u\n", v[0].next, pf.flags());
      }
  }
  // 6. interleaved decode requests alongside a long prefill. --mix D:MODES, MODES from sep (decode alone, then the prefill
  // alone), ride (decode rows on the pass: one token per pass), kN (the prefill yields every N layers to a decode window),
  // bUS (k from a gap budget of US microseconds and the measured layer / decode window times), fPHI (k so that decode
  // windows take the share PHI of the GPU time: k = t_dec (1 - PHI) / (PHI t_layer)). The first prompt is the
  // prefill; the decode requests start from the first 64 tokens of the second prompt (or the first). Per mode: TTFT,
  // the decode token gaps while the prefill runs (p50 / p95 / p99 / max), decode tokens, total tok/s.
  if (has(o, "mix")) {
    const auto spec = split(get(o, "mix"), ':');
    const int nd = std::max(1, std::stoi(spec[0]));
    const auto modes = split(spec.size() > 1 ? spec[1] : std::string("sep,k1"), ',');
    const auto& longp = ps[0].ids;
    const auto& shp = ps.size() > 1 ? ps[1].ids : ps[0].ids;
    const size_t sh = std::min<size_t>(64, shp.size());
    std::vector<int> dreq(nd);
    std::vector<int32_t> dtok(nd);
    for (int i = 0; i < nd; ++i) {  // the decode requests: a short prefill each
      gpu::PfRequest r;
      r.req = eng.open_request();
      r.tokens.assign(shp.begin(), shp.begin() + static_cast<std::ptrdiff_t>(sh));
      std::vector<gpu::PfRequest> v{r};
      pf.run(v);
      dreq[i] = v[0].req, dtok[i] = v[0].next;
    }
    auto decode_step = [&]() {
      std::vector<gpu::StepRow> rows;
      for (int i = 0; i < nd; ++i) rows.push_back({dreq[i], dtok[i], false});
      std::vector<int32_t> next;
      eng.step(rows, next, nullptr);
      for (int i = 0; i < nd; ++i) dtok[i] = next[i];
    };
    auto pct = [](std::vector<double> v, double q) {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5))];
    };
    auto gaps_line = [&](const std::vector<double>& g) {
      return std::format("gaps p50 {:.1f} p95 {:.1f} p99 {:.1f} max {:.1f} ms ({} tokens per request)", pct(g, 0.5) * 1e3, pct(g, 0.95) * 1e3,
                         pct(g, 0.99) * 1e3, g.empty() ? 0.0 : *std::max_element(g.begin(), g.end()) * 1e3, g.size());
    };
    // decode alone (also the decode window time for the budget mode)
    double dec_us = 0;
    {
      std::vector<double> g;
      double t = now();
      for (int s = 0; s < 16; ++s) {
        decode_step();
        const double t1 = now();
        g.push_back(t1 - t), t = t1;
      }
      dec_us = pct(g, 0.5) * 1e6;
      std::printf("mix decode alone: %d request(s), %s, %.1f tok/s per request\n", nd, gaps_line(g).c_str(), 1.0 / pct(g, 0.5));
    }
    for (const auto& m : modes) {
      gpu::PfRequest r;
      r.req = eng.open_request();
      r.tokens = longp;
      std::vector<gpu::PfRequest> v{r};
      std::vector<double> g;
      int dsteps = 0;
      const double t0 = now();
      gpu::PfTimes tt;
      std::string what = m;
      if (m == "sep") {
        tt = pf.run(v);
      } else if (m == "ride") {
        std::vector<gpu::PfDecodeRow> dr(nd);
        for (int i = 0; i < nd; ++i) dr[i].req = dreq[i], dr[i].token = dtok[i];
        tt = pf.run_mixed(v, dr);
        for (int i = 0; i < nd; ++i) dtok[i] = dr[i].next;
        g.push_back(now() - t0), ++dsteps;
      } else if (m[0] == 'k' || m[0] == 'b' || m[0] == 'f') {
        pf.begin(v);
        int k = 0;
        double layer_started = now();
        bool more = true;
        if (m[0] == 'k') {
          k = std::max(1, std::stoi(m.substr(1)));
        } else {  // the second layer alone gives the layer time of this chunk (the first one also prepares the pass)
          more = pf.advance(1, true);
          layer_started = now();
          if (more) more = pf.advance(1, true);
          const double layer_us = (now() - layer_started) * 1e6;
          if (m[0] == 'b') {
            gpu::MixPolicy mp;
            mp.decode_gap_budget_us = std::stod(m.substr(1));
            k = gpu::pick_layers_per_yield(mp, layer_us, dec_us);
          } else {
            const double phi = std::stod(m.substr(1));
            k = std::max(1, static_cast<int>(std::lround(dec_us * (1 - phi) / (phi * layer_us))));
          }
          what = std::format("{} (layer {:.0f} us, decode window {:.0f} us -> k {})", m, layer_us, dec_us, k);
        }
        double t = t0;
        while (more) {
          more = pf.advance(k, true);
          decode_step();
          const double t1 = now();
          g.push_back(t1 - t), t = t1, ++dsteps;
        }
        tt = pf.finish();
      } else {
        fail("--mix: mode {}", m);
      }
      const double wall = now() - t0;
      eng.close_request(v[0].req);
      std::printf("mix %s: prefill %zu tokens TTFT %.3f s = %.1f tok/s | decode %d x %d tokens, %s | total %.1f tok/s\n", what.c_str(),
                  longp.size(), tt.total_s, static_cast<double>(longp.size()) / tt.total_s, nd, dsteps, gaps_line(g).c_str(),
                  static_cast<double>(longp.size() + static_cast<size_t>(nd) * dsteps) / wall);
    }
    for (int i = 0; i < nd; ++i) eng.close_request(dreq[i]);
  }
  if (has(o, "warm-out")) {
    std::ofstream f(get(o, "warm-out"));
    f << "# layer expert rows value_us (prefill routing since load, by value)\n";
    for (const auto& h : pf.warm_hints()) f << h.layer << " " << h.expert << " " << h.rows << " " << h.value_us << "\n";
  }
  if (pf.flags()) std::printf("WARN prefill flags %u (bit 0: fixed-point headroom, bit 1: expert without weights)\n", pf.flags());
  std::printf("prefill: %d failure(s)\n", fails);
  std::fflush(stdout);
  return fails == 0 ? 0 : 2;
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "prefill primary error: %s\n", e.what());
    std::fflush(stderr);
    throw;
  }
}

}  // namespace

// vx pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail] [--logits-out P] [--bits-ref P]
// The engine's own prefill executor (no tool Prefiller: the first Prefill window makes it from PfConfig{}, as for S2 /
// S6 callers) under a VRAM hold that leaves G GB free: the workspace fallback (prefill.h PfWorkspaceOom) and the
// request-level failure. Each prompt is one Prefill window through Engine::run_window keeping every row's logits. A
// failed request is reported and the run goes on (--release-after-fail: drop the hold and send the same request again).
// --bits-ref compares each prompt's logits byte for byte with an earlier run's --logits-out, and gives the KL if they
// differ. Exit 0 when every request ran and matched.
int cmd_pf_oomtest(const std::vector<std::string>& pos, const Opt& o) {
  if (pos.empty() || !has(o, "prompts")) fail("usage: vx pf-oomtest <model.gguf> --prompts FILE[,FILE..] [--hold-free-gb G] [--release-after-fail] ...");
  const auto mf = gguf::ModelFiles::open(pos[0]);
  const auto mb = model::bind_qwen4exp(mf);
  std::vector<std::string> names;
  std::vector<std::vector<int32_t>> ids;
  size_t longest = 0;
  for (const auto& f : split(get(o, "prompts"), ',')) {
    names.push_back(f);
    ids.push_back(read_ids(f));
    if (ids.back().empty()) fail("{}: no token ids", f);
    longest = std::max(longest, ids.back().size());
  }
  gpu::Config c = engine_config(o, longest, ids.size());
  reserve_prefill(c, pf_workspace_bytes(mb, gpu::PfConfig{}, c.max_context, c.max_requests));  // the engine's default reservation
  gpu::Engine eng(mf, mb, c);
  std::printf("load done\n%s", eng.load_report().c_str());
  gpu::PfVramHold hold;
  if (has(o, "hold-free-gb")) {
    hold = gpu::pf_test_hold_vram(eng, std::stod(get(o, "hold-free-gb")));
    std::printf("vram hold %.3f GB, leaving %s GB free\n", hold.bytes / 1e9, get(o, "hold-free-gb").c_str());
  }
  int failed = 0, mismatched = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    for (int attempt = 0;; ++attempt) {
      const int rq = eng.open_request();
      if (rq < 0) fail("pf-oomtest: no free request slot");
      gpu::WindowIn w;
      w.kind = gpu::WindowKind::Prefill;
      const size_t tail = has(o, "logit-tail") ? std::stoul(get(o, "logit-tail")) : ids[i].size();  // rows that keep logits
      for (size_t p = 0; p < ids[i].size(); ++p)
        w.rows.push_back({rq, static_cast<int32_t>(p), 0, p ? static_cast<int32_t>(w.rows.size()) - 1 : -1, ids[i][p],
                          exec::kRowCommit | (p + tail >= ids[i].size() ? exec::kRowLogits : 0u)});
      gpu::StepOut out;
      const double t0 = now();
      try {
        eng.run_window(w, out);
      } catch (const gpu::PfWorkspaceOom& e) {
        eng.close_request(rq);
        std::printf("request %s failed (prefill workspace), engine up: %s\n", names[i].c_str(), e.what());
        if (attempt == 0 && hold.ptr && has(o, "release-after-fail")) {
          gpu::pf_test_release_vram(hold);
          std::printf("vram hold released; the same request again\n");
          continue;
        }
        ++failed;
        break;
      }
      const double dt = now() - t0;
      eng.close_request(rq);
      std::printf("request %s: %zu tokens in %.3f s, next %d\n", names[i].c_str(), ids[i].size(), dt, out.next.back());
      if (has(o, "logits-out")) {
        std::ofstream f(std::format("{}.{}.f32", get(o, "logits-out"), i), std::ios::binary);
        for (const auto& r : out.logits) f.write(reinterpret_cast<const char*>(r.data()), static_cast<std::streamsize>(r.size() * 4));
      }
      if (has(o, "bits-ref")) {
        std::ifstream f(std::format("{}.{}.f32", get(o, "bits-ref"), i), std::ios::binary);
        if (!f) fail("cannot read {}.{}.f32", get(o, "bits-ref"), i);
        size_t diff = 0, n = 0;
        double kl_sum = 0, kl_max = 0;
        for (const auto& r : out.logits) {
          if (r.empty()) continue;  // a row outside --logit-tail
          std::vector<float> rb(r.size());
          if (!f.read(reinterpret_cast<char*>(rb.data()), static_cast<std::streamsize>(rb.size() * 4))) break;
          ++n;
          if (std::memcmp(rb.data(), r.data(), r.size() * 4) == 0) continue;
          ++diff;
          const Kl k = kl_ref(rb.data(), r.data(), r.size());
          kl_sum += k.kl, kl_max = std::max(kl_max, k.kl);
        }
        size_t kept = 0;
        for (const auto& r : out.logits) kept += !r.empty();
        const bool ok = diff == 0 && n == kept && kept > 0;
        mismatched += !ok;
        std::printf("%s bits %s vs %s: %zu positions, %zu with any bit difference (KL mean %.3g max %.3g over them)\n", ok ? "ok  " : "FAIL",
                    names[i].c_str(), get(o, "bits-ref").c_str(), n, diff, diff ? kl_sum / diff : 0.0, kl_max);
      }
      break;
    }
  }
  std::printf("executor: %s\n", gpu::pf_executor_report(eng).c_str());
  gpu::pf_test_release_vram(hold);
  std::printf("pf-oomtest: %d request(s) failed, %d mismatched\n", failed, mismatched);
  return failed || mismatched ? 2 : 0;
}

// -1 = not a prefill command
int pf_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& opt) {
  if (cmd == "prefill") return cmd_prefill(pos, opt);
  if (cmd == "pf-kcheck") return cmd_pf_kcheck(pos, opt);
  if (cmd == "pf-oomtest") return cmd_pf_oomtest(pos, opt);
  return -1;
}

}  // namespace vx
