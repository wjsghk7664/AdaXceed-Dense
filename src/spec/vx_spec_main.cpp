// vx-spec: S2 (speculation) tools and tests, kept apart from the main `vx` CLI while S2 lands.
//   vx-spec selftest            exact-enumeration distribution tests of the sampler / tree verification (no GPU)
//   vx-spec convert|check|bench|stat|diag|dsampler|dchi|tfkl ...   GPU commands (src/spec/vx_spec_gpu.cpp; CUDA builds)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "kern/registry.h"
#include "platform/platform.h"
#include "spec/drafter_file.h"
#include "spec/selftest.h"

namespace {
int run_host_convert(const std::map<std::string, std::string>& o) {
  auto has_opt = [&](const char* k) { return o.find(k) != o.end(); };
  auto get_opt = [&](const char* k, const char* def = "") -> std::string {
    const auto it = o.find(k);
    return it == o.end() ? std::string(def) : it->second;
  };
  auto u8p = [](const std::string& s) {
    return std::filesystem::path(reinterpret_cast<const char8_t*>(s.data()),
                                 reinterpret_cast<const char8_t*>(s.data() + s.size()));
  };
  if (!has_opt("mtp") || !has_opt("model") || !has_opt("out"))
    vx::fail("usage: vx-spec convert --mtp DIR --model M.gguf --out F.vxd [options]");
  const auto mf = vx::gguf::ModelFiles::open(u8p(get_opt("model")));
  vx::spec::DrafterRecipe r;
  const std::string ex = get_opt("experts", "iq4_nl");
  const std::string de = get_opt("dense", "q8_0");
  const std::string hd = get_opt("head", "q4_k");
  r.experts = ex == "q8_0" ? 8 : 20;
  r.dense = de == "bf16" ? 30 : 8;
  r.head = (hd == "none" || (has_opt("no-head") && get_opt("no-head") != "0")) ? 0 : 12;
  const int th = std::stoi(get_opt("threads", "8"));
  std::printf("convert %s (+ head of %s) -> %s, recipe %s, %d threads\n",
              get_opt("mtp").c_str(), get_opt("model").c_str(), get_opt("out").c_str(),
              r.describe().c_str(), th);
  const auto mtp_p = u8p(get_opt("mtp"));
  const auto out_p = u8p(get_opt("out"));
  const auto rep = vx::spec::convert_drafter(mtp_p, mf, r, out_p, th);
  std::printf("done: %.3f GB in %.1f s, fingerprint %s; round-trip rel. error (max over sampled rows): experts %.4f dense %.4f head %.4f\n",
              rep.bytes / 1e9, rep.seconds, rep.fingerprint.c_str(),
              rep.max_rel_err_experts, rep.max_rel_err_dense, rep.max_rel_err_head);
  const auto chk = vx::spec::open_drafter(out_p, rep.fingerprint);
  std::printf("reopened: %zu tensors, fingerprint matches\n", chk.tensors().size());
  return 0;
}
}  // namespace

#if defined(VX_HAVE_CUDA)
namespace vx::spec {
int run_gpu_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& o);
}
#endif

int main(int argc, char** argv) {
  vx::platform::ensure_cuda_runtime_env();
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::set_terminate([] {
    if (auto ep = std::current_exception()) {
      try {
        std::rethrow_exception(ep);
      } catch (const std::exception& e) {
        std::printf("vx-spec terminate: %s\n", e.what());
        std::fflush(stdout);
      } catch (...) {
        std::printf("vx-spec terminate: unknown exception\n");
        std::fflush(stdout);
      }
    } else {
      std::printf("vx-spec terminate: no active exception\n");
      std::fflush(stdout);
    }
    std::abort();
  });
  try {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "selftest") return vx::spec::run_selftest(argc > 2 && std::strcmp(argv[2], "-v") == 0) ? 1 : 0;
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a.rfind("--", 0) == 0) {
        const std::string k = a.substr(2);
        if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) opt[k] = argv[++i];
        else opt[k] = "1";
      } else {
        pos.push_back(a);
      }
    }
    // --env K=V[,K=V..]: process-wide lever switches - the env the kernels read once into statics -
    // set before any engine exists, so a launcher gives them per arm like any option (bench --arms refuses them per arm)
    if (const auto it = opt.find("env"); it != opt.end()) {
      std::string s = it->second;
      for (size_t a = 0; a <= s.size();) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        const std::string kv = s.substr(a, b - a);
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) {
          std::fprintf(stderr, "vx-spec: --env wants K=V[,K=V..], got '%s'\n", kv.c_str());
          return 2;
        }
#if defined(_WIN32)
        _putenv_s(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str());
#else
        setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
#endif
        std::fprintf(stderr, "vx-spec: env %s\n", kv.c_str());
        a = b + 1;
      }
    }
    if (!cmd.empty()) {
      const auto it_oi = opt.find("opt-in");
      const auto it_dis = opt.find("disable");
      vx::kern::validate_selection_csv(it_oi != opt.end() ? it_oi->second : "", it_oi != opt.end(),
                                       it_dis != opt.end() ? it_dis->second : "", it_dis != opt.end());
      vx::kern::Selection sel;
      const auto it_m = opt.find("mode");
      const std::string m = it_m != opt.end() ? it_m->second : "default";
      if (m == "exact") sel.mode = vx::kern::Mode::Exact;
      else if (m == "reproducible") sel.mode = vx::kern::Mode::Reproducible;
      else if (m == "default") sel.mode = vx::kern::Mode::Default;
      else vx::fail("--mode {}: expected default, exact, or reproducible", m);
      if (it_oi != opt.end()) sel.opt_in = vx::kern::split_selection_csv(it_oi->second, "--opt-in");
      if (it_dis != opt.end()) sel.disable = vx::kern::split_selection_csv(it_dis->second, "--disable");
      if (const auto it_to = opt.find("track-opt");
          it_to != opt.end() && it_to->second.rfind("s3:", 0) == 0 && it_to->second.find("repro=1") != std::string::npos) {
        sel.require_batch_invariance = true;
      }
      vx::kern::validate_selection_options(sel);
    }
    if (cmd == "convert" || cmd == "convert-mtp") return run_host_convert(opt);
#if defined(VX_HAVE_CUDA)
    const int r = vx::spec::run_gpu_command(cmd, pos, opt);
    if (r >= 0) return r;
#endif
    std::fprintf(stderr, "usage: vx-spec selftest | convert | check | bench | stat | diag | dsampler | dchi | tfkl  (see src/spec/vx_spec_gpu.cpp)\n");
    return 2;
  } catch (const std::exception& e) {
    std::printf("vx-spec: %s\n", e.what());
    std::fflush(stdout);
    std::fprintf(stderr, "vx-spec: %s\n", e.what());
    return 1;
  } catch (...) {
    std::printf("vx-spec: unknown exception\n");
    std::fflush(stdout);
    return 1;
  }
}
