// vx-prefill: S4 (prefill) tools, kept apart from the main `vx` CLI while S4 lands (engine hook v1: a track does not
// edit S1's vx_main.cpp).
//   vx-prefill prefill <model.gguf> --prompts ... [...]   reference / invariance / mixed-window checks, TTFT bench
//   vx-prefill pf-kcheck <model.gguf> [--rows N] [--timing]  kernel checks of the prefill kernels
//   vx-prefill pf-oomtest <model.gguf> --prompts ... [--hold-free-gb G]  workspace fallback under a VRAM hold
// (options: src/cli/vx_pf_cmd.cpp)
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include "core/error.h"
#include "gpu/engine.h"

namespace vx {
int pf_command(const std::string& cmd, const std::vector<std::string>& pos, const std::map<std::string, std::string>& opt);
}

int main(int argc, char** argv) {
  try {
    const std::string cmd = argc > 1 ? argv[1] : "";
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
    if (const auto it = opt.find("kv"); it != opt.end()) {
      if (!vx::parse_kv_mode(it->second) && it->second != "auto")
        vx::fail("unknown --kv mode '{}': expected f16, k32, f32, or i8", it->second);
    }
    const int r = vx::pf_command(cmd, pos, opt);
    if (r >= 0) return r;
    std::fprintf(stderr, "usage: vx-prefill prefill | pf-kcheck <model.gguf> ...  (see src/cli/vx_pf_cmd.cpp)\n");
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vx-prefill: %s\n", e.what());
    return 1;
  }
}
