#pragma once
// Serving CLI subcommands: vx serve (daemon), vx chat (interactive daemon client), vx plan (startup hardware/plan report
// without serving), vx probe [--remeasure] (fingerprint-cached hardware probe), vx bench (in-process scheduler benchmark
// and batch-invariance check), vx fetch-mtp (download MTP drafter weights after explicit user confirmation), vx ctl
// (status / sleep / wake / cancel daemon control), and vx export-tokenizer. CUDA builds pass a GPU backend factory;
// host-only builds use the mock backend.
#include <map>
#include <memory>
#include <string>

#include "serve/backend.h"

namespace vx::gguf {
class ModelFiles;
}
namespace vx::model {
struct ModelBinding;
}
namespace vx::probe {
struct Result;
struct Options;
}

namespace vx::serve {

struct GpuHooks {
  // engine backend on the model (options: the command line's --key value pairs); notes: lines for the start-up notice
  std::unique_ptr<Backend> (*make_backend)(const gguf::ModelFiles& mf, const model::ModelBinding& mb, const std::map<std::string, std::string>& opt,
                                           std::string& notes) = nullptr;
  // GPU part of the probe (inventory, links)
  void (*probe_gpus)(probe::Result& r, const probe::Options& o) = nullptr;
};

void usage();
// -1 = not an S6 command
int command(const std::string& cmd, int argc, char** argv, const GpuHooks* gpu);

}  // namespace vx::serve
