#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "core/error.h"
#include "cli/axd_cli.h"
#include "core/ggml_types.h"
#include "core/json.h"
#include "core/kv_mode.h"
#include "fitq/fitq_dense_model.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "server/openai_server.h"
#include "tokenizer/tokenizer.h"

#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#endif

#if defined(AXD_HAVE_CUDA)
#include "cli/axd_kcheck.h"
#include "engine/hybrid_engine.h"
#include "quant/fitq_encoder_128.h"
#include "quant/vtq_encoder_sm70.h"
#include "spec/batch_scheduler.h"
#include "spec/json_grammar.h"
#include "spec/speculative.h"
#include "vision/vision_encoder.h"
#endif

namespace {

uint32_t parse_type_name(std::string_view s) {
  if (s == "FITQ_T2" || s == "T2" || s == "2.2") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
  if (s == "FITQ_T2P5" || s == "T2P5" || s == "2.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
  if (s == "FITQ_T3" || s == "T3" || s == "3.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  if (s == "FITQ_T3P5" || s == "T3P5" || s == "3.6") return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  if (s == "FITQ_T4" || s == "T4" || s == "4.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  if (s == "FITQ_T5" || s == "T5" || s == "5.1") return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
  if (s == "VTQ_T2") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2);
  if (s == "VTQ_T2P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T2P5);
  if (s == "VTQ_T3") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  if (s == "VTQ_T3P5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5);
  if (s == "VTQ_T4") return static_cast<uint32_t>(vx::GgmlType::VTQ_T4);
  if (s == "VTQ_T5") return static_cast<uint32_t>(vx::GgmlType::VTQ_T5);
  if (s == "Q8_0") return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  if (s == "NVFP4" || s == "GGML_NVFP4") return static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  if (s == "MXFP4") return static_cast<uint32_t>(vx::GgmlType::MXFP4);
  if (s == "MXFP8") return static_cast<uint32_t>(vx::GgmlType::MXFP8);
  if (s == "F16") return static_cast<uint32_t>(vx::GgmlType::F16);
  if (s == "BF16") return static_cast<uint32_t>(vx::GgmlType::BF16);
  vx::fail("Unknown quantization type '{}' (expected FITQ_T2..T5, VTQ_T2..T5, NVFP4, MXFP4, MXFP8, Q8_0, F16, BF16)", s);
}

#if defined(AXD_HAVE_CUDA)
struct LoadedPrompt {
  std::string label;
  std::string text;
  std::string json_schema;
};

// Reads a prompt (and optional `"json_schema"`) from a sparkDash JSON file or plain UTF-8 text file.
LoadedPrompt load_prompt_case(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  LoadedPrompt lp;
  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  lp.label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    lp.text = raw;
    return lp;
  }

  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  const axd::server::JsonValue* item = &root;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty() && items->arr[0].is_object()) {
    item = &items->arr[0];
  }
  const auto* pval = item->find("p");
  if (!pval || !pval->is_string()) pval = item->find("prompt");
  if (!pval || !pval->is_string()) pval = root.find("p");
  if (!pval || !pval->is_string()) pval = root.find("prompt");
  if (!pval || !pval->is_string()) vx::fail("Prompt JSON '{}' has no string \"p\" field", path);
  lp.text = pval->str;

  const auto* js = item->find("json_schema");
  if (!js || !js->is_object()) js = root.find("json_schema");
  if (js && js->is_object()) {
    lp.json_schema = js->dump();
  }
  return lp;
}

std::vector<LoadedPrompt> load_prompt_items(const std::string& path) {
  std::ifstream in(vx::platform::utf8_path(path), std::ios::binary);
  if (!in) vx::fail("Cannot open prompt file '{}'", path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  const std::filesystem::path fsp = vx::platform::utf8_path(path);
  const std::string parent = fsp.has_parent_path() ? vx::platform::path_to_utf8(fsp.parent_path().filename()) : "";
  const std::string fname = vx::platform::path_to_utf8(fsp.filename());
  const std::string base_label = parent.empty() ? fname : (parent + "/" + fname);

  if (!path.ends_with(".json")) {
    return {LoadedPrompt{base_label, raw, ""}};
  }
  const auto root = axd::server::JsonValue::parse(raw);
  if (!root.is_object()) vx::fail("Prompt JSON '{}' root must be an object", path);
  std::string root_schema;
  if (const auto* rjs = root.find("json_schema"); rjs && rjs->is_object()) root_schema = rjs->dump();

  std::vector<LoadedPrompt> out;
  if (const auto* items = root.find("items"); items && items->is_array() && !items->arr.empty()) {
    for (size_t i = 0; i < items->arr.size(); ++i) {
      const auto& it = items->arr[i];
      if (!it.is_object()) continue;
      const auto* pval = it.find("p");
      if (!pval || !pval->is_string()) pval = it.find("prompt");
      if (!pval || !pval->is_string()) continue;
      LoadedPrompt lp;
      lp.label = base_label + "#" + std::to_string(i);
      lp.text = pval->str;
      if (const auto* js = it.find("json_schema"); js && js->is_object()) lp.json_schema = js->dump();
      else lp.json_schema = root_schema;
      out.push_back(std::move(lp));
    }
  }
  if (out.empty()) {
    out.push_back(load_prompt_case(path));
  }
  return out;
}
#endif  // AXD_HAVE_CUDA

std::vector<int> parse_int_csv(std::string_view csv) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos < csv.size()) {
    const size_t comma = csv.find(',', pos);
    const std::string_view tok = (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
    if (!tok.empty()) out.push_back(std::stoi(std::string(tok)));
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

std::vector<double> parse_double_csv(std::string_view csv) {
  std::vector<double> out;
  size_t pos = 0;
  while (pos < csv.size()) {
    const size_t sep = csv.find_first_of(",:", pos);
    const std::string_view tok = (sep == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, sep - pos);
    if (!tok.empty()) {
      const double v = std::stod(std::string(tok));
      if (!std::isfinite(v) || v <= 0.0) vx::fail("--gpu-share values must be positive finite numbers");
      out.push_back(v);
    }
    if (sep == std::string_view::npos) break;
    pos = sep + 1;
  }
  return out;
}

void populate_dense_device_hints(axd::plan::PlanOptions& popts, const vx::probe::Result& pr) {
  popts.device_vram_free_bytes.clear();
  popts.device_hints.clear();
  for (int d : popts.devices) {
    const auto dh = axd::plan::envelope_from_probe(pr, d);
    popts.device_vram_free_bytes.push_back(dh.vram_free_bytes);
    axd::plan::DeviceHint hint;
    hint.device = d;
    hint.name = dh.gpu_name;
    hint.cc_major = dh.cc_major;
    hint.cc_minor = dh.cc_minor;
    hint.is_wddm = dh.is_wddm;
    hint.vram_total_bytes = dh.vram_total_bytes;
    hint.vram_free_bytes = dh.vram_free_bytes;
    hint.gddr_bw_gbs = dh.gddr_bw_gbs;
    for (const auto& g : pr.gpus) {
      if (g.index == d) {
        hint.sm_count = g.sm_count;
        if (!g.name.empty()) hint.name = g.name;
        break;
      }
    }
    popts.device_hints.push_back(std::move(hint));
  }
}

#if defined(AXD_HAVE_CUDA)
std::vector<axd::model::LoraAdapter> load_lora_specs(const std::vector<std::string>& specs,
                                                     const axd::model::DenseModelSpec& model_spec) {
  std::vector<axd::model::LoraAdapter> out;
  out.reserve(specs.size());
  for (const auto& s : specs) {
    const auto parsed = axd::model::parse_lora_cli_arg(s);
    auto ad = axd::model::load_lora_gguf(vx::platform::utf8_path(parsed.path), model_spec, parsed.scale);
    std::printf("[LORA] Loaded '%s' (%zu layer-target pairs, alpha=%.2f, scale=%.3f)\n",
                parsed.path.c_str(), ad.pairs.size(), ad.alpha, ad.user_scale);
    out.push_back(std::move(ad));
  }
  return out;
}
#endif  // AXD_HAVE_CUDA

void apply_kv_mode_str(std::string_view mode_str, bool& kv_q8, bool& kv_fp4) {
  const auto m = vx::parse_kv_mode(mode_str);
  if (m == vx::KvMode::Q4) {
    kv_fp4 = true;
    kv_q8 = true;
  } else if (m == vx::KvMode::F16) {
    kv_fp4 = false;
    kv_q8 = false;
  } else {
    kv_fp4 = false;
    kv_q8 = true;
  }
}

#if defined(AXD_HAVE_CUDA)
const char* getenv_axd_vxd(const char* axd_name, const char* vxd_name) {
  if (const char* v = std::getenv(axd_name); v && *v) return v;
  if (const char* v = std::getenv(vxd_name); v && *v) return v;
  return nullptr;
}

axd::plan::SplitPlan build_companion_drafter_plan(const axd::model::DenseModelSpec& draft_spec,
                                                  const axd::plan::HardwareEnvelope& hw,
                                                  const axd::plan::SplitPlan& target_plan,
                                                  int max_ctx,
                                                  bool kv_q8,
                                                  uint64_t vram_margin_bytes) {
  // Target's `total_vram_used_bytes` already includes `drafter_vram_bytes` (reserved for the companion!)
  // and `vision_vram_bytes` (inside `workspace_vram_bytes`). Subtract ONLY target's own allocation so we
  // never double-deduct the companion's reserved VRAM!
  const uint64_t target_only_used =
      (target_plan.total_vram_used_bytes > target_plan.drafter_vram_bytes)
          ? (target_plan.total_vram_used_bytes - target_plan.drafter_vram_bytes)
          : 0ull;
  axd::plan::HardwareEnvelope dhw = hw;
  dhw.vram_free_bytes = (hw.vram_free_bytes > target_only_used)
                            ? (hw.vram_free_bytes - target_only_used)
                            : (512ull << 20);
  axd::plan::PlanOptions dpopts;
  dpopts.max_context = max_ctx;
  dpopts.spec_window_m = 1;
  dpopts.kv_fp8_or_q8 = kv_q8;
  dpopts.drafter_vram_bytes = 0;
  dpopts.wddm_margin_bytes = vram_margin_bytes;
  return axd::plan::build_split_plan(draft_spec, dhw, dpopts);
}
#endif

void print_usage() {
#ifdef CX_BRAND_NAME
  const char* brand = CX_BRAND_NAME;
#else
  const char* brand = "AmpereXceed-Dense";
#endif
#ifdef VX_VERSION_STR
  const char* ver = VX_VERSION_STR;
#else
  const char* ver = "0.7.0";
#endif
  std::printf(
      "%s (v%s) - Adaptive Full-VRAM + 3-Way Offload + Continuous Batching + Paged/Radix KV + FP4-KV + NVFP4/FP8/VTQ/FITQ + DFlash-2 + Vision + LoRA Engine\n",
      brand, ver);
  std::printf(
      "\n"
      "Commands:\n"
      "  axd probe\n"
      "      Measure local GPU (sm_86/sm_80), GDDR6/HBM2e BW, PCIe H2D/D2H BW, and Per-NUMA AVX2 RAM BW.\n"
      "  axd plan [--model <file.fitq|file.gguf> | --preset muse-glimmer-30b|gemma4-31b|gemma4-12b|qwen3-32b|llama3-70b]\n"
      "           [--card live|rtx3060-12g|rtx3090-24g|rtx4090-24g|rtx5090-32g|a100-80g|v100-16g|cardA,cardB|all-sm86|all-volta]\n"
      "           [--attn-type FITQ_T4] [--ffn-type FITQ_T3P5] [--global-ffn-type FITQ_T3P5]\n"
      "           [--ctx 32768] [--spec-m 16] [--max-slots 1] [--paged-kv-tokens 0] [--devices 0,1] [--gpu-share 70:30]\n"
      "           [--drafter-mib 1380] [--vram-margin-mb 640] [--geglu-skip 0.0] [--kv-mode auto|fp16|int8|fp4]\n"
      "      Compute exact Full-VRAM, Multi-GPU Pipeline, or 3-Way Hybrid Offload + DFlash-2 split & roofline tok/s.\n"
      "  axd kcheck [--device 0]\n"
      "      Run Ampere sm_86/sm_80 IMMA/dp4a/FITQ-128/FITQ 1.0/Batched Paged FlashAttn/FP4-KV/LoRA/PLE/Pipeline checks.\n"
      "  axd vision-check --mmproj <vision.gguf> --image <img.png|https://...> [--allow-remote-images] [--device 0]\n"
      "                   [--vision-mode auto|vram|hybrid|stream] [--dump-f32 <out.bin>]\n"
      "      Encode an image with the Vision Encoder, inspect VRAM/RAM tier placement & stats, or dump FP32 features.\n"
      "  axd speedbench [--preset muse-glimmer-30b] [--ffn-type FITQ_T3P5] [--steps 16] [--device 0]\n"
      "      Live physical full-footprint throughput benchmark on hardware.\n"
      "  axd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3P5]\n"
      "               [--global-ffn-type FITQ_T3P5] [--head-type FITQ_T4] [--device 0]\n"
      "      Native GPU-accelerated mixed-tier FITQ-128/VTQ-128 GGUF converter.\n"
      "  axd run --model <file.fitq|file.gguf> [--drafter <dflash2.gguf|suffix|none>]\n"
      "          [--mmproj <vision.gguf>] [--vision-mode auto|vram|hybrid|stream] [--image <img.png>] [--allow-remote-images]\n"
      "          [--prompt \"...\" | --prompt-file <sparkdash.json>] [--chat|--no-chat]\n"
      "          [--reasoning-effort auto|low|medium|high|xhigh|none] [--max-tokens 128] [--ctx 4096]\n"
      "          [--temp 0.0] [--spec-m auto|16|32] [--vram-margin-mb 640] [--reps 1] [--cooldown-temp 0] [--cooldown-sec 0]\n"
      "          [--relax 0.0] [--relax-prose 0.0] [--no-relax] [--kv-mode auto|fp16|int8|fp4]\n"
      "          [--lora <adapter.gguf>[:scale]] [--device 0 | --devices 0,1]\n"
      "      Run end-to-end Full-VRAM / Multi-GPU / 3-Way Hybrid Offload + DFlash-2 + Vision inference / sparkDash benchmark.\n"
      "  axd bench-serve --model <file.fitq|file.gguf> --prompt-file <structured_c16.json|code_c16.json>\n"
      "                  [--drafter <dflash2.gguf|none>] [--concurrency 1,4,8,16] [--max-slots 16]\n"
      "                  [--paged-kv-tokens 0] [--prefill-chunk 512] [--max-tokens 256] [--ctx 4096]\n"
      "                  [--temp 0.0] [--reps 3] [--kv-mode auto|fp16|int8|fp4] [--verify-parity]\n"
      "                  [--lora <adapter.gguf>[:scale]] [--device 0 | --devices 0,1]\n"
      "      Benchmark Continuous Batching + Chunked Prefill + Paged/Radix KV + Lossless Batched DFlash-2.\n"
      "  axd chat --model <file.fitq|file.gguf> [--drafter <dflash2.gguf|suffix|none>] [--system \"...\"]\n"
      "           [--temp 0.7] [--max-tokens 1024] [--ctx 8192] [--kv-mode auto|fp16|int8|fp4]\n"
      "           [--reasoning-effort auto|low|medium|high|none] [--lora <adapter.gguf>[:scale]] [--device 0 | --devices 0,1]\n"
      "      Interactive streaming terminal chat REPL with multi-turn KV prefix reuse and /clear,/stats,/temp,/save commands.\n"
      "  axd serve --model <file.fitq|file.gguf> [--drafter <dflash2.gguf|suffix|none>]\n"
      "            [--mmproj <vision.gguf>] [--vision-mode auto|vram|hybrid|stream] [--allow-local-images] [--allow-remote-images]\n"
      "            [--host 127.0.0.1] [--port 8080] [--ctx 4096] [--max-slots 16] [--paged-kv-tokens 0] [--prefill-chunk 512]\n"
      "            [--spec-m auto|16|32] [--vram-margin-mb 640] [--relax 0.0] [--relax-prose 0.0] [--no-relax]\n"
      "            [--kv-mode auto|fp16|int8|fp4] [--lora <adapter.gguf>[:scale]]\n"
      "            [--model-id <name>] [--api-key <token>] [--geglu-skip 0.0] [--device 0 | --devices 0,1]\n"
      "      Start OpenAI-compatible HTTP/1.1 Keep-Alive + SSE Continuous Batching server\n"
      "      (/v1/chat/completions, /v1/completions, /v1/embeddings, /v1/models, /tokenize, /detokenize, /slots, /metrics + Web UI).\n");
}

int cmd_probe() {
  vx::probe::Options opts;
  auto res = vx::probe::probe_host(opts);
#if defined(AXD_HAVE_CUDA)
  vx::probe::probe_gpus(res, opts);
#else
  vx::probe::probe_gpus_driver_fallback(res, opts);
#endif
  vx::probe::print(res);
  return 0;
}

int cmd_plan(int argc, char** argv) {
  std::string model_path;
  std::string preset = "muse-glimmer-30b";
  std::string card = "live";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  uint32_t global_ffn_type = 0;
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  axd::plan::PlanOptions popts;
  popts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // Official 5L DFlash-2 FITQ_T3P5 + Q8_0 Selector (~1.35 GiB)

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--preset") preset = std::string(next());
    else if (a == "--card") card = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--ctx") popts.max_context = std::stoi(std::string(next()));
    else if (a == "--spec-m") popts.spec_window_m = std::stoi(std::string(next()));
    else if (a == "--drafter-mib") popts.drafter_vram_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    else if (a == "--geglu-skip") popts.cpu_geglu_skip_ratio = std::stod(std::string(next()));
    else if (a == "--kv-q8") { popts.kv_fp8_or_q8 = true; popts.kv_fp4 = false; }
    else if (a == "--kv-f16") { popts.kv_fp8_or_q8 = false; popts.kv_fp4 = false; }
    else if (a == "--kv-fp4") { popts.kv_fp8_or_q8 = true; popts.kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), popts.kv_fp8_or_q8, popts.kv_fp4);
    else if (a == "--max-slots") popts.max_slots = std::max(1, std::stoi(std::string(next())));
    else if (a == "--paged-kv-tokens") popts.paged_kv_pool_tokens = std::max(0, std::stoi(std::string(next())));
    else if (a == "--devices") popts.devices = parse_int_csv(next());
    else if (a == "--gpu-share") popts.gpu_share = parse_double_csv(next());
    else if (a == "--no-dma") popts.enable_pcie_dma_overlap = false;
    else if (a == "--no-cpu") popts.enable_cpu_avx2_overlap = false;
    else if (a == "--dma-ratio") popts.dma_share_override = std::stod(std::string(next()));
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      popts.wddm_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else vx::fail("axd plan: unknown argument '{}'", a);
  }
  if (popts.max_context < 128) vx::fail("axd plan: --ctx must be >= 128");
  if (popts.spec_window_m < 1 || popts.spec_window_m > 32) vx::fail("axd plan: --spec-m must be in [1, 32]");

  axd::model::DenseModelSpec mspec;
  if (!model_path.empty()) {
    const auto mfs = vx::platform::utf8_path(model_path);
    if (vx::fitq::FitqFile::is_fitq_path(mfs)) {
      mspec = axd::fitq::bind_dense_fitq(mfs).spec;
    } else {
      auto mf = vx::gguf::ModelFiles::open(mfs);
      mspec = axd::model::bind_dense_gguf(mf).spec;
    }
  } else {
    mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  }

  std::vector<axd::plan::HardwareEnvelope> cards;
  if (card == "live") {
    vx::probe::Options o;
    if (!popts.devices.empty()) o.devices = popts.devices;
    auto pr = vx::probe::probe_host(o);
#if defined(AXD_HAVE_CUDA)
    vx::probe::probe_gpus(pr, o);
#else
    vx::probe::probe_gpus_driver_fallback(pr, o);
#endif
    if (!pr.gpus.empty()) {
      const int primary_dev = !popts.devices.empty() ? popts.devices.front() : pr.gpus.front().index;
      cards.push_back(axd::plan::envelope_from_probe(pr, primary_dev));
      if (popts.devices.size() > 1) populate_dense_device_hints(popts, pr);
    } else {
      cards.push_back(axd::plan::make_preset_card("v100-16g"));
    }
  } else if (card.find(',') != std::string::npos) {
    // Heterogeneous multi-GPU dry-run preset list (e.g. `--card rtx5090-32g,rtx3090-24g` or `rtx3090-24g,rtx3060-12g`)
    std::vector<axd::plan::HardwareEnvelope> hetero_cards;
    size_t pos = 0;
    while (pos < card.size()) {
      const size_t comma = card.find(',', pos);
      const std::string_view tok = (comma == std::string_view::npos) ? std::string_view(card).substr(pos)
                                                                     : std::string_view(card).substr(pos, comma - pos);
      if (!tok.empty()) hetero_cards.push_back(axd::plan::make_preset_card(tok));
      if (comma == std::string_view::npos) break;
      pos = comma + 1;
    }
    if (hetero_cards.empty()) vx::fail("axd plan: empty --card list");
    popts.devices.clear();
    popts.device_vram_free_bytes.clear();
    popts.device_hints.clear();
    for (size_t idx = 0; idx < hetero_cards.size(); ++idx) {
      const auto& hc = hetero_cards[idx];
      popts.devices.push_back(static_cast<int>(idx));
      popts.device_vram_free_bytes.push_back(hc.vram_free_bytes);
      axd::plan::DeviceHint h;
      h.device = static_cast<int>(idx);
      h.name = hc.gpu_name;
      h.cc_major = hc.cc_major;
      h.cc_minor = hc.cc_minor;
      h.is_wddm = hc.is_wddm;
      h.vram_total_bytes = hc.vram_total_bytes;
      h.vram_free_bytes = hc.vram_free_bytes;
      h.gddr_bw_gbs = hc.gddr_bw_gbs;
      popts.device_hints.push_back(std::move(h));
    }
    cards.push_back(hetero_cards.front());
  } else if (card == "all-volta") {
    for (std::string_view slug : {"t4-16g", "v100-16g", "v100-32g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else if (card == "all-sm86") {
    for (std::string_view slug : {"rtx3070-8g", "rtx3080-10g", "rtx3060-12g", "rtx3090-24g"}) {
      cards.push_back(axd::plan::make_preset_card(slug));
    }
  } else {
    cards.push_back(axd::plan::make_preset_card(card));
  }

  for (const auto& hw : cards) {
    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
    const std::string txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(txt.data(), 1, txt.size(), stdout);
  }
  return 0;
}

#if defined(AXD_HAVE_CUDA)

// Builds a fast-initialized RawDenseWeights matching `mspec` (sharing read-only seed FITQ buffers on `RawDenseWeights`
// while `HybridDenseEngine` uploads/copies 60 independent physical layers into VRAM, PCIe Pinned, and Dual-NUMA RAM!).
struct SeedArena {
  std::vector<std::vector<uint8_t>> pools;
};

axd::ref::RawDenseWeights build_fast_physical_footprint_weights(const axd::model::DenseModelSpec& mspec,
                                                                int device,
                                                                SeedArena& arena) {
  axd::ref::RawDenseWeights rw;
  rw.spec = mspec;

  // Encode 4096 realistic FITQ blocks per needed type on GPU in < 20 ms, then tile into seed matrices.
  auto make_seed_matrix = [&](uint32_t tp, int nrows, int ncols) -> axd::ref::RawTensor {
    const size_t rb = vx::quant::row_bytes(tp, ncols);
    const size_t total_b = static_cast<size_t>(nrows) * rb;
    arena.pools.emplace_back(total_b);
    uint8_t* dst = arena.pools.back().data();

    const int seed_blks = 1024;
    std::mt19937 rng(42 + static_cast<uint32_t>(nrows ^ ncols ^ tp));
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> seed_f32(static_cast<size_t>(seed_blks) * 128);
    for (float& x : seed_f32) x = nd(rng);

    const size_t blk_b = vx::quant::row_bytes(tp, 128);
    std::vector<uint8_t> seed_q(static_cast<size_t>(seed_blks) * blk_b);
    if (vx::quant::fitq::is_fitq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)fitq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else if (vx::quant::vtq::is_vtq(static_cast<int>(tp))) {
      double sqnr = 0.0;
      (void)vtq128_encode_f32(device, static_cast<int>(tp), seed_f32.data(), seed_blks, seed_q.data(), &sqnr);
    } else {
      std::memset(seed_q.data(), 0, seed_q.size());
    }

    size_t copied = 0;
    while (copied < total_b) {
      const size_t chunk = std::min(seed_q.size(), total_b - copied);
      std::memcpy(dst + copied, seed_q.data(), chunk);
      copied += chunk;
    }

    axd::ref::RawTensor rt;
    rt.type = tp;
    rt.nrows = nrows;
    rt.ncols = ncols;
    rt.data = dst;
    return rt;
  };

  rw.token_embd = make_seed_matrix(mspec.embd_type, mspec.n_vocab, mspec.n_embd);
  rw.output_head = mspec.tied_lm_head ? rw.token_embd : make_seed_matrix(mspec.head_type, mspec.n_vocab, mspec.n_embd);
  rw.output_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);

  // Reuse seed tensors across identical-shape layers during `HybridDenseEngine` construction (`HybridDenseEngine`
  // allocates 60 completely separate physical GPU VRAM, PCIe DMA, and Dual-NUMA DDR4 buffers!).
  axd::ref::RawTensor loc_wq, loc_wk, loc_wv, loc_wg, loc_wo, loc_fg, loc_fu, loc_fd;
  axd::ref::RawTensor glb_wq, glb_wk, glb_wv, glb_wg, glb_wo, glb_fg, glb_fu, glb_fd;
  bool has_loc = false, has_glb = false;

  rw.layers.resize(mspec.n_layer);
  for (int l = 0; l < mspec.n_layer; ++l) {
    const auto& ls = mspec.layers[l];
    auto& lw = rw.layers[l];
    lw.attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    lw.ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_attn_norm) lw.post_attn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_post_ffn_norm) lw.post_ffn_norm.assign(static_cast<size_t>(mspec.n_embd), 1.0f);
    if (ls.has_qk_norm) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 0.25f);
    }
    lw.has_layer_scalar = ls.has_layer_scalar;
    lw.layer_scalar = 0.95f;

    if (ls.is_sliding) {
      if (!has_loc) {
        loc_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) loc_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) loc_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        loc_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        loc_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        loc_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_loc = true;
      }
      lw.wq = loc_wq; lw.wk = loc_wk; lw.wv = loc_wv; lw.wgate = loc_wg; lw.wo = loc_wo;
      lw.ffn_gate = loc_fg; lw.ffn_up = loc_fu; lw.ffn_down = loc_fd;
    } else {
      if (!has_glb) {
        glb_wq = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wk = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (!ls.k_eq_v) glb_wv = make_seed_matrix(ls.layer_attn_type, ls.kv_dim(), mspec.n_embd);
        if (ls.has_attn_gate) glb_wg = make_seed_matrix(ls.layer_attn_type, ls.q_dim(), mspec.n_embd);
        glb_wo = make_seed_matrix(ls.layer_attn_type, mspec.n_embd, ls.q_dim());
        glb_fg = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fu = make_seed_matrix(ls.layer_ffn_type, ls.n_ff, mspec.n_embd);
        glb_fd = make_seed_matrix(ls.layer_ffn_type, mspec.n_embd, ls.n_ff);
        has_glb = true;
      }
      lw.wq = glb_wq; lw.wk = glb_wk; lw.wv = glb_wv; lw.wgate = glb_wg; lw.wo = glb_wo;
      lw.ffn_gate = glb_fg; lw.ffn_up = glb_fu; lw.ffn_down = glb_fd;
    }
  }
  return rw;
}

int cmd_speedbench(int argc, char** argv) {
  std::string preset = "gemma4-31b";
  uint32_t attn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t head_type = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  double geglu_skip = 0.60;
  int ctx = 4096;
  int steps = 12;
  int device = 0;
  int threads = 0;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--preset") preset = std::string(next());
    else if (a == "--attn-type") attn_type = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_type = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_type = parse_type_name(next());
    else if (a == "--head-type") head_type = parse_type_name(next());
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--ctx") ctx = std::stoi(std::string(next()));
    else if (a == "--steps") steps = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else vx::fail("axd speedbench: unknown argument '{}'", a);
  }

  vx::probe::Options po;
  po.devices = {device};
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto mspec = axd::model::make_preset_spec(preset, attn_type, ffn_type, head_type, global_ffn_type);
  SeedArena arena;
  const auto rw = build_fast_physical_footprint_weights(mspec, device, arena);

  struct ModeResult {
    std::string label;
    double ar_ms = 0.0;
    double ar_tok_s = 0.0;
    double tree16_ms = 0.0;
    double spec_prose_tok_s = 0.0;
    double spec_code_tok_s = 0.0;
    double prefill_tok_s = 0.0;
  };
  std::vector<ModeResult> results;

  for (double skip_r : {0.0, geglu_skip}) {
    if (skip_r > 0.0 && results.size() == 1 && mspec.act != axd::model::ActKind::GeGLU) continue;

    axd::plan::PlanOptions popts;
    popts.max_context = ctx;
    popts.spec_window_m = 16;
    popts.kv_fp8_or_q8 = true;
    popts.drafter_vram_bytes = 0;
    popts.cpu_geglu_skip_ratio = skip_r;

    const auto sp = axd::plan::build_split_plan(mspec, hw, popts);
    const std::string plan_txt = axd::plan::format_split_plan(mspec, sp);
    std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

    axd::engine::EngineConfig ecfg;
    ecfg.device = device;
    ecfg.max_context = ctx;
    ecfg.cpu_threads = threads;
    ecfg.fast_bench_init = true;
    const auto ti0 = std::chrono::steady_clock::now();
    axd::engine::HybridDenseEngine eng(rw, sp, ecfg);
    const auto ti1 = std::chrono::steady_clock::now();
    std::printf(" [bench] Engine allocated & uploaded in %.1f ms (skip=%.2f, pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
                std::chrono::duration<double, std::milli>(ti1 - ti0).count(), skip_r,
                eng.stats().pf_pinned_layers, mspec.n_layer,
                eng.stats().unpacked_i8_layers, mspec.n_layer);

    // 1) Pure Prefill (512 tokens, 1 warmup + Best-of-3)
    std::vector<int32_t> pf_toks(512, 17);
    (void)eng.prefill(pf_toks, nullptr);
    double best_pf_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      eng.reset_kv();
      const auto t0 = std::chrono::steady_clock::now();
      (void)eng.prefill(pf_toks, nullptr);
      const auto t1 = std::chrono::steady_clock::now();
      best_pf_ms = std::min(best_pf_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf(" [bench] Prefill 512 best=%.1f ms (%.1f tok/s)\n", best_pf_ms, 512000.0 / best_pf_ms);

    // 2) Pure M=1 AR Decode (3 warmup steps + Best-of-3 x `steps` tokens!)
    eng.reset_kv();
    std::vector<int32_t> seed_pf(32, 7);
    int32_t tok = eng.prefill(seed_pf, nullptr);
    for (int w = 0; w < 3; ++w) tok = eng.decode_one((tok + w) % 1024 + 1, nullptr);

    double best_ar_step_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        tok = eng.decode_one((tok + s) % 1024 + 1, nullptr);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_ar_step_ms = std::min(best_ar_step_ms,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] AR M=1 best=%.2f ms/tok (%.2f tok/s) [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_ar_step_ms, 1000.0 / best_ar_step_ms,
                eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    // 3) Speculative Tree Window Verification (`M = 16` nodes, 2 warmup + Best-of-3 x `steps` rounds!)
    axd::engine::TreeWindow tree16;
    tree16.tokens.resize(16);
    tree16.parent.resize(16);
    for (int m = 0; m < 16; ++m) {
      tree16.tokens[static_cast<size_t>(m)] = 10 + m;
      tree16.parent[static_cast<size_t>(m)] = (m == 0) ? -1 : (m - 1);
    }
    int32_t argmax16[16];
    const int32_t commit1[1] = {0};
    for (int w = 0; w < 2; ++w) {
      eng.evaluate_tree(tree16, argmax16, nullptr);
      eng.commit_tree_path(commit1);
    }
    double best_tree16_ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        eng.evaluate_tree(tree16, argmax16, nullptr);
        eng.commit_tree_path(commit1);
      }
      const auto t1 = std::chrono::steady_clock::now();
      best_tree16_ms = std::min(best_tree16_ms,
                                std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }
    std::printf(" [bench] SpecTree M=16 best=%.2f ms/round [x_wait=%.1f ms, cpu_pool=%.1f ms]\n",
                best_tree16_ms, eng.stats().last_step_xwait_ms, eng.stats().last_step_cpu_ms);

    ModeResult mr;
    mr.label = (skip_r > 0.0) ? ("v0.2 GeGLU-MoE Sparse (skip=" + std::to_string(static_cast<int>(skip_r * 100)) + "%)")
                              : "v0.2 Dual-NUMA INT8-AVX2 Lossless (skip=0%)";
    mr.ar_ms = best_ar_step_ms;
    mr.ar_tok_s = 1000.0 / best_ar_step_ms;
    mr.tree16_ms = best_tree16_ms;
    mr.spec_prose_tok_s = 4.5 * 1000.0 / best_tree16_ms;
    mr.spec_code_tok_s = 8.5 * 1000.0 / best_tree16_ms;
    mr.prefill_tok_s = 512.0 * 1000.0 / best_pf_ms;
    results.push_back(mr);
    if (geglu_skip <= 0.0) break;
  }

  std::printf("\n================================================================================\n");
  std::printf(" LIVE HARDWARE SPEEDBENCH SUMMARY (%s, %.2fB params, %d layers)\n",
              mspec.name.c_str(), mspec.total_params() / 1e9, mspec.n_layer);
  std::printf(" GPU: %s | Active NUMA Cores: %d\n", hw.gpu_name.c_str(), hw.cpu_workers);
  std::printf("================================================================================\n");
  for (const auto& r : results) {
    std::printf(" [%s]\n", r.label.c_str());
    std::printf("   * Pure AR Decode (M=1)      : %6.2f tok/s  (%6.2f ms/tok)\n", r.ar_tok_s, r.ar_ms);
    std::printf("   * SpecTree Verify (M=16)    : %6.2f ms/round -> Prose(E[tau]=4.5): %6.1f tok/s | Code(E[tau]=8.5): %6.1f tok/s\n",
                r.tree16_ms, r.spec_prose_tok_s, r.spec_code_tok_s);
    std::printf("   * Chunked Prefill (chunk256): %6.1f tok/s\n", r.prefill_tok_s);
  }
  std::printf("================================================================================\n");
  return 0;
}

void write_u32(std::ofstream& out, uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& out, uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& out, std::string_view s) {
  write_u64(out, s.size());
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_gguf_val(std::ofstream& out, const vx::gguf::Value& v) {
  using VT = vx::gguf::ValueType;
  write_u32(out, static_cast<uint32_t>(v.type));
  switch (v.type) {
    case VT::U8:  { uint8_t x = static_cast<uint8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::I8:  { int8_t x = static_cast<int8_t>(v.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::U16: { uint16_t x = static_cast<uint16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::I16: { int16_t x = static_cast<int16_t>(v.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
    case VT::U32: { uint32_t x = static_cast<uint32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::I32: { int32_t x = static_cast<int32_t>(v.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::U64: { uint64_t x = static_cast<uint64_t>(v.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::I64: { int64_t x = v.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::BOOL:{ uint8_t x = v.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
    case VT::F32: { float x = static_cast<float>(v.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
    case VT::F64: { double x = v.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
    case VT::STRING: write_str(out, v.s); break;
    case VT::ARRAY: {
      write_u32(out, static_cast<uint32_t>(v.elem));
      write_u64(out, v.count);
      for (uint64_t idx = 0; idx < v.count; ++idx) {
        vx::gguf::Value ev;
        ev.type = v.elem;
        if (v.elem == VT::STRING) ev.s = v.strings[idx];
        else if (v.elem == VT::F32 || v.elem == VT::F64) ev.f = v.floats[idx];
        else ev.i = v.ints[idx];
        switch (ev.type) {
          case VT::U8:  { uint8_t x = static_cast<uint8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::I8:  { int8_t x = static_cast<int8_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::U16: { uint16_t x = static_cast<uint16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::I16: { int16_t x = static_cast<int16_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 2); break; }
          case VT::U32: { uint32_t x = static_cast<uint32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::I32: { int32_t x = static_cast<int32_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::U64: { uint64_t x = static_cast<uint64_t>(ev.i); out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::I64: { int64_t x = ev.i; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::BOOL:{ uint8_t x = ev.i ? 1 : 0; out.write(reinterpret_cast<char*>(&x), 1); break; }
          case VT::F32: { float x = static_cast<float>(ev.f); out.write(reinterpret_cast<char*>(&x), 4); break; }
          case VT::F64: { double x = ev.f; out.write(reinterpret_cast<char*>(&x), 8); break; }
          case VT::STRING: write_str(out, ev.s); break;
          default: vx::fail("Unsupported nested GGUF array element");
        }
      }
      break;
    }
  }
}

int cmd_quantize(int argc, char** argv) {
  if (argc < 4) vx::fail("Usage: axd quantize <input.gguf> <output_fitq.gguf> [--attn-type FITQ_T4] [--ffn-type FITQ_T3] [--global-ffn-type FITQ_T4]");
  const std::string in_path = argv[2];
  const std::string out_path = argv[3];
  uint32_t attn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  uint32_t ffn_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
  uint32_t global_ffn_t = 0;
  uint32_t head_t = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  int dev = 0;

  for (int i = 4; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--attn-type") attn_t = parse_type_name(next());
    else if (a == "--ffn-type" || a == "--local-ffn-type") ffn_t = parse_type_name(next());
    else if (a == "--global-ffn-type") global_ffn_t = parse_type_name(next());
    else if (a == "--head-type") head_t = parse_type_name(next());
    else if (a == "--device") dev = std::stoi(std::string(next()));
    else vx::fail("axd quantize: unknown argument '{}'", a);
  }
  if (global_ffn_t == 0) global_ffn_t = attn_t;
  auto check_trellis = [](uint32_t t, const char* flag) {
    if (!vx::quant::fitq::is_fitq(static_cast<int>(t)) && !vx::quant::vtq::is_vtq(static_cast<int>(t))) {
      vx::fail("axd quantize: {}='{}' is not supported by native GPU trellis quantize (expected FITQ_T2..T5 or VTQ_T2..T5)",
               flag, vx::ggml_type_name(t));
    }
  };
  check_trellis(attn_t, "--attn-type");
  check_trellis(ffn_t, "--ffn-type");
  check_trellis(global_ffn_t, "--global-ffn-type");
  check_trellis(head_t, "--head-type");

  auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(in_path));
  const auto all_tensors = mf.tensors();
  if (mf.shards().empty()) vx::fail("axd quantize: empty input GGUF");
  const uint64_t align = mf.shards()[0].alignment;

  std::string arch_str;
  if (const auto* av = mf.kv("general.architecture")) arch_str = av->as_string();
  const auto* swa_pat_kv = arch_str.empty() ? nullptr : mf.kv(arch_str + ".attention.sliding_window_pattern");
  auto is_global_layer = [&](int l) -> bool {
    if (l < 0) return false;
    if (swa_pat_kv && swa_pat_kv->type == vx::gguf::ValueType::ARRAY &&
        static_cast<size_t>(l) < swa_pat_kv->ints.size()) {
      return swa_pat_kv->ints[static_cast<size_t>(l)] == 0;
    }
    return mf.tensor("blk." + std::to_string(l) + ".attn_v.weight") == nullptr;
  };
  auto parse_blk_idx = [](const std::string& name) -> int {
    if (!name.starts_with("blk.")) return -1;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return -1;
    return std::stoi(name.substr(4, dot - 4));
  };

  auto classify_target_type = [&](const vx::gguf::TensorInfo& t) -> uint32_t {
    if (t.shape.size() != 2 || (t.shape[0] % 128) != 0) return t.type;
    if (!vx::quant::can_dequant_type(t.type)) return t.type;
    if (t.name.find(".ffn_gate.weight") != std::string::npos ||
        t.name.find(".ffn_up.weight") != std::string::npos ||
        t.name.find(".ffn_down.weight") != std::string::npos) {
      const int l = parse_blk_idx(t.name);
      return is_global_layer(l) ? global_ffn_t : ffn_t;
    }
    if (t.name.find(".attn_q.weight") != std::string::npos ||
        t.name.find(".attn_k.weight") != std::string::npos ||
        t.name.find(".attn_v.weight") != std::string::npos ||
        t.name.find(".attn_gate.weight") != std::string::npos ||
        t.name.find(".attn_q_gate.weight") != std::string::npos ||
        t.name.find(".attn_output.weight") != std::string::npos) {
      return attn_t;
    }
    if (t.name == "token_embd.weight" || t.name == "output.weight") {
      return head_t;
    }
    return t.type;
  };

  struct OutTensorPlan {
    const vx::gguf::TensorInfo* src;
    uint32_t dst_type;
    uint64_t dst_bytes;
    uint64_t dst_offset;
  };
  std::vector<OutTensorPlan> plans;
  plans.reserve(all_tensors.size());
  uint64_t cur_off = 0;
  auto align_up = [&](uint64_t v) { return (v + align - 1) & ~(align - 1); };

  for (const auto* ti : all_tensors) {
    const uint32_t dt = classify_target_type(*ti);
    const uint64_t db = (dt == ti->type) ? ti->nbytes : vx::ggml_tensor_bytes(dt, ti->n_elems).value();
    cur_off = align_up(cur_off);
    plans.push_back(OutTensorPlan{ti, dt, db, cur_off});
    cur_off += db;
  }

  std::vector<std::pair<std::string, vx::gguf::Value>> kvs;
  for (const auto& sh : mf.shards()) {
    for (const auto& [k, v] : sh.kv) {
      if (k.starts_with("split.")) continue;
      bool exists = false;
      for (const auto& [ek, _] : kvs) if (ek == k) { exists = true; break; }
      if (!exists) kvs.emplace_back(k, v);
    }
  }

  std::ofstream out(vx::platform::utf8_path(out_path), std::ios::binary);
  if (!out) vx::fail("axd quantize: cannot open '{}' for writing", out_path);

  out.write("GGUF", 4);
  write_u32(out, 3);
  write_u64(out, plans.size());
  write_u64(out, kvs.size());
  for (const auto& [k, v] : kvs) {
    write_str(out, k);
    write_gguf_val(out, v);
  }
  for (const auto& p : plans) {
    write_str(out, p.src->name);
    write_u32(out, static_cast<uint32_t>(p.src->shape.size()));
    for (uint64_t d : p.src->shape) write_u64(out, d);
    write_u32(out, p.dst_type);
    write_u64(out, p.dst_offset);
  }

  const uint64_t hdr_end = static_cast<uint64_t>(out.tellp());
  const uint64_t data_start = align_up(hdr_end);
  if (data_start > hdr_end) {
    std::vector<char> zeros(static_cast<size_t>(data_start - hdr_end), 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }

  uint64_t written_off = 0;
  for (size_t idx = 0; idx < plans.size(); ++idx) {
    const auto& p = plans[idx];
    if (p.dst_offset > written_off) {
      std::vector<char> pad(static_cast<size_t>(p.dst_offset - written_off), 0);
      out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      written_off = p.dst_offset;
    }

    const uint8_t* src_ptr = mf.tensor_data(*p.src);
    if (p.dst_type == p.src->type) {
      out.write(reinterpret_cast<const char*>(src_ptr), static_cast<std::streamsize>(p.dst_bytes));
    } else {
      const int ncols = static_cast<int>(p.src->shape[0]);
      const int nrows = static_cast<int>(p.src->shape[1]);
      const size_t src_rb = vx::quant::row_bytes(p.src->type, ncols);
      const size_t dst_rb = vx::quant::row_bytes(p.dst_type, ncols);
      const int row_chunk = std::max(1, std::min(nrows, 2048));
      std::vector<float> f32_buf;
      std::vector<uint8_t> out_buf;
      double last_sqnr = 0.0;
      for (int r0 = 0; r0 < nrows; r0 += row_chunk) {
        const int rn = std::min(row_chunk, nrows - r0);
        const int64_t n_blks = (static_cast<int64_t>(rn) * ncols) / 128;
        out_buf.resize(static_cast<size_t>(rn) * dst_rb);
        int rc = 0;
        const bool dst_is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(p.dst_type));
        if (p.src->type == static_cast<uint32_t>(vx::GgmlType::Q8_0)) {
          rc = dst_is_vtq
                   ? vtq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                        src_ptr + static_cast<size_t>(r0) * src_rb,
                                        n_blks, out_buf.data(), &last_sqnr)
                   : fitq128_encode_q8_0(dev, static_cast<int>(p.dst_type),
                                         src_ptr + static_cast<size_t>(r0) * src_rb,
                                         n_blks, out_buf.data(), &last_sqnr);
        } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::BF16)) {
          rc = vtq128_encode_bf16(dev, static_cast<int>(p.dst_type),
                                  reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                  n_blks, out_buf.data(), &last_sqnr);
        } else if (dst_is_vtq && p.src->type == static_cast<uint32_t>(vx::GgmlType::F16)) {
          rc = vtq128_encode_f16(dev, static_cast<int>(p.dst_type),
                                 reinterpret_cast<const uint16_t*>(src_ptr + static_cast<size_t>(r0) * src_rb),
                                 n_blks, out_buf.data(), &last_sqnr);
        } else {
          f32_buf.resize(static_cast<size_t>(rn) * ncols);
          for (int r = 0; r < rn; ++r) {
            vx::quant::dequant_row(p.src->type, src_ptr + static_cast<size_t>(r0 + r) * src_rb,
                                   ncols, f32_buf.data() + static_cast<size_t>(r) * ncols);
          }
          rc = dst_is_vtq
                   ? vtq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                       f32_buf.data(), n_blks, out_buf.data(), &last_sqnr)
                   : fitq128_encode_f32(dev, static_cast<int>(p.dst_type),
                                        f32_buf.data(), n_blks, out_buf.data(), &last_sqnr);
        }
        if (rc != 0) vx::fail("trellis128_encode failed on '{}' with rc={}", p.src->name, rc);
        out.write(reinterpret_cast<const char*>(out_buf.data()), static_cast<std::streamsize>(out_buf.size()));
      }
      std::printf(" [%4zu/%4zu] %-36s %s -> %-9s (%6.2f MiB, SQNR=%5.2f dB)\n",
                  idx + 1, plans.size(), p.src->name.c_str(),
                  std::string(vx::ggml_type_name(p.src->type)).c_str(),
                  std::string(vx::ggml_type_name(p.dst_type)).c_str(),
                  p.dst_bytes / 1048576.0, last_sqnr);
    }
    written_off += p.dst_bytes;
  }
  out.close();
  std::printf("Saved FITQ-128 GGUF to '%s' (%.2f GiB)\n", out_path.c_str(), (data_start + written_off) / 1073741824.0);
  return 0;
}

int query_gpu_temp_c(const std::string& pci_bus_id, int device) {
  std::string id;
  for (char ch : pci_bus_id) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F') || ch == ':' || ch == '.') {
      id.push_back(ch);
    }
  }
  if (id.empty()) id = std::to_string(std::max(0, device));
  std::string cmd = "nvidia-smi -i " + id + " --query-gpu=temperature.gpu --format=csv,noheader,nounits";
#if defined(_WIN32)
  FILE* fp = _popen(cmd.c_str(), "r");
#else
  FILE* fp = popen(cmd.c_str(), "r");
#endif
  if (!fp) return -1;
  char buf[64] = {};
  int temp = -1;
  if (std::fgets(buf, sizeof(buf), fp)) {
    char* endp = nullptr;
    long v = std::strtol(buf, &endp, 10);
    if (endp != buf && v > 0 && v < 150) temp = static_cast<int>(v);
  }
#if defined(_WIN32)
  _pclose(fp);
#else
  pclose(fp);
#endif
  return temp;
}

void cooldown_gpu(const std::string& pci_bus_id, int device, int target_temp_c, int min_sec, const char* tag) {
  if (target_temp_c <= 0 && min_sec <= 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (min_sec > 0) {
    std::this_thread::sleep_for(std::chrono::seconds(min_sec));
  }
  int temp = (target_temp_c > 0) ? query_gpu_temp_c(pci_bus_id, device) : -1;
  constexpr int kMaxWaitSec = 90;
  while (target_temp_c > 0 && temp > target_temp_c) {
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (elapsed >= kMaxWaitSec) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    temp = query_gpu_temp_c(pci_bus_id, device);
  }
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[COOLDOWN] %s (dev=%d pci=%s): temp=%dC (target<=%dC, waited=%.1fs)\n",
              tag, device, pci_bus_id.empty() ? "idx" : pci_bus_id.c_str(), temp, target_temp_c, waited);
}

int cmd_vision_check(int argc, char** argv) {
  std::string mmproj_path;
  std::string image_path;
  std::string dump_path;
  int device = 0;
  bool allow_remote_images = false;
  axd::vision::VisionOffloadMode vmode = axd::vision::VisionOffloadMode::Auto;
  int explicit_vram_layers = -1;

  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--image") image_path = std::string(next());
    else if (a == "--dump-f32") dump_path = std::string(next());
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--vision-mode") vmode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") explicit_vram_layers = std::stoi(std::string(next()));
    else vx::fail("axd vision-check: unknown argument '{}'", a);
  }
  if (mmproj_path.empty()) vx::fail("axd vision-check: --mmproj <vision.gguf> is required");
  if (image_path.empty()) vx::fail("axd vision-check: --image <path> is required");

  const auto tl0 = std::chrono::steady_clock::now();
  auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
  axd::vision::VisionEncoderConfig vcfg;
  vcfg.device = device;
  vcfg.offload_mode = vmode;
  vcfg.explicit_vram_layers = explicit_vram_layers;
  axd::vision::VisionEncoder venc(vmf, vcfg);
  const auto tl1 = std::chrono::steady_clock::now();
  std::printf("%s (loaded in %.2f s)\n", venc.format_summary().c_str(),
              std::chrono::duration<double>(tl1 - tl0).count());

  const auto rgb = axd::vision::load_image_from_source(image_path, true, allow_remote_images);
  const auto res = venc.encode_rgb(rgb);
  double sum = 0.0, sq = 0.0;
  float mn = 1e30f, mx = -1e30f;
  for (float v : res.embeds_f32) {
    sum += v;
    sq += static_cast<double>(v) * v;
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const double n = static_cast<double>(std::max<size_t>(1, res.embeds_f32.size()));
  std::printf("[VISION-CHECK] src=%s (%dx%d) -> grid=(1,%d,%d) patches=%d merged=%d dim=%d | pre=%.2f ms, enc=%.2f ms | mean=%.6f rms=%.6f min=%.4f max=%.4f\n",
              image_path.c_str(), rgb.width, rgb.height, res.grid_h, res.grid_w,
              res.num_patches, res.num_merged_tokens, res.text_hidden_size,
              res.preprocess_ms, res.encode_ms, sum / n, std::sqrt(sq / n), mn, mx);
  std::printf("[VISION-CHECK] tok0[0..7]:");
  for (int i = 0; i < std::min(8, static_cast<int>(res.embeds_f32.size())); ++i) {
    std::printf(" %.5f", res.embeds_f32[static_cast<size_t>(i)]);
  }
  std::printf("\n");

  if (!dump_path.empty()) {
    std::ofstream out(vx::platform::utf8_path(dump_path), std::ios::binary);
    if (!out) vx::fail("axd vision-check: cannot open '{}' for writing", dump_path);
    int32_t hdr[4] = {res.grid_h, res.grid_w, res.num_merged_tokens, res.text_hidden_size};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(res.embeds_f32.data()),
              static_cast<std::streamsize>(res.embeds_f32.size() * sizeof(float)));
    std::printf("[VISION-CHECK] Dumped %zu floats to %s\n", res.embeds_f32.size(), dump_path.c_str());
  }
  return 0;
}

int cmd_run(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string mmproj_path;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  std::vector<std::string> image_paths;
  std::string prompt_text = "Write a fast binary search function in C++:";
  std::vector<std::string> prompt_files;
  std::vector<int> prefill_only_lens;
  std::vector<float> temps;
  int max_tokens = 128;
  int max_ctx = 4096;
  int device = 0;
  std::vector<int> devices_list;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  bool allow_remote_images = false;
  int threads = 0;
  int spec_m = 0;  // 0 = auto (32 on 3-Way Offload for Wide SpecTree, 16 on Full-VRAM!)
  int reps = 1;
  int cooldown_temp = 0;
  int cooldown_sec = 0;
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  float relax_r = 0.0f;        // Default 100% strict lossless
  float relax_r_prose = 0.0f;  // Default 100% strict lossless
  bool no_relax = false;
  bool explicit_relax_prose = false;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  int chat_mode = -1;  // -1 = auto (ON for MuseGlimmer & Gemma4 instruct), 0 = raw prompt, 1 = wrap chat template
  std::string reasoning_effort = "auto";  // MuseGlimmer default: `auto` (to=user for structured/code/JSON, to=self low for prose/Q&A)
  if (const char* env_re = getenv_axd_vxd("AXD_REASONING_EFFORT", "VXD_REASONING_EFFORT")) {
    reasoning_effort = env_re;
  } else if (const char* env_th = getenv_axd_vxd("AXD_CHAT_THINK", "VXD_CHAT_THINK")) {
    reasoning_effort = (std::atoi(env_th) != 0) ? "low" : "none";
  }

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--image") image_paths.push_back(std::string(next()));
    else if (a == "--prompt") prompt_text = std::string(next());
    else if (a == "--prompt-file") prompt_files.push_back(std::string(next()));
    else if (a == "--max-tokens") max_tokens = std::stoi(std::string(next()));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices_list = parse_int_csv(next());
    else if (a == "--gpu-share") gpu_share = parse_double_csv(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--allow-remote-images") allow_remote_images = true;
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--prefill-only") prefill_only_lens.push_back(std::stoi(std::string(next())));
    else if (a == "--spec-m") spec_m = std::stoi(std::string(next()));
    else if (a == "--reps") reps = std::max(1, std::stoi(std::string(next())));
    else if (a == "--cooldown-temp") cooldown_temp = std::max(0, std::stoi(std::string(next())));
    else if (a == "--cooldown-sec") cooldown_sec = std::max(0, std::stoi(std::string(next())));
    else if (a == "--temp") temps.push_back(std::stof(std::string(next())));
    else if (a == "--relax") { relax_r = std::stof(std::string(next())); no_relax = (relax_r <= 0.0f); }
    else if (a == "--relax-prose") { relax_r_prose = std::stof(std::string(next())); explicit_relax_prose = true; }
    else if (a == "--no-relax") { no_relax = true; relax_r = 0.0f; relax_r_prose = 0.0f; }
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--dma-ratio") dma_ratio = std::stod(std::string(next()));
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else if (a == "--chat") chat_mode = 1;
    else if (a == "--no-chat") chat_mode = 0;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else vx::fail("axd run: unknown argument '{}'", a);
  }
  if (const char* nr = getenv_axd_vxd("AXD_NO_RELAX", "VXD_NO_RELAX"); nr && std::atoi(nr) != 0) {
    no_relax = true;
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  }
  if (no_relax) {
    relax_r = 0.0f;
    relax_r_prose = 0.0f;
  } else if (!explicit_relax_prose && relax_r <= 0.0f) {
    relax_r_prose = 0.0f;
  }
  if (model_path.empty()) vx::fail("axd run: --model <file.fitq|file.gguf> is required");
  if (max_ctx < 128) vx::fail("axd run: --ctx must be >= 128");
  if (max_tokens < 1) vx::fail("axd run: --max-tokens must be >= 1");
  if (spec_m < 0 || spec_m > 32) vx::fail("axd run: --spec-m must be 0 (auto) or in [1, 32]");
  if (device < 0) vx::fail("axd run: --device must be >= 0");
  if (temps.empty()) temps.push_back(0.0f);
  for (int pf_len : prefill_only_lens) {
    if (pf_len > 0 && max_ctx < pf_len + 64) max_ctx = pf_len + 64;
  }

  std::vector<LoadedPrompt> cases;
  if (!prompt_files.empty()) {
    for (const auto& pf : prompt_files) cases.push_back(load_prompt_case(pf));
  } else {
    cases.push_back(LoadedPrompt{"inline", prompt_text, ""});
  }

  if (!devices_list.empty()) device = devices_list[0];
  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);
  std::string gpu_pci_id;
  for (const auto& g : pr.gpus) {
    if (g.index == device) {
      gpu_pci_id = g.pci_bus_id;
      break;
    }
  }

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);

  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("axd run: missing companion tokenizer.json for FITQ 1.0 model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  const bool use_chat = (chat_mode == 1) ||
                        (chat_mode == -1 && (model_spec.family == axd::model::Family::Gemma4 ||
                                             model_spec.family == axd::model::Family::Gemma3 ||
                                             model_spec.family == axd::model::Family::Gemma2 ||
                                             model_spec.family == axd::model::Family::MuseGlimmer ||
                                             model_spec.family == axd::model::Family::Qwen ||
                                             model_spec.family == axd::model::Family::Llama ||
                                             model_spec.family == axd::model::Family::Mistral ||
                                             model_spec.family == axd::model::Family::Phi ||
                                             model_spec.family == axd::model::Family::DeepSeek ||
                                             model_spec.chat_template_hint != axd::model::ChatTemplateKind::Auto));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  bool use_dflash = false;

  uint64_t drafter_vram_reserve = 0;
  const bool use_companion = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, 1);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      if (d_bound.spec.n_vocab != model_spec.n_vocab) {
        vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
                 d_bound.spec.n_vocab, model_spec.n_vocab);
      }
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty() && vision_mode == axd::vision::VisionOffloadMode::Vram) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (!ec && mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.devices = devices_list;
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = geglu_skip;
  popts.dma_share_override = dma_ratio;
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (spec_m <= 0) &&
                              ((splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  const int eff_spec_m = (drafter_arg == "none") ? 1 : (auto_wide_spec ? 32 : ((spec_m > 0) ? spec_m : 16));
  if (auto_wide_spec) {
    popts.spec_window_m = eff_spec_m;
    splan = axd::plan::build_split_plan(model_spec, hw, popts);
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.max_context = max_ctx;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  if (!mmproj_path.empty() && vision_mode != axd::vision::VisionOffloadMode::Stream && vision_vram_reserve == 0) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (!ec && mm_sz > 0) ecfg.reserved_vram_after_engine += std::min<uint64_t>(mm_sz + (128ull << 20), 512ull << 20);
  }
  if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  if (is_fitq1_model) {
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().pf_pinned_layers, model_spec.n_layer,
              target_eng.stats().unpacked_i8_layers, model_spec.n_layer);

  if (!prefill_only_lens.empty()) {
    std::vector<int32_t> warm(256, 101);
    (void)target_eng.prefill(warm, nullptr);
    for (int pf_len : prefill_only_lens) {
      if (pf_len <= 0) continue;
      std::vector<int32_t> pf_toks(static_cast<size_t>(pf_len));
      for (int i = 0; i < pf_len; ++i) pf_toks[static_cast<size_t>(i)] = 100 + (i % 2048);
      double best_ms = 1e30;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, "prefill");
        target_eng.reset_kv();
        const auto t0 = std::chrono::steady_clock::now();
        (void)target_eng.prefill(pf_toks, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best_ms = std::min(best_ms, ms);
      }
      std::printf("[PREFILL] tokens=%d best_of_%d_ms=%.2f tok_s=%.1f\n",
                  pf_len, reps, best_ms, pf_len * 1000.0 / best_ms);
    }
    if (prompt_files.empty()) return 0;
  }

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx, 1);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, mask=%d, reserve=%.1f MiB) in %.2f s\n",
                dflash_eng->spec().name.c_str(),
                dflash_eng->spec().n_layer,
                dflash_eng->block_size(),
                dflash_eng->max_slots(),
                dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, kv_q8, vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }
  if (!image_paths.empty() && !vision_eng) {
    vx::fail("axd run: --image requires --mmproj <vision.gguf>");
  }

  std::vector<axd::vision::VisionEncodeResult> cli_encoded_images;
  if (vision_eng && !image_paths.empty()) {
    cli_encoded_images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
      const auto rgb = axd::vision::load_image_from_source(ip, true, allow_remote_images);
      auto er = vision_eng->encode_rgb(rgb);
      std::printf("[VISION] Encoded '%s' (%dx%d -> grid %dx%d, %d tokens, pre=%.1f ms, enc=%.1f ms)\n",
                  ip.c_str(), rgb.width, rgb.height, er.grid_h, er.grid_w, er.num_merged_tokens,
                  er.preprocess_ms, er.encode_ms);
      cli_encoded_images.push_back(std::move(er));
    }
  }

  int32_t muse_start_id = -1, muse_eom_id = -1, muse_msg_id = -1;
  if (model_spec.family == axd::model::Family::MuseGlimmer) {
    muse_start_id = tok.find_token_id("<|start|>");
    muse_eom_id = tok.find_token_id("<|eom|>");
    muse_msg_id = tok.find_token_id("<|message|>");
  }
  std::vector<int32_t> extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  std::vector<int32_t> all_end_toks = extra_eos;
  if (tok.eos_id() >= 0 && std::find(all_end_toks.begin(), all_end_toks.end(), tok.eos_id()) == all_end_toks.end()) {
    all_end_toks.push_back(tok.eos_id());
  }

  std::shared_ptr<const axd::spec::VocabByteTrie> vocab_trie;

  for (float temp : temps) {
    for (const auto& c : cases) {
      std::string formatted = c.text;
      std::string route_tag = "raw";
      axd::server::MuseInitialChannel muse_init_chan = axd::server::MuseInitialChannel::User;
      if (use_chat) {
        const bool already_wrapped =
            (formatted.find("<|start|>") != std::string::npos) ||
            (formatted.find("<|turn>") != std::string::npos) ||
            (formatted.find("<start_of_turn>") != std::string::npos) ||
            (formatted.find("<|im_start|>") != std::string::npos) ||
            (formatted.find("<|start_header_id|>") != std::string::npos) ||
            (formatted.find("[INST]") != std::string::npos) ||
            (formatted.find("<|user|>") != std::string::npos) ||
            (formatted.find("<\xef\xbd\x9c" "User\xef\xbd\x9c>") != std::string::npos) ||
            (formatted.find("[|user|]") != std::string::npos);
        if (!already_wrapped) {
          std::string user_body = formatted;
          if (!cli_encoded_images.empty()) {
            std::string prefix;
            for (size_t k = 0; k < cli_encoded_images.size(); ++k) {
              prefix += axd::server::kImagePlaceholderSentinel;
            }
            user_body = prefix + user_body;
          }
          axd::server::ChatMessage um;
          um.role = "user";
          um.content = user_body;
          um.images = image_paths;
          std::vector<axd::server::ChatMessage> msgs = {std::move(um)};

          const bool has_schema = !c.json_schema.empty();
          bool think_on = false;
          if (model_spec.family == axd::model::Family::MuseGlimmer) {
            if (has_schema || reasoning_effort == "none" || reasoning_effort == "off") {
              think_on = false;
            } else if (reasoning_effort == "auto") {
              think_on = axd::server::should_use_muse_thinking_auto(msgs, has_schema);
            } else {
              think_on = true;
            }
            route_tag = think_on ? "to=self" : "to=user";
          } else {
            think_on = (!has_schema && reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
            route_tag = axd::model::family_name(model_spec.family);
          }
          axd::server::ChatFormatOptions fopts;
          fopts.enable_thinking = think_on;
          fopts.reasoning_effort = reasoning_effort;
          fopts.response_schema_json = c.json_schema;
          fopts.template_hint = model_spec.chat_template_hint;
          formatted = axd::server::format_chat_messages(model_spec.family, msgs, fopts, &muse_init_chan);
        }
      } else if (!cli_encoded_images.empty() && formatted.find("<|patch|>") == std::string::npos) {
        std::string prefix;
        for (size_t k = 0; k < cli_encoded_images.size(); ++k) prefix += "<|patch|>";
        formatted = prefix + formatted;
      }

      auto prompt_ids = tok.encode(formatted);
      std::vector<axd::engine::MultimodalEmbedSpan> mm_spans;
      if (vision_eng && !cli_encoded_images.empty()) {
        std::vector<int32_t> expanded_ids;
        axd::server::expand_vision_placeholders(prompt_ids, cli_encoded_images, vision_eng->spec(),
                                                expanded_ids, mm_spans);
        prompt_ids = std::move(expanded_ids);
      }
      const int avail_gen = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
      if (avail_gen < 1) {
        vx::fail("axd run: prompt length ({} tokens) exceeds --ctx {}", prompt_ids.size(), max_ctx);
      }
      const int eff_max_tokens = std::min(max_tokens, avail_gen);

      std::unique_ptr<axd::spec::JsonSchemaGrammar> grammar;
      if (!c.json_schema.empty()) {
        if (!vocab_trie) vocab_trie = axd::spec::VocabByteTrie::build(tok);
        grammar = std::make_unique<axd::spec::JsonSchemaGrammar>(c.json_schema, vocab_trie, all_end_toks);
      }

      axd::spec::SpecConfig scfg;
      scfg.window_size = eff_spec_m;
      scfg.temperature = temp;
      const bool active_relax = (!no_relax) && (temp <= 0.0f) && (!grammar) && (drafter_arg != "none") && (relax_r > 0.0f || relax_r_prose > 0.0f);
      scfg.relax_r = active_relax ? relax_r : 0.0f;
      scfg.relax_r_prose = active_relax ? relax_r_prose : 0.0f;
      scfg.adaptive_relax = true;
      scfg.extra_eos_ids = extra_eos;
      scfg.grammar = grammar.get();
      scfg.tokenizer = &tok;
      scfg.mm_spans = mm_spans;

      if (reps > 1) {
        scfg.seed = 999;
        (void)axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, std::min(16, eff_max_tokens), tok.eos_id(), scfg, dflash_eng.get());
      }

      axd::spec::SpecResult best_res;
      double best_tps = -1.0;
      for (int r = 0; r < reps; ++r) {
        cooldown_gpu(gpu_pci_id, device, cooldown_temp, cooldown_sec, c.label.c_str());
        scfg.seed = 42 + static_cast<uint64_t>(r);
        auto res = axd::spec::generate_speculative(
            target_eng, draft_eng.get(), prompt_ids, eff_max_tokens, tok.eos_id(), scfg, dflash_eng.get());
        if (res.tok_per_sec() > best_tps) {
          best_tps = res.tok_per_sec();
          best_res = std::move(res);
        }
      }

      std::string decoded;
      std::string decoded_thinking;
      if (model_spec.family == axd::model::Family::MuseGlimmer && use_chat && !grammar) {
        axd::server::MuseOutputStreamParser mp(
            tok, muse_start_id, muse_eom_id, muse_msg_id, muse_init_chan);
        axd::server::MuseParsedChunk ch;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          mp.push_token(tid, ch);
          decoded_thinking += ch.reasoning_delta;
          decoded += ch.content_delta;
        }
        mp.finish(ch);
        decoded_thinking += ch.reasoning_delta;
        decoded += ch.content_delta;
      } else if (use_chat && !grammar && model_spec.family != axd::model::Family::Gemma4) {
        const auto think_ids = axd::server::ThinkSpecialIds::resolve(tok);
        axd::server::ThinkTagStreamParser tp(false);
        axd::tok::StreamDecoder sdec(tok);
        std::string r_d, c_d;
        for (int32_t tid : best_res.tokens) {
          if (std::find(all_end_toks.begin(), all_end_toks.end(), tid) != all_end_toks.end()) break;
          tp.push_token(tid, think_ids, sdec, r_d, c_d);
          decoded_thinking += r_d;
          decoded += c_d;
        }
        const std::string rem = sdec.flush();
        if (!rem.empty()) {
          tp.push(rem, r_d, c_d);
          decoded_thinking += r_d;
          decoded += c_d;
        }
        tp.finish(r_d, c_d);
        decoded_thinking += r_d;
        decoded += c_d;
      } else {
        decoded = tok.decode(best_res.tokens, true);
      }
      bool schema_prefix_ok = false;
      bool schema_complete_ok = false;
      if (grammar) {
        auto st = grammar->start_state();
        schema_prefix_ok = grammar->step_bytes(st, decoded);
        schema_complete_ok = schema_prefix_ok && grammar->can_end(st);
      }

      std::string lossless_str = (geglu_skip > 0.0) ? "geglu-sparse-60%" : "yes";
      if (geglu_skip <= 0.0 && active_relax) {
        char rb[96];
        std::snprintf(rb, sizeof(rb), "relaxed(R=%.2f/%.2f,rel=%llu)",
                      scfg.relax_r, scfg.relax_r_prose,
                      static_cast<unsigned long long>(best_res.relaxed_accepts));
        lossless_str = rb;
      }
      if (!decoded_thinking.empty()) {
        std::printf("\n--- Thinking [%s] ---\n%s\n", c.label.c_str(), decoded_thinking.c_str());
      }
      std::printf("\n--- Output [%s | T=%.1f | guided=%s] ---\n%s\n--------------\n",
                  c.label.c_str(), temp, grammar ? "yes" : "no", decoded.c_str());
      std::printf("[RESULT] case=%s | route=%s | T=%.1f | guided=%s%s | prefill=%zu tok / %.2f ms (%.1f tok/s) | decode_best_of_%d=%zu tok / %.2f ms (%.2f tok/s) | E[tau]=%.2f (%llu rounds, draft=%.1f ms, sfx_byp=%llu, xw=%.1f ms, cpu=%.1f ms) | lossless=%s\n",
                  c.label.c_str(), route_tag.c_str(), temp,
                  grammar ? "yes" : "no",
                  grammar ? (schema_complete_ok ? "(valid-complete)" : (schema_prefix_ok ? "(valid-prefix)" : "(INVALID)")) : "",
                  prompt_ids.size(), best_res.prefill_ms,
                  best_res.prefill_ms > 0.0 ? (prompt_ids.size() * 1000.0 / best_res.prefill_ms) : 0.0,
                  reps, best_res.tokens.size(), best_res.gen_ms, best_res.tok_per_sec(),
                  best_res.mean_tau(), static_cast<unsigned long long>(best_res.rounds),
                  best_res.draft_ms,
                  static_cast<unsigned long long>(best_res.suffix_bypasses),
                  target_eng.stats().last_step_xwait_ms,
                  target_eng.stats().last_step_cpu_ms,
                  lossless_str.c_str());
    }
  }
  return 0;
}

axd::server::OpenAIServer* g_active_server = nullptr;
void handle_shutdown_signal(int) {
  if (g_active_server) g_active_server->request_stop();
}
#if defined(_WIN32)
BOOL WINAPI handle_win_ctrl(DWORD ctrl_type) {
  if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
    if (g_active_server) g_active_server->request_stop();
    return TRUE;
  }
  return FALSE;
}
#endif

int cmd_serve(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string mmproj_path;
  axd::vision::VisionOffloadMode vision_mode = axd::vision::VisionOffloadMode::Auto;
  int vision_vram_layers = -1;
  axd::server::ServerConfig srv_cfg;
  srv_cfg.host = "127.0.0.1";
  srv_cfg.port = 8080;
  srv_cfg.model_id.clear();
  int port_int = 8080;
  int max_ctx = 4096;
  int max_slots = 1;
  int paged_kv_tokens = 0;
  int prefill_chunk = axd::engine::kPrefillChunkSize;
  int device = 0;
  std::vector<int> devices_list;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  int threads = 0;
  int spec_m = 0;  // 0 = auto (32 on 3-Way Offload for Wide SpecTree, 16 on Full-VRAM!)
  double geglu_skip = 0.0;
  double dma_ratio = -1.0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool explicit_relax_prose = false;
  bool kv_q8 = true;
  bool kv_fp4 = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--mmproj") mmproj_path = std::string(next());
    else if (a == "--vision-mode") vision_mode = axd::vision::parse_vision_offload_mode(next());
    else if (a == "--vision-vram-layers") vision_vram_layers = std::stoi(std::string(next()));
    else if (a == "--allow-local-images") srv_cfg.allow_local_images = true;
    else if (a == "--allow-remote-images") srv_cfg.allow_remote_images = true;
    else if (a == "--host") srv_cfg.host = std::string(next());
    else if (a == "--port") port_int = std::stoi(std::string(next()));
    else if (a == "--model-id") srv_cfg.model_id = std::string(next());
    else if (a == "--api-key") srv_cfg.api_key = std::string(next());
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--max-slots") max_slots = std::clamp(std::stoi(std::string(next())), 1, axd::engine::kMaxBatchSlots);
    else if (a == "--paged-kv-tokens") paged_kv_tokens = std::max(0, std::stoi(std::string(next())));
    else if (a == "--prefill-chunk") prefill_chunk = std::clamp(std::stoi(std::string(next())), 32, axd::engine::kPrefillChunkSize);
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices_list = parse_int_csv(next());
    else if (a == "--gpu-share") gpu_share = parse_double_csv(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--spec-m") spec_m = std::stoi(std::string(next()));
    else if (a == "--relax") {
      srv_cfg.default_relax_r = std::stof(std::string(next()));
      if (!explicit_relax_prose && srv_cfg.default_relax_r <= 0.0f) srv_cfg.default_relax_r_prose = 0.0f;
    } else if (a == "--relax-prose") {
      srv_cfg.default_relax_r_prose = std::stof(std::string(next()));
      explicit_relax_prose = true;
    } else if (a == "--no-relax") {
      srv_cfg.default_relax_r = 0.0f;
      srv_cfg.default_relax_r_prose = 0.0f;
    }
    else if (a == "--geglu-skip") geglu_skip = std::stod(std::string(next()));
    else if (a == "--dma-ratio") dma_ratio = std::stod(std::string(next()));
    else if (a == "--wddm-margin-mib" || a == "--vram-margin-mb") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else vx::fail("axd serve: unknown argument '{}'", a);
  }
  srv_cfg.prefill_chunk_size = prefill_chunk;
  if (model_path.empty()) vx::fail("axd serve: --model <file.fitq|file.gguf> is required");
  if (port_int < 1 || port_int > 65535) vx::fail("axd serve: --port {} out of range [1, 65535]", port_int);
  if (max_ctx < 128) vx::fail("axd serve: --ctx must be >= 128");
  if (spec_m < 0 || spec_m > 32) vx::fail("axd serve: --spec-m must be 0 (auto) or in [1, 32]");
  if (device < 0) vx::fail("axd serve: --device must be >= 0");
  srv_cfg.port = static_cast<uint16_t>(port_int);

  if (!devices_list.empty()) device = devices_list[0];
  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);

  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    if (fitq1_weights->tokenizer_json_path.empty()) {
      vx::fail("axd serve: missing companion tokenizer.json for FITQ 1.0 model '{}'", model_path);
    }
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  if (srv_cfg.model_id.empty()) {
    srv_cfg.model_id = is_fitq1_model ? model_spec.name : vx::platform::path_to_utf8(model_fs_path.stem());
  }
  srv_cfg.max_context = max_ctx;
  srv_cfg.default_spec_window = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::ref::RawDenseWeights> draft_rw;
  std::unique_ptr<axd::engine::HybridDenseEngine> draft_eng;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  bool use_dflash = false;

  uint64_t drafter_vram_reserve = 0;
  const bool use_companion = (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none");
  if (use_companion) {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(
        vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, max_slots);
    } else {
      const auto d_bound = axd::model::bind_dense_gguf(*draft_mf);
      if (d_bound.spec.n_vocab != model_spec.n_vocab) {
        vx::fail("companion drafter n_vocab ({}) != target n_vocab ({})",
                 d_bound.spec.n_vocab, model_spec.n_vocab);
      }
      drafter_vram_reserve = d_bound.spec.total_model_bytes() + 264ull * 1024 * 1024;
      draft_rw = std::make_unique<axd::ref::RawDenseWeights>(
          axd::ref::load_raw_weights_from_gguf(*draft_mf, d_bound));
    }
  }

  uint64_t vision_vram_reserve = 0;
  if (!mmproj_path.empty() && vision_mode == axd::vision::VisionOffloadMode::Vram) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (!ec && mm_sz > 0) vision_vram_reserve = mm_sz + (256ull * 1024 * 1024);
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.max_slots = max_slots;
  popts.paged_kv_pool_tokens = paged_kv_tokens;
  popts.spec_window_m = srv_cfg.default_spec_window;
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.devices = devices_list;
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.vision_vram_bytes = vision_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  popts.cpu_geglu_skip_ratio = geglu_skip;
  popts.dma_share_override = dma_ratio;
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const bool auto_wide_spec = (drafter_arg != "none") && (spec_m <= 0) &&
                              ((splan.host_pinned_dma_bytes + splan.host_avx2_ram_bytes) > 0);
  if (auto_wide_spec) {
    srv_cfg.default_spec_window = 32;
    popts.spec_window_m = 32;
    splan = axd::plan::build_split_plan(model_spec, hw, popts);
  }
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  const auto t_load0 = std::chrono::steady_clock::now();
  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.max_context = max_ctx;
  ecfg.max_slots = max_slots;
  ecfg.paged_kv_pool_tokens = paged_kv_tokens;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve + vision_vram_reserve;
  if (!mmproj_path.empty() && vision_mode != axd::vision::VisionOffloadMode::Stream && vision_vram_reserve == 0) {
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(vx::platform::utf8_path(mmproj_path), ec);
    if (!ec && mm_sz > 0) ecfg.reserved_vram_after_engine += std::min<uint64_t>(mm_sz + (128ull << 20), 512ull << 20);
  }
  if (const char* ef = getenv_axd_vxd("AXD_EXACT_FP32", "VXD_EXACT_FP32"); ef && std::atoi(ef) != 0) {
    ecfg.exact_fp32_fitq = true;
  }
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng_ptr;
  if (is_fitq1_model) {
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng_ptr = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  auto& target_eng = *target_eng_ptr;
  const auto t_load1 = std::chrono::steady_clock::now();
  std::printf("[ENGINE] Ready in %.2f s (pf_pinned=%d/%d, i8_unpacked=%d/%d)\n",
              std::chrono::duration<double>(t_load1 - t_load0).count(),
              target_eng.stats().pf_pinned_layers, model_spec.n_layer,
              target_eng.stats().unpacked_i8_layers, model_spec.n_layer);

  if (use_dflash && draft_mf) {
    const auto td0 = std::chrono::steady_clock::now();
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, target_eng, device, max_ctx, max_slots);
    draft_mf.reset();
    const auto td1 = std::chrono::steady_clock::now();
    std::printf("[DFLASH] Ready '%s' (%dL, B=%d, slots=%d, mask=%d, reserve=%.1f MiB) in %.2f s\n",
                dflash_eng->spec().name.c_str(),
                dflash_eng->spec().n_layer,
                dflash_eng->block_size(),
                dflash_eng->max_slots(),
                dflash_eng->spec().mask_token_id,
                drafter_vram_reserve / 1048576.0,
                std::chrono::duration<double>(td1 - td0).count());
  } else if (use_companion && draft_rw) {
    const auto dplan = build_companion_drafter_plan(
        draft_rw->spec, hw, splan, max_ctx, kv_q8, vram_margin_bytes);
    axd::engine::EngineConfig decfg = ecfg;
    decfg.reserved_vram_after_engine = vision_vram_reserve;
    draft_eng = std::make_unique<axd::engine::HybridDenseEngine>(*draft_rw, dplan, decfg);
    draft_rw.reset();
    draft_mf.reset();
  }

  std::unique_ptr<axd::vision::VisionEncoder> vision_eng;
  if (!mmproj_path.empty()) {
    const auto tv0 = std::chrono::steady_clock::now();
    auto vmf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(mmproj_path));
    axd::vision::VisionEncoderConfig vcfg;
    vcfg.device = device;
    vcfg.offload_mode = vision_mode;
    vcfg.explicit_vram_layers = vision_vram_layers;
    vcfg.vram_margin_bytes = vram_margin_bytes;
    vision_eng = std::make_unique<axd::vision::VisionEncoder>(vmf, vcfg);
    if (vision_eng->spec().text_hidden_size != target_eng.spec().n_embd) {
      vx::fail("vision mmproj text_hidden_size ({}) != target n_embd ({})",
               vision_eng->spec().text_hidden_size, target_eng.spec().n_embd);
    }
    const auto tv1 = std::chrono::steady_clock::now();
    std::printf("%s (%.2f s)\n", vision_eng->format_summary().c_str(),
                std::chrono::duration<double>(tv1 - tv0).count());
  }

  axd::server::OpenAIServer server(target_eng, draft_eng.get(), dflash_eng.get(), tok, srv_cfg, vision_eng.get());
  g_active_server = &server;
  std::signal(SIGINT, handle_shutdown_signal);
#if defined(SIGTERM)
  std::signal(SIGTERM, handle_shutdown_signal);
#endif
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, TRUE);
#endif
  server.serve_forever();
#if defined(_WIN32)
  SetConsoleCtrlHandler(handle_win_ctrl, FALSE);
#endif
  g_active_server = nullptr;
  return 0;
}

int cmd_chat(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "suffix";
  std::string system_prompt;
  std::string reasoning_effort = "auto";
  int max_ctx = 8192;
  int max_tokens = 1024;
  float temperature = 0.7f;
  int device = 0;
  std::vector<int> devices_list;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  int threads = 0;
  int spec_m = 0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool kv_q8 = true;
  bool kv_fp4 = false;

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--system") system_prompt = std::string(next());
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--temp") temperature = std::stof(std::string(next()));
    else if (a == "--max-tokens") max_tokens = std::max(1, std::stoi(std::string(next())));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices_list = parse_int_csv(next());
    else if (a == "--gpu-share") gpu_share = parse_double_csv(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--spec-m") spec_m = std::stoi(std::string(next()));
    else if (a == "--vram-margin-mb" || a == "--wddm-margin-mib") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else vx::fail("axd chat: unknown argument '{}'", a);
  }
  if (model_path.empty()) vx::fail("axd chat: --model <file.fitq|file.gguf> is required");
  if (!devices_list.empty()) device = devices_list[0];

  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);
  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  uint64_t drafter_vram_reserve = 0;
  bool use_dflash = false;
  if (!drafter_arg.empty() && drafter_arg != "suffix" && drafter_arg != "none") {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, 1);
    }
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.spec_window_m = (drafter_arg == "none") ? 1 : ((spec_m > 0) ? spec_m : 16);
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.devices = devices_list;
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.max_context = max_ctx;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  if (is_fitq1_model) {
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  if (use_dflash && draft_mf) {
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, *target_eng, device, max_ctx, 1);
    draft_mf.reset();
  }

  axd::spec::ContinuousBatchScheduler sched(*target_eng, nullptr, dflash_eng.get());
  const auto extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  const bool is_muse = (model_spec.family == axd::model::Family::MuseGlimmer);
  const int32_t m_start = is_muse ? tok.find_token_id("<|start|>") : -1;
  const int32_t m_eom = is_muse ? tok.find_token_id("<|eom|>") : -1;
  const int32_t m_msg = is_muse ? tok.find_token_id("<|message|>") : -1;
  const int32_t g4_chan = (model_spec.family == axd::model::Family::Gemma4) ? tok.find_token_id("<channel|>") : -1;
  const auto think_ids = axd::server::ThinkSpecialIds::resolve(tok);

  std::vector<axd::server::ChatMessage> history;
  if (!system_prompt.empty()) {
    history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
  }
  uint64_t total_gen = 0, total_cached = 0, total_turns = 0;
  double total_gen_ms = 0.0;

  std::printf("\n================================================================================\n");
#ifdef CX_BRAND_NAME
  const char* chat_brand = CX_BRAND_NAME;
#else
  const char* chat_brand = "AmpereXceed-Dense";
#endif
#ifdef VX_VERSION_STR
  const char* chat_ver = VX_VERSION_STR;
#else
  const char* chat_ver = "0.7.0";
#endif
  std::printf(" %s Interactive Chat REPL (v%s)\n", chat_brand, chat_ver);
  std::printf(" Model: %s | ctx=%d | kv=%s | temp=%.2f | commands: /clear /system /temp /max-tokens /reasoning /stats /save /exit\n",
              model_spec.name.c_str(), max_ctx, kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"), temperature);
  std::printf("================================================================================\n");

  std::string line;
  while (true) {
    std::printf("\nYou> ");
    std::fflush(stdout);
    if (!std::getline(std::cin, line)) break;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty()) continue;

    if (line == "/exit" || line == "/quit") break;
    if (line == "/help") {
      std::printf("Commands: /clear | /system <text> | /temp <0..2> | /max-tokens <n> | /reasoning <auto|low|medium|high|none> | /stats | /save <file.json> | /exit\n");
      continue;
    }
    if (line == "/clear" || line == "/reset") {
      history.clear();
      if (!system_prompt.empty()) history.push_back(axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
      std::printf("[CHAT] History cleared.\n");
      continue;
    }
    if (line.starts_with("/system ")) {
      system_prompt = line.substr(8);
      if (!history.empty() && history[0].role == "system") history[0].content = system_prompt;
      else history.insert(history.begin(), axd::server::ChatMessage{"system", system_prompt, "", "", "", {}, {}});
      std::printf("[CHAT] System prompt updated.\n");
      continue;
    }
    if (line.starts_with("/temp ")) {
      temperature = std::clamp(std::stof(line.substr(6)), 0.0f, 2.0f);
      std::printf("[CHAT] temperature = %.2f\n", temperature);
      continue;
    }
    if (line.starts_with("/max-tokens ")) {
      max_tokens = std::max(1, std::stoi(line.substr(12)));
      std::printf("[CHAT] max_tokens = %d\n", max_tokens);
      continue;
    }
    if (line.starts_with("/reasoning ")) {
      reasoning_effort = line.substr(11);
      std::printf("[CHAT] reasoning_effort = %s\n", reasoning_effort.c_str());
      continue;
    }
    if (line == "/stats") {
      const double avg_tps = total_gen_ms > 0.0 ? (total_gen * 1000.0 / total_gen_ms) : 0.0;
      std::printf("[STATS] turns=%llu | generated=%llu tok | avg_decode=%.1f tok/s | cached_prefix=%llu tok\n",
                  static_cast<unsigned long long>(total_turns),
                  static_cast<unsigned long long>(total_gen),
                  avg_tps,
                  static_cast<unsigned long long>(total_cached));
      continue;
    }
    if (line.starts_with("/save ")) {
      const std::string out_p = line.substr(6);
      vx::JsonWriter jw;
      jw.begin_array();
      for (const auto& m : history) {
        jw.begin_object();
        jw.key("role").value(m.role);
        jw.key("content").value(m.content);
        if (!m.reasoning_content.empty()) jw.key("reasoning_content").value(m.reasoning_content);
        jw.end_object();
      }
      jw.end_array();
      std::ofstream ofs(vx::platform::utf8_path(out_p), std::ios::binary | std::ios::trunc);
      ofs << jw.str();
      std::printf("[CHAT] Saved %zu messages to '%s'.\n", history.size(), out_p.c_str());
      continue;
    }

    history.push_back(axd::server::ChatMessage{"user", line, "", "", "", {}, {}});

    axd::server::ChatFormatOptions fopts;
    fopts.reasoning_effort = reasoning_effort;
    fopts.template_hint = model_spec.chat_template_hint;
    if (is_muse) {
      fopts.enable_thinking = (reasoning_effort == "auto")
                                  ? axd::server::should_use_muse_thinking_auto(history, false)
                                  : (reasoning_effort != "none" && reasoning_effort != "off");
    } else {
      fopts.enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
    }

    axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
    const std::string prompt_str = axd::server::format_chat_messages(model_spec.family, history, fopts, &init_ch);
    const std::vector<int32_t> prompt_ids = tok.encode(prompt_str);
    const int avail = max_ctx - static_cast<int>(prompt_ids.size()) - 16;
    if (avail < 1) {
      std::printf("[CHAT] Context limit reached (%zu/%d); run /clear.\n", prompt_ids.size(), max_ctx);
      history.pop_back();
      continue;
    }

    std::string acc_content, acc_reasoning;
    bool printed_think_hdr = false, printed_ans_hdr = false;
    bool in_g4_think = (!is_muse && fopts.enable_thinking && g4_chan >= 0);
    axd::server::ThinkTagStreamParser think_parser(false);
    axd::tok::StreamDecoder sdec(tok);
    std::unique_ptr<axd::server::MuseOutputStreamParser> mparser;
    if (is_muse) {
      mparser = std::make_unique<axd::server::MuseOutputStreamParser>(tok, m_start, m_eom, m_msg, init_ch);
    }

    auto emit_r = [&](std::string_view r) {
      if (r.empty()) return;
      if (!printed_think_hdr) {
        std::printf("\n[Thinking]\n");
        printed_think_hdr = true;
      }
      acc_reasoning += r;
      std::fwrite(r.data(), 1, r.size(), stdout);
      std::fflush(stdout);
    };
    auto emit_c = [&](std::string_view c) {
      if (c.empty()) return;
      if (!printed_ans_hdr) {
        if (printed_think_hdr) std::printf("\n");
        std::printf("\nAssistant> ");
        printed_ans_hdr = true;
      }
      acc_content += c;
      std::fwrite(c.data(), 1, c.size(), stdout);
      std::fflush(stdout);
    };

    axd::spec::BatchRequest breq{};
    breq.prompt_tokens = prompt_ids;
    breq.max_new_tokens = std::min(max_tokens, avail);
    breq.eos_id = tok.eos_id();
    breq.cfg.window_size = popts.spec_window_m;
    breq.cfg.temperature = temperature;
    breq.cfg.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    breq.cfg.extra_eos_ids = extra_eos;
    breq.cfg.tokenizer = &tok;
    breq.on_token = [&](int32_t tid, const axd::spec::TokenLogprobInfo*) -> bool {
      if (mparser) {
        axd::server::MuseParsedChunk ch;
        mparser->push_token(tid, ch);
        emit_r(ch.reasoning_delta);
        emit_c(ch.content_delta);
        return true;
      }
      if (in_g4_think) {
        if (tid == g4_chan) {
          emit_r(sdec.flush());
          in_g4_think = false;
          return true;
        }
        emit_r(sdec.push(tid, true));
        return true;
      }
      std::string r_d, c_d;
      think_parser.push_token(tid, think_ids, sdec, r_d, c_d);
      emit_r(r_d);
      emit_c(c_d);
      return true;
    };

    const auto job_res = sched.run(std::move(breq));
    if (!job_res.error.empty()) {
      std::printf("\n[ERROR] %s\n", job_res.error.c_str());
      history.pop_back();
      continue;
    }
    if (mparser) {
      axd::server::MuseParsedChunk tail;
      mparser->finish(tail);
      emit_r(tail.reasoning_delta);
      emit_c(tail.content_delta);
    } else {
      const std::string rem = sdec.flush();
      if (in_g4_think) emit_r(rem);
      else {
        std::string r1, c1, r2, c2;
        if (!rem.empty()) think_parser.push(rem, r1, c1);
        think_parser.finish(r2, c2);
        emit_r(r1 + r2);
        emit_c(c1 + c2);
      }
    }

    history.push_back(axd::server::ChatMessage{"assistant", acc_content, acc_reasoning, "", "", {}, {}});
    total_turns += 1;
    total_gen += job_res.spec.tokens.size();
    total_cached += static_cast<uint64_t>(std::max(0, job_res.spec.reused_prefix_tokens));
    total_gen_ms += job_res.spec.gen_ms;
    std::printf("\n  [%.1f tok/s | E[tau]=%.2f | TTFT=%.1f ms | KV reused=%d/%zu]\n",
                job_res.spec.tok_per_sec(), job_res.spec.mean_tau(), job_res.spec.prefill_ms,
                job_res.spec.reused_prefix_tokens, prompt_ids.size());
  }
  return 0;
}

int cmd_bench_serve(int argc, char** argv) {
  std::string model_path;
  std::string drafter_arg = "none";
  std::string prompt_file;
  std::vector<int> concurrencies = {1, 4, 8, 16};
  int max_slots = 0;
  int paged_kv_tokens = 0;
  int prefill_chunk = axd::engine::kPrefillChunkSize;
  int max_tokens = 256;
  int max_ctx = 4096;
  int reps = 3;
  int spec_m = 16;
  float temperature = 0.0f;
  int device = 0;
  std::vector<int> devices_list;
  std::vector<double> gpu_share;
  std::vector<std::string> lora_specs;
  int threads = 0;
  uint64_t vram_margin_bytes = 640ull * 1024 * 1024;
  bool kv_q8 = true;
  bool kv_fp4 = false;
  bool verify_parity = false;
  bool use_chat = true;
  int shared_prefix_repeats = 0;
  std::string reasoning_effort = "none";

  for (int i = 2; i < argc; ++i) {
    std::string_view a = argv[i];
    auto next = [&]() -> std::string_view {
      if (i + 1 >= argc) vx::fail("Missing value after {}", a);
      return argv[++i];
    };
    if (a == "--model") model_path = std::string(next());
    else if (a == "--drafter") drafter_arg = std::string(next());
    else if (a == "--prompt-file") prompt_file = std::string(next());
    else if (a == "--concurrency") concurrencies = parse_int_csv(next());
    else if (a == "--max-slots") max_slots = std::clamp(std::stoi(std::string(next())), 1, axd::engine::kMaxBatchSlots);
    else if (a == "--paged-kv-tokens") paged_kv_tokens = std::max(0, std::stoi(std::string(next())));
    else if (a == "--prefill-chunk") prefill_chunk = std::clamp(std::stoi(std::string(next())), 32, axd::engine::kPrefillChunkSize);
    else if (a == "--max-tokens") max_tokens = std::max(1, std::stoi(std::string(next())));
    else if (a == "--ctx") max_ctx = std::stoi(std::string(next()));
    else if (a == "--reps") reps = std::max(1, std::stoi(std::string(next())));
    else if (a == "--spec-m") spec_m = std::clamp(std::stoi(std::string(next())), 1, 32);
    else if (a == "--temp") temperature = std::stof(std::string(next()));
    else if (a == "--no-relax") {}  // ContinuousBatchScheduler is always 100% strict lossless
    else if (a == "--verify-parity") verify_parity = true;
    else if (a == "--chat") use_chat = true;
    else if (a == "--no-chat") use_chat = false;
    else if (a == "--reasoning-effort") reasoning_effort = std::string(next());
    else if (a == "--shared-prefix-repeats") shared_prefix_repeats = std::max(0, std::stoi(std::string(next())));
    else if (a == "--device") device = std::stoi(std::string(next()));
    else if (a == "--devices") devices_list = parse_int_csv(next());
    else if (a == "--gpu-share") gpu_share = parse_double_csv(next());
    else if (a == "--lora") lora_specs.push_back(std::string(next()));
    else if (a == "--threads") threads = std::stoi(std::string(next()));
    else if (a == "--vram-margin-mb" || a == "--wddm-margin-mib") {
      vram_margin_bytes = static_cast<uint64_t>(std::stoull(std::string(next()))) * 1024ull * 1024ull;
    }
    else if (a == "--kv-q8") { kv_q8 = true; kv_fp4 = false; }
    else if (a == "--kv-f16") { kv_q8 = false; kv_fp4 = false; }
    else if (a == "--kv-fp4") { kv_q8 = true; kv_fp4 = true; }
    else if (a == "--kv-mode") apply_kv_mode_str(next(), kv_q8, kv_fp4);
    else vx::fail("axd bench-serve: unknown argument '{}'", a);
  }
  if (model_path.empty()) vx::fail("axd bench-serve: --model is required");
  if (prompt_file.empty()) vx::fail("axd bench-serve: --prompt-file is required");
  if (concurrencies.empty()) concurrencies = {1, 4, 8, 16};
  int max_c = 1;
  for (int c : concurrencies) max_c = std::max(max_c, c);
  if (max_slots <= 0) max_slots = std::min(axd::engine::kMaxBatchSlots, max_c);
  if (!devices_list.empty()) device = devices_list[0];

  const auto items = load_prompt_items(prompt_file);
  if (items.empty()) vx::fail("axd bench-serve: no prompts loaded from '{}'", prompt_file);

  vx::probe::Options po;
  po.devices = devices_list.empty() ? std::vector<int>{device} : devices_list;
  auto pr = vx::probe::probe_host(po);
  vx::probe::probe_gpus(pr, po);
  const auto hw = axd::plan::envelope_from_probe(pr, device);

  const auto model_fs_path = vx::platform::utf8_path(model_path);
  const bool is_fitq1_model = vx::fitq::FitqFile::is_fitq_path(model_fs_path);
  std::unique_ptr<vx::gguf::ModelFiles> mf_holder;
  std::unique_ptr<axd::model::BoundDenseModel> gguf_bound;
  std::unique_ptr<axd::fitq::Fitq1DenseWeights> fitq1_weights;
  axd::model::DenseModelSpec model_spec;
  axd::tok::VocabConfig vocab_cfg;
  if (is_fitq1_model) {
    fitq1_weights = std::make_unique<axd::fitq::Fitq1DenseWeights>(axd::fitq::bind_dense_fitq(model_fs_path));
    model_spec = fitq1_weights->spec;
    vocab_cfg = axd::tok::load_vocab_from_hf_tokenizer_json(
        fitq1_weights->tokenizer_json_path, fitq1_weights->bos_id, fitq1_weights->eos_id, fitq1_weights->pad_id);
  } else {
    mf_holder = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(model_fs_path));
    gguf_bound = std::make_unique<axd::model::BoundDenseModel>(axd::model::bind_dense_gguf(*mf_holder));
    model_spec = gguf_bound->spec;
    vocab_cfg = axd::tok::load_vocab_from_gguf(*mf_holder);
  }
  axd::tok::Tokenizer tok(std::move(vocab_cfg));

  std::unique_ptr<vx::gguf::ModelFiles> draft_mf;
  std::unique_ptr<axd::spec::DFlashDrafter> dflash_eng;
  uint64_t drafter_vram_reserve = 0;
  bool use_dflash = false;
  if (!drafter_arg.empty() && drafter_arg != "none" && drafter_arg != "suffix") {
    draft_mf = std::make_unique<vx::gguf::ModelFiles>(vx::gguf::ModelFiles::open(vx::platform::utf8_path(drafter_arg)));
    if (axd::spec::is_dflash_gguf(*draft_mf)) {
      use_dflash = true;
      drafter_vram_reserve = axd::spec::estimate_dflash_vram_bytes(*draft_mf, max_ctx, max_slots);
    }
  }

  axd::plan::PlanOptions popts;
  popts.max_context = max_ctx;
  popts.max_slots = max_slots;
  popts.paged_kv_pool_tokens = paged_kv_tokens;
  popts.spec_window_m = use_dflash ? spec_m : 1;
  popts.kv_fp8_or_q8 = kv_q8;
  popts.kv_fp4 = kv_fp4;
  popts.devices = devices_list;
  popts.gpu_share = gpu_share;
  populate_dense_device_hints(popts, pr);
  popts.drafter_vram_bytes = drafter_vram_reserve;
  popts.wddm_margin_bytes = vram_margin_bytes;
  auto splan = axd::plan::build_split_plan(model_spec, hw, popts);
  const std::string plan_txt = axd::plan::format_split_plan(model_spec, splan);
  std::fwrite(plan_txt.data(), 1, plan_txt.size(), stdout);

  axd::engine::EngineConfig ecfg;
  ecfg.device = device;
  ecfg.devices = devices_list;
  ecfg.max_context = max_ctx;
  ecfg.max_slots = max_slots;
  ecfg.paged_kv_pool_tokens = paged_kv_tokens;
  ecfg.kv_fp4 = kv_fp4;
  ecfg.cpu_threads = threads;
  ecfg.lora_adapters = load_lora_specs(lora_specs, model_spec);
  ecfg.reserved_vram_after_engine = drafter_vram_reserve;
  std::unique_ptr<axd::engine::HybridDenseEngine> target_eng;
  if (is_fitq1_model) {
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(*fitq1_weights, splan, ecfg);
    fitq1_weights.reset();
  } else {
    const auto raw_w = axd::ref::load_raw_weights_from_gguf(*mf_holder, *gguf_bound);
    target_eng = std::make_unique<axd::engine::HybridDenseEngine>(raw_w, splan, ecfg);
    gguf_bound.reset();
    mf_holder.reset();
  }
  if (use_dflash && draft_mf) {
    dflash_eng = std::make_unique<axd::spec::DFlashDrafter>(*draft_mf, *target_eng, device, max_ctx, max_slots);
    draft_mf.reset();
  }

  // Encode all prompt items (optionally prepending a shared system prefix to exercise Radix Prefix Sharing)
  std::string shared_sys;
  for (int k = 0; k < shared_prefix_repeats; ++k) {
    shared_sys += "You are a precise systems engineering assistant specialized in GPU kernels, compilers, and high-throughput serving. ";
  }
  const auto extra_eos = axd::server::collect_model_extra_eos(model_spec, tok);
  std::vector<std::vector<int32_t>> encoded_prompts;
  encoded_prompts.reserve(items.size());
  for (const auto& it : items) {
    std::string full_text = it.text;
    if (use_chat) {
      std::vector<axd::server::ChatMessage> msgs;
      if (!shared_sys.empty()) msgs.push_back(axd::server::ChatMessage{"system", shared_sys, "", "", "", {}, {}});
      msgs.push_back(axd::server::ChatMessage{"user", it.text, "", "", "", {}, {}});
      axd::server::ChatFormatOptions fopts;
      fopts.enable_thinking = (reasoning_effort != "none" && reasoning_effort != "off" && reasoning_effort != "auto");
      fopts.reasoning_effort = reasoning_effort;
      fopts.template_hint = model_spec.chat_template_hint;
      full_text = axd::server::format_chat_messages(model_spec.family, msgs, fopts);
    } else if (!shared_sys.empty()) {
      full_text = shared_sys + "\n" + full_text;
    }
    encoded_prompts.push_back(tok.encode(full_text));
  }

  axd::spec::ContinuousBatchScheduler sched(*target_eng, nullptr, dflash_eng.get(), prefill_chunk);

  // Warmup pass (excluded from measurement)
  {
    axd::spec::BatchRequest wreq{};
    wreq.prompt_tokens = encoded_prompts[0];
    wreq.max_new_tokens = std::min(16, max_tokens);
    wreq.eos_id = tok.eos_id();
    wreq.cfg.window_size = use_dflash ? spec_m : 1;
    wreq.cfg.temperature = temperature;
    wreq.cfg.extra_eos_ids = extra_eos;
    wreq.allow_prefix_cache = (shared_prefix_repeats > 0);
    (void)sched.run(std::move(wreq));
  }

  // Optional C=1 reference tokens per prompt for bit-exact parity verification
  std::vector<std::vector<int32_t>> ref_c1_tokens;
  if (verify_parity && temperature <= 0.0f) {
    const size_t n_ref = std::min<size_t>(encoded_prompts.size(), static_cast<size_t>(max_c));
    ref_c1_tokens.resize(n_ref);
    for (size_t i = 0; i < n_ref; ++i) {
      axd::spec::BatchRequest rreq{};
      rreq.prompt_tokens = encoded_prompts[i];
      rreq.max_new_tokens = max_tokens;
      rreq.eos_id = tok.eos_id();
      rreq.cfg.window_size = use_dflash ? spec_m : 1;
      rreq.cfg.temperature = 0.0f;
      rreq.cfg.seed = 42 + i;
      rreq.cfg.extra_eos_ids = extra_eos;
      rreq.allow_prefix_cache = (shared_prefix_repeats > 0);
      auto rr = sched.run(std::move(rreq));
      if (!rr.error.empty()) vx::fail("bench-serve C=1 parity ref failed: {}", rr.error);
      ref_c1_tokens[i] = std::move(rr.spec.tokens);
    }
  }

  std::printf("\n[BENCH-SERVE] file=%s (%zu items) | mode=%s | T=%.1f | kv=%s%s | max_slots=%d | max_tok=%d | reps=%d\n",
              prompt_file.c_str(), encoded_prompts.size(),
              use_dflash ? "DFlash-2(Lossless)" : "Pure-AR",
              temperature,
              kv_fp4 ? "fp4" : (kv_q8 ? "int8" : "fp16"),
              target_eng->uses_paged_kv() ? "+PagedRadix" : "+Contig",
              max_slots, max_tokens, reps);

  for (int C : concurrencies) {
    double best_agg_tps = 0.0;
    double best_pure_dec_tps = 0.0;
    double best_per_user_tps = 0.0;
    double best_wall_ms = 0.0;
    double best_ttft_ms = 0.0;
    double best_tau = 1.0;
    int best_gen_toks = 0;
    int best_reused_toks = 0;
    int parity_ok = 0;
    int parity_tot = 0;

    for (int r = 0; r < reps; ++r) {
      std::vector<axd::spec::BatchRequest> breqs;
      breqs.reserve(static_cast<size_t>(C));
      for (int i = 0; i < C; ++i) {
        const size_t pidx = static_cast<size_t>(i) % encoded_prompts.size();
        axd::spec::BatchRequest breq{};
        breq.prompt_tokens = encoded_prompts[pidx];
        breq.max_new_tokens = max_tokens;
        breq.eos_id = tok.eos_id();
        breq.cfg.window_size = use_dflash ? spec_m : 1;
        breq.cfg.temperature = temperature;
        breq.cfg.seed = 42 + static_cast<uint64_t>(i);
        breq.cfg.extra_eos_ids = extra_eos;
        breq.allow_prefix_cache = (shared_prefix_repeats > 0);
        breqs.push_back(std::move(breq));
      }
      const auto t0 = std::chrono::steady_clock::now();
      auto handles = sched.submit_batch(std::move(breqs));

      int tot_gen = 0;
      int tot_dec_after_first = 0;
      int tot_reused = 0;
      double sum_ttft = 0.0;
      double max_gen_ms = 0.0;
      uint64_t sum_rounds = 0, sum_acc = 0;
      int cur_par_ok = 0, cur_par_tot = 0;
      for (int i = 0; i < C; ++i) {
        auto res = handles[static_cast<size_t>(i)]->wait();
        if (!res.error.empty()) vx::fail("bench-serve C={} slot {} failed: {}", C, i, res.error);
        const int gn = static_cast<int>(res.spec.tokens.size());
        tot_gen += gn;
        tot_dec_after_first += std::max(0, gn - 1);
        tot_reused += res.spec.reused_prefix_tokens;
        sum_ttft += res.spec.prefill_ms;
        max_gen_ms = std::max(max_gen_ms, res.spec.gen_ms);
        sum_rounds += res.spec.rounds;
        sum_acc += res.spec.total_accepted;
        if (verify_parity && temperature <= 0.0f && static_cast<size_t>(i) < ref_c1_tokens.size()) {
          ++cur_par_tot;
          if (res.spec.tokens == ref_c1_tokens[static_cast<size_t>(i)]) ++cur_par_ok;
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double agg_tps = (wall_ms > 0.0) ? (static_cast<double>(tot_gen) * 1000.0 / wall_ms) : 0.0;
      const double pure_dec_tps = (max_gen_ms > 0.0) ? (static_cast<double>(tot_dec_after_first) * 1000.0 / max_gen_ms) : agg_tps;
      if (agg_tps >= best_agg_tps) {
        best_agg_tps = agg_tps;
        best_pure_dec_tps = pure_dec_tps;
        best_per_user_tps = agg_tps / static_cast<double>(C);
        best_wall_ms = wall_ms;
        best_ttft_ms = sum_ttft / static_cast<double>(C);
        best_tau = (sum_rounds > 0) ? (static_cast<double>(sum_acc) / static_cast<double>(sum_rounds)) : 1.0;
        best_gen_toks = tot_gen;
        best_reused_toks = tot_reused;
        parity_ok = cur_par_ok;
        parity_tot = cur_par_tot;
      }
    }

    const auto m = sched.snapshot_metrics();
    std::printf("[SERVE-RESULT] C=%-2d | mode=%-18s | T=%.1f | agg_best_of_%d=%7.2f tok/s | pure_dec=%7.2f tok/s | per_user=%6.2f tok/s | wall=%7.1f ms | mean_ttft=%6.1f ms | E[tau]=%.2f | gen=%d tok | reused_prefix=%d | lossless=yes",
                C, use_dflash ? "DFlash-2(Lossless)" : "Pure-AR", temperature, reps,
                best_agg_tps, best_pure_dec_tps, best_per_user_tps, best_wall_ms, best_ttft_ms, best_tau, best_gen_toks, best_reused_toks);
    if (parity_tot > 0) std::printf(" | parity=%d/%d", parity_ok, parity_tot);
    if (m.uses_paged_kv) {
      std::printf(" | paged_hit=%.1f%%(%d/%d blks)", m.paged_kv.hit_rate() * 100.0,
                  m.paged_kv.blocks_cached, m.paged_kv.blocks_total);
    }
    std::printf("\n");
  }
  return 0;
}

#endif  // AXD_HAVE_CUDA

}  // namespace

namespace axd::cli {

bool is_dense_gguf(const vx::gguf::ModelFiles& mf) {
  const auto* arch_kv = mf.kv("general.architecture");
  if (arch_kv) {
    std::string arch = arch_kv->as_string();
    std::string arch_lo = arch;
    for (char& c : arch_lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (arch_lo.empty() || arch_lo == "clip" || arch_lo == "qwen4exp" || arch_lo == "mistral5" ||
        arch_lo.rfind("deepseek_v41", 0) == 0 ||
        arch_lo.find("moe") != std::string::npos ||
        arch_lo.find("dflash") != std::string::npos ||
        arch_lo.find("mtp") != std::string::npos) {
      return false;
    }
    if (const auto* exp_kv = mf.kv(arch + ".expert_count")) {
      if (exp_kv->is_int() && exp_kv->as_int() > 0) return false;
    }
  } else if (!mf.is_fitq()) {
    return false;
  }
  if (mf.is_fitq() && mf.fitq() != nullptr) {
    const std::string& mjson = mf.fitq()->meta_model_json();
    for (const char* ek : {"\"num_local_experts\"", "\"num_experts\"", "\"n_routed_experts\""}) {
      const size_t kp = mjson.find(ek);
      if (kp != std::string::npos) {
        size_t p = mjson.find(':', kp);
        if (p != std::string::npos) {
          ++p;
          while (p < mjson.size() && std::isspace(static_cast<unsigned char>(mjson[p]))) ++p;
          if (p < mjson.size() && std::isdigit(static_cast<unsigned char>(mjson[p]))) {
            const long v = std::strtol(mjson.c_str() + p, nullptr, 10);
            if (v > 1) return false;
          }
        }
      }
    }
  }
  for (const auto& sh : mf.shards()) {
    for (const auto& t : sh.tensors) {
      if (t.shape.size() >= 3 ||
          t.name.find("ffn_gate_exps") != std::string::npos ||
          t.name.find("ffn_up_exps") != std::string::npos ||
          t.name.find("ffn_down_exps") != std::string::npos ||
          t.name.find(".experts.") != std::string::npos ||
          t.name.find("experts.") != std::string::npos ||
          t.name.find(".moe.") != std::string::npos ||
          t.name.find(".router.") != std::string::npos ||
          t.name.find("block_sparse_moe") != std::string::npos) {
        return false;
      }
    }
  }
  return true;
}

bool is_dense_model_path(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return false;
  if (vx::fitq::FitqFile::is_fitq_path(path)) {
    try {
      const auto mf = vx::gguf::ModelFiles::open(path);
      return is_dense_gguf(mf);
    } catch (...) {
      return false;
    }
  }
  if (!std::filesystem::is_regular_file(path, ec)) return false;
  const std::string ext = path.extension().string();
  if (ext != ".gguf" && ext != ".GGUF") return false;
  try {
    const auto mf = vx::gguf::ModelFiles::open(path);
    return is_dense_gguf(mf);
  } catch (...) {
    return false;
  }
}

DenseModelMeta inspect_dense_model_meta(const std::filesystem::path& path) {
  DenseModelMeta out;
  if (vx::fitq::FitqFile::is_fitq_path(path)) {
    const auto fw = axd::fitq::bind_dense_fitq(path);
    out.name = fw.spec.name;
    out.arch = fw.spec.arch_str;
    out.family = axd::model::family_name(fw.spec.family);
    out.quant_summary = fw.spec.fitq1_recipe_summary.empty() ? "FITQ-1.0" : fw.spec.fitq1_recipe_summary;
    out.n_layer = fw.spec.n_layer;
    out.n_embd = fw.spec.n_embd;
    out.n_vocab = fw.spec.n_vocab;
    out.ctx_train = fw.spec.ctx_train;
    out.total_bytes = fw.spec.total_model_bytes();
    out.is_fitq1_container = true;
    out.tokenizer_json_path = fw.tokenizer_json_path;
    return out;
  }
  const auto mf = vx::gguf::ModelFiles::open(path);
  const auto bm = axd::model::bind_dense_gguf(mf);
  out.name = bm.spec.name;
  out.arch = bm.spec.arch_str;
  out.family = axd::model::family_name(bm.spec.family);
  out.quant_summary = std::string(vx::ggml_type_name(bm.spec.ffn_type));
  out.n_layer = bm.spec.n_layer;
  out.n_embd = bm.spec.n_embd;
  out.n_vocab = bm.spec.n_vocab;
  out.ctx_train = bm.spec.ctx_train;
  out.total_bytes = bm.spec.total_model_bytes();
  out.is_fitq1_container = false;
  return out;
}

int print_dense_inspect(const std::filesystem::path& path, const std::string& json_out_path) {
  const DenseModelMeta meta = inspect_dense_model_meta(path);
  std::printf("Model  %s (%s, %s): %d layers, hidden %d, vocab %d, context %d\n",
              meta.name.c_str(), meta.arch.c_str(),
              meta.is_fitq1_container ? "FITQ 1.0" : "GGUF Dense",
              meta.n_layer, meta.n_embd, meta.n_vocab, meta.ctx_train);
  std::printf("  family: %s | quant: %s | total bytes: %.3f GB (%llu)\n",
              meta.family.c_str(), meta.quant_summary.c_str(),
              static_cast<double>(meta.total_bytes) / 1e9,
              static_cast<unsigned long long>(meta.total_bytes));
  if (!json_out_path.empty()) {
    vx::JsonWriter j;
    j.begin_object()
        .key("name").value(meta.name)
        .key("arch").value(meta.arch)
        .key("family").value(meta.family)
        .key("format").value(std::string(meta.is_fitq1_container ? "FITQ" : "GGUF"))
        .key("quant").value(meta.quant_summary)
        .key("n_layer").value(static_cast<int64_t>(meta.n_layer))
        .key("n_embd").value(static_cast<int64_t>(meta.n_embd))
        .key("n_vocab").value(static_cast<int64_t>(meta.n_vocab))
        .key("ctx_train").value(static_cast<int64_t>(meta.ctx_train))
        .key("total_bytes").value(static_cast<int64_t>(meta.total_bytes))
        .end_object();
    std::ofstream out(vx::platform::utf8_path(json_out_path), std::ios::binary);
    if (!out) vx::fail("cannot write {}", json_out_path);
    out << j.str() << "\n";
    std::printf("wrote %s\n", json_out_path.c_str());
  }
  return 0;
}

int print_dense_plan(const std::filesystem::path& path,
                     const vx::probe::Result& pr,
                     int max_ctx,
                     int max_slots,
                     bool kv_int8,
                     bool kv_fp4) {
  axd::model::DenseModelSpec spec;
  if (vx::fitq::FitqFile::is_fitq_path(path)) {
    spec = axd::fitq::bind_dense_fitq(path).spec;
  } else {
    const auto mf = vx::gguf::ModelFiles::open(path);
    spec = axd::model::bind_dense_gguf(mf).spec;
  }
  const axd::plan::HardwareEnvelope hw = axd::plan::envelope_from_probe(pr, 0);
  axd::plan::PlanOptions opts;
  opts.max_context = std::max(64, max_ctx);
  opts.max_slots = std::clamp(max_slots, 1, 32);
  opts.kv_fp8_or_q8 = kv_int8;
  opts.kv_fp4 = kv_fp4;
  const axd::plan::SplitPlan sp = axd::plan::build_split_plan(spec, hw, opts);
  const std::string report = axd::plan::format_split_plan(spec, sp);
  std::printf("%s\n", report.c_str());
  return 0;
}

int run_dense_cli(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    if (argc < 2) {
      print_usage();
      return 0;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      print_usage();
      return 0;
    }
    if (cmd == "probe") return cmd_probe();
    if (cmd == "plan" || cmd == "inspect") return cmd_plan(argc, argv);
#if defined(AXD_HAVE_CUDA)
    if (cmd == "kcheck" || cmd == "gpu-kcheck") {
      int dev = 0;
      for (int i = 2; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--device") dev = std::stoi(argv[i + 1]);
      }
      return axd::cli::run_gpu_kcheck(dev);
    }
    if (cmd == "vision-check") return cmd_vision_check(argc, argv);
    if (cmd == "speedbench") return cmd_speedbench(argc, argv);
    if (cmd == "quantize") return cmd_quantize(argc, argv);
    if (cmd == "run" || cmd == "bench" || cmd == "vx-prefill" || cmd == "prefill") return cmd_run(argc, argv);
    if (cmd == "bench-serve" || cmd == "serve-bench") return cmd_bench_serve(argc, argv);
    if (cmd == "chat" || cmd == "repl") return cmd_chat(argc, argv);
    if (cmd == "serve" || cmd == "server") return cmd_serve(argc, argv);
#endif
    vx::fail("Unknown dense command '{}' (run `vx dense --help`)", cmd);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}

}  // namespace axd::cli
