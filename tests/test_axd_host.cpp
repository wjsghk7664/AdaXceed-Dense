#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

#include "core/ggml_types.h"
#include "core/kv_mode.h"
#include "engine/paged_kv.h"
#include "gguf/gguf.h"
#include "kern/cpu_fitq_avx2.h"
#include "model/dense_model.h"
#include "model/lora.h"
#include "plan/dense_planner.h"
#include "platform/platform.h"
#include "quant/dequant.h"
#include "quant/vtq.h"
#include "ref/dense_ref.h"
#include "kern/fitq_sp.cuh"
#include "server/openai_server.h"
#include "spec/adaptive_relax.h"
#include "spec/dflash_act_state.h"
#include "spec/json_grammar.h"
#include "spec/prose.h"
#include "spec/token_recycling.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_image.h"
#if defined(AXD_HAVE_CUDA)
#include "spec/speculative.h"
#endif

namespace {

int g_fails = 0;
#define AXD_EXPECT(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "[FAIL] %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++g_fails;                                                                \
    }                                                                           \
  } while (0)

void test_gemma4_31b_anatomy_and_planner() {
  const auto spec = axd::model::make_preset_spec(
      "gemma4-31b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));

  AXD_EXPECT(spec.n_layer == 60, "Gemma 4 31B has 60 layers");
  AXD_EXPECT(spec.count_sliding_layers() == 50, "Gemma 4 31B has 50 Local SWA layers");
  AXD_EXPECT(spec.count_global_layers() == 10, "Gemma 4 31B has 10 Global layers");
  AXD_EXPECT(spec.count_k_eq_v_layers() == 10, "Gemma 4 31B has 10 Unified K==V layers");
  const double params_b = spec.total_params() / 1e9;
  AXD_EXPECT(params_b > 30.5 && params_b < 30.9, "Gemma 4 31B total params == ~30.70B");

  axd::plan::PlanOptions opts;
  opts.max_context = 16384;
  opts.spec_window_m = 16;

  // Test across 8GB (RTX 3070), 12GB (RTX 3060), and 24GB (RTX 3090) sm_86 cards!
  axd::plan::PlanOptions opts_8k = opts;
  opts_8k.max_context = 8192;
  const auto plan_8g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3070-8g"), opts_8k);
  const auto plan_12g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  const auto plan_24g = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3090-24g"), opts);

  AXD_EXPECT(plan_8g.attn_layers_in_vram == 60, "All 60 Attention layers of Gemma 4 31B fit inside 8GB RTX 3070 VRAM at 8K ctx!");
  AXD_EXPECT(plan_12g.attn_layers_in_vram == 60, "All 60 Attention layers fit inside 12GB RTX 3060 VRAM!");
  AXD_EXPECT(plan_12g.kv_cache_vram_bytes < plan_12g.naive_kv_cache_bytes / 8,
             "INT8 SWA Ring shrinks 16K KV cache by >8x vs naive FP16 full-context KV");
  AXD_EXPECT(plan_12g.ffn_vram_ratio > 0.35 && plan_12g.ffn_dma_ratio > 0.03 && plan_12g.ffn_cpu_ratio > 0.10,
             "12GB RTX 3060 engages balanced 3-Way (VRAM + PCIe DMA + Dual-NUMA INT8-AVX2) FFN split");
  AXD_EXPECT(plan_24g.host_pinned_dma_bytes == 0 && plan_24g.host_avx2_ram_bytes == 0,
             "24GB RTX 3090 runs Gemma 4 31B FITQ 100% All-VRAM");

  // Test VRAM-Gated GeGLU Dynamic Sparsity (`cpu_geglu_skip_ratio = 0.60`)
  axd::plan::PlanOptions sparse_opts = opts;
  sparse_opts.cpu_geglu_skip_ratio = 0.60;
  const auto plan_12g_sparse = axd::plan::build_split_plan(spec, axd::plan::make_preset_card("rtx3060-12g"), sparse_opts);
  AXD_EXPECT(plan_12g_sparse.vram_cpu_gate_router_bytes > 0, "VRAM GeGLU gate router allocated for CPU FFN slice");
  AXD_EXPECT(plan_12g_sparse.host_avx2_active_bytes < plan_12g_sparse.host_avx2_ram_bytes / 2,
             "60% GeGLU cold-channel skipping cuts active CPU DDR reads by >2x");
  AXD_EXPECT(plan_12g_sparse.est_ar_tok_s > plan_12g.est_ar_tok_s * 1.30,
             "GeGLU dynamic sparsity accelerates M=1 AR decode throughput by >30%");

  // Also test Qwen3-32B SwiGLU Dense expansion preset
  const auto qwen_spec = axd::model::make_preset_spec("qwen3-32b");
  const auto qwen_plan = axd::plan::build_split_plan(qwen_spec, axd::plan::make_preset_card("rtx3060-12g"), opts);
  AXD_EXPECT(qwen_spec.act == axd::model::ActKind::SwiGLU, "Qwen3-32B binds as SwiGLU");
  AXD_EXPECT(qwen_plan.total_vram_used_bytes <= qwen_plan.usable_vram_budget, "WDDM budget strictly respected");

  // Test Muse-Glimmer-1.5-30B (27.85B Dense Text + DFlash-2) on a SINGLE 16GB Tesla V100 (sm_70): 100% Full-VRAM!
  const auto muse_spec = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  AXD_EXPECT(muse_spec.n_layer == 52, "Muse-Glimmer-1.5-30B has 52 layers");
  AXD_EXPECT(muse_spec.count_sliding_layers() == 39, "Muse-Glimmer-1.5-30B has 39 SWA W=2048 layers");
  AXD_EXPECT(muse_spec.count_global_layers() == 13, "Muse-Glimmer-1.5-30B has 13 Global NoPE layers");
  axd::plan::PlanOptions v100_opts;
  v100_opts.max_context = 32768;
  v100_opts.spec_window_m = 16;
  v100_opts.drafter_vram_bytes = 1380ull * 1024 * 1024;  // DFlash-2 5L FITQ_T3P5 + Q8_0 CandidateSelector
  const auto v100_plan = axd::plan::build_split_plan(muse_spec, axd::plan::make_preset_card("v100-16g"), v100_opts);
  AXD_EXPECT(v100_plan.attn_layers_in_vram == 52, "All 52 Gated-Attention layers fit in V100 16GB VRAM");
  AXD_EXPECT(v100_plan.host_pinned_dma_bytes == 0 && v100_plan.host_avx2_ram_bytes == 0,
             "Muse-Glimmer-1.5-30B + DFlash-2 + 32K KV runs 100% ALL-VRAM (0 PCIe/CPU offload!) on a single 16GB V100!");
  std::printf(" [PASS] Muse-Glimmer-1.5-30B (Single V100 16GB 100%% Full-VRAM!) & Gemma-4 3-Way Split Planner\n");
}

void test_dual_tokenizer() {
  // 1. SentencePiece ("llama") mode for Gemma 4
  axd::tok::VocabConfig spm;
  spm.model = "llama";
  spm.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "<start_of_turn>", "<end_of_turn>",
                "\xE2\x96\x81", "H", "e", "l", "o", "\xE2\x96\x81Hello", "He", "llo"};
  spm.scores = {0, 0, 0, 0, 0, 0, -1.0f, -5.0f, -5.0f, -5.0f, -5.0f, -0.5f, -2.0f, -2.0f};
  spm.types = {3, 3, 3, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1};
  spm.bos_id = 1;
  spm.eos_id = 2;
  spm.add_bos = true;
  spm.add_space_prefix = false;

  axd::tok::Tokenizer tok_spm(spm);
  const auto ids = tok_spm.encode("<start_of_turn>Hello Hello<end_of_turn>");
  AXD_EXPECT(!ids.empty() && ids[0] == 1 && ids[1] == 4 && ids.back() == 5, "Gemma SPM special token & BOS handling");
  const std::string roundtrip = tok_spm.decode(ids, /*skip_special=*/true);
  AXD_EXPECT(roundtrip == "Hello Hello", "Gemma SPM U+2581 space roundtrip");

  // 2. Byte-BPE ("gpt2") mode for Llama / Qwen
  axd::tok::VocabConfig bpe;
  bpe.model = "gpt2";
  bpe.tokens = {"<|endoftext|>", "a", "b", "c", "ab", "abc"};
  bpe.types = {3, 1, 1, 1, 1, 1};
  bpe.merges = {"a b", "ab c"};
  bpe.bos_id = -1;
  bpe.eos_id = 0;
  bpe.add_bos = false;
  axd::tok::Tokenizer tok_bpe(bpe);
  const auto bpe_ids = tok_bpe.encode("abc");
  AXD_EXPECT(bpe_ids.size() == 1 && bpe_ids[0] == 5, "Byte-BPE rank merge order");
  std::printf(" [PASS] Dual-mode Tokenizer (Gemma 4 SentencePiece + Llama/Qwen Byte-BPE)\n");
}

void test_avx2_fitq_pool_invariance() {
  const int H = 256;
  const int N_CPU = 256;
  const int M = 16;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 0.1f);

  std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(M * H);
  for (float& v : fg) v = nd(rng);
  for (float& v : fu) v = nd(rng);
  for (float& v : fd) v = nd(rng);
  for (float& v : x) v = nd(rng) * 3.0f;

  const uint32_t tp = static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
  const size_t rb_gu = vx::quant::row_bytes(tp, H);
  const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
  std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
  for (int r = 0; r < N_CPU; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
    vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
  }
  for (int r = 0; r < H; ++r) {
    vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
  }

  axd::kern::cpu::CpuFfnSlice sl{};
  sl.type = tp;
  sl.n_embd = H;
  sl.n_cpu = N_CPU;
  sl.rb_gu = rb_gu;
  sl.rb_down = rb_dn;
  sl.gate = qg.data();
  sl.up = qu.data();
  sl.down = qd.data();

  for (bool exact_fp32 : {false, true}) {
    axd::kern::cpu::CpuFfnPool pool(4, {}, exact_fp32);
    for (auto act : {axd::model::ActKind::GeGLU, axd::model::ActKind::SwiGLU}) {
      std::vector<float> y_m16(M * H, 0.0f), y_m1(M * H, 0.0f);
      pool.compute_sync(act, sl, x.data(), H, M, y_m16.data(), H);
      for (int m = 0; m < M; ++m) {
        pool.compute_sync(act, sl, x.data() + m * H, H, 1, y_m1.data() + m * H, H);
      }
      float max_diff = 0.0f;
      for (size_t i = 0; i < y_m16.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(y_m16[i] - y_m1[i]));
      }
      AXD_EXPECT(max_diff == 0.0f, "Multi-thread AVX2 CpuFfnPool M=1 vs M=16 strict bit-identical invariance");
    }
  }
  std::printf(" [PASS] Multi-thread 8-Wide AVX2 CpuFfnPool (vpmaddubsw INT8 & Exact FP32, M=1 vs M=16 diff == 0.0)\n");
}

void test_json_schema_grammar() {
  const char* sparkdash_raw = R"JSON({
    "name": "sparkdash-ko-json-guided-c1",
    "items": [{
      "p": "test",
      "json_schema": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "host": { "type": "string" },
            "gpuIndex": { "type": "integer" },
            "utilPct": { "type": "integer" }
          },
          "required": ["host", "gpuIndex", "utilPct"],
          "additionalProperties": false
        }
      }
    }]
  })JSON";

  const std::string schema = axd::spec::extract_json_schema_field(sparkdash_raw);
  AXD_EXPECT(!schema.empty(), "extract_json_schema_field extracts nested json_schema");

  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>", "```json", "[", "]", "{", "}", "\"", ":", ",", " ",
               "host", "gpuIndex", "utilPct", "extra", "0", "85",
               "<0xEC>", "<0x84>", "<0x9C>", "<0xEC>", "<0x9A>", "<0xB8>", "-01"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
              1, 1, 1, 1, 1, 1,
              6, 6, 6, 6, 6, 6, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  axd::spec::JsonSchemaGrammar g(schema, trie, {2});

  // 1) Reject markdown fence ` ```json ` at start; allow `[`!
  auto st0 = g.start_state();
  AXD_EXPECT(!g.is_token_allowed(st0, 4), "Markdown ```json token rejected at root");
  AXD_EXPECT(g.is_token_allowed(st0, 5), "Array '[' token allowed at root");

  // 2) Full Korean UTF-8 JSON (`"서울-01"`) + multi-byte `<0xXX>` token stepping!
  const std::string valid_ko = "[{\"host\": \"\xEC\x84\x9C\xEC\x9A\xB8-01\", \"gpuIndex\": 0, \"utilPct\": 85}]";
  AXD_EXPECT(g.validate_complete_json(valid_ko), "Valid Korean UTF-8 array-of-objects passes schema");

  // Step individual `<0xEC>`, `<0x84>`, `<0x9C>` byte tokens across token boundaries!
  auto st = g.start_state();
  AXD_EXPECT(g.step_bytes(st, "[{\"host\": \""), "Prefix up to Korean string value accepted");
  st = g.advance(st, 19);  // <0xEC> (1st byte of '서')
  AXD_EXPECT(!st.dead && !g.is_token_allowed(st, 9), "Closing quote forbidden mid-UTF8 codepoint");
  st = g.advance(st, 20);  // <0x84> (2nd byte of '서')
  st = g.advance(st, 21);  // <0x9C> (3rd byte of '서')
  AXD_EXPECT(!st.dead && g.is_token_allowed(st, 9), "Closing quote allowed once 3-byte Hangul codepoint completes");

  // 3) Reject missing required keys, extra keys (`additionalProperties: false`), and float for integer!
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0}]"), "Missing required utilPct rejected");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0, \"utilPct\": 85, \"extra\": 1}]"),
             "additionalProperties:false rejects extra key");
  AXD_EXPECT(!g.validate_complete_json("[{\"host\": \"a\", \"gpuIndex\": 0.5, \"utilPct\": 85}]"),
             "Float rejected for integer field");
  std::printf(" [PASS] Byte-Trie JSON Schema Grammar (UTF-8 Hangul byte splits + additionalProperties:false)\n");
}

void test_fitq_sp_roundtrip_and_prose_detector() {
  // 1) Bit-exact FITQ-SP Split-Plane concat pack + row unpack across all 6 FITQ tiers (58..63)
  const int K = 256;
  const int nb = K / 128;
  const int N0 = 5, N1 = 7, N = N0 + N1;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 0.25f);
  std::vector<float> f0(static_cast<size_t>(N0 * K)), f1(static_cast<size_t>(N1 * K));
  for (float& v : f0) v = nd(rng);
  for (float& v : f1) v = nd(rng);

  for (uint32_t tp : {58u, 59u, 60u, 61u, 62u, 63u}) {
    const size_t rb = vx::quant::row_bytes(tp, K);
    std::vector<uint8_t> q0(static_cast<size_t>(N0) * rb), q1(static_cast<size_t>(N1) * rb);
    for (int r = 0; r < N0; ++r) vx::quant::encode_fitq128_host_test(tp, f0.data() + r * K, K, q0.data() + r * rb);
    for (int r = 0; r < N1; ++r) vx::quant::encode_fitq128_host_test(tp, f1.data() + r * K, K, q1.data() + r * rb);

    std::vector<uint8_t> sp(static_cast<size_t>(N) * rb);
    const std::pair<const uint8_t*, int> segs[2] = {{q0.data(), N0}, {q1.data(), N1}};
    axd::kern::fitq_sp::pack_fitq_concat_sp(tp, segs, rb, sp.data(), nb);

    std::vector<uint8_t> row_out(rb);
    bool exact = true;
    for (int r = 0; r < N; ++r) {
      axd::kern::fitq_sp::unpack_fitq_row_sp(tp, sp.data(), N, nb, r, row_out.data());
      const uint8_t* exp_row = (r < N0) ? (q0.data() + r * rb) : (q1.data() + (r - N0) * rb);
      if (std::memcmp(row_out.data(), exp_row, rb) != 0) exact = false;
    }
    AXD_EXPECT(exact, "FITQ-SP pack_fitq_concat_sp + unpack_fitq_row_sp is 100% bit-exact");
  }

  // 2) VoltaXceed ProseState classifier across English, Korean Hangul, Fenced Code, and JSON braces
  axd::tok::VocabConfig vc;
  vc.model = "llama";
  vc.tokens = {"<pad>", "<bos>", "<eos>", "<unk>",
               "\xE2\x96\x81" "Hash", "\xE2\x96\x81" "tables", "\xE2\x96\x81" "provide", "\xE2\x96\x81" "fast",
               "\xE2\x96\x81" "lookup", ".",
               "\xE2\x96\x81\xED\x95\xB4\xEC\x8B\x9C",
               "\xE2\x96\x81\xED\x85\x8C\xEC\x9D\xB4\xEB\xB8\x94",
               "\xE2\x96\x81\xEC\x84\xA4\xEB\xAA\x85",
               "```", "python", "\n", "{", "}", "\"k\":", "|"};
  vc.scores.assign(vc.tokens.size(), -1.0f);
  vc.types = {3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  vc.bos_id = 1;
  vc.eos_id = 2;
  axd::tok::Tokenizer tok(vc);
  auto ptab = axd::spec::ProseTable::from_tokenizer(tok);

  axd::spec::ProseState ps_en(ptab);
  for (int i = 0; i < 20; ++i) ps_en.push(4 + (i % 6));
  AXD_EXPECT(ps_en.prose(), "English natural prose classified as prose() == true");

  axd::spec::ProseState ps_ko(ptab);
  for (int i = 0; i < 20; ++i) ps_ko.push(10 + (i % 3));
  AXD_EXPECT(ps_ko.prose(), "Korean Hangul natural prose classified as prose() == true");

  ps_en.push(13);  // ```
  ps_en.push(14);  // python (completes backtick run -> enters fence)
  AXD_EXPECT(!ps_en.prose(), "Fenced code block immediately switches prose() == false");
  ps_en.push(13);  // ```
  ps_en.push(15);  // \n (completes closing backtick run -> exits fence)
  AXD_EXPECT(ps_en.prose(), "Closing code fence restores prose() == true");

  ps_ko.push(16);  // {
  AXD_EXPECT(!ps_ko.prose(), "Open JSON brace depth > 0 switches prose() == false");
  ps_ko.push(17);  // }
  AXD_EXPECT(ps_ko.prose(), "Closing JSON brace restores prose() == true");

  std::printf(" [PASS] FITQ-SP 6-Tier Concat Roundtrip & VoltaXceed ProseState (EN/KO/Fence/JSON)\n");
}

void test_openai_server_protocol_and_chat() {
  // 1) JSON DOM parse & dump roundtrip (nested JSON Schema + Hangul UTF-8 + integer preservation)
  const char* req_raw = R"JSON({
    "model": "gemma-4-31b-fitq",
    "stream": true,
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [
      {"role": "system", "content": "You are a helpful GPU systems assistant."},
      {"role": "user", "content": [{"type": "text", "text": "서울 GPU 상태를 요약해줘"}]}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "telemetry",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "gpus": {"type": "integer"}
          },
          "required": ["city", "gpus"],
          "additionalProperties": false
        }
      }
    }
  })JSON";
  const auto dom = axd::server::JsonValue::parse(req_raw);
  AXD_EXPECT(dom.is_object() && dom.find("stream")->as_bool() == true, "JSON DOM parses root fields");
  const auto* rf_schema = dom.find("response_format")->find("json_schema")->find("schema");
  AXD_EXPECT(rf_schema && rf_schema->is_object(), "Nested response_format.json_schema.schema resolved");
  const std::string dumped_schema = rf_schema->dump();
  const auto reparsed = axd::server::JsonValue::parse(dumped_schema);
  AXD_EXPECT(reparsed.find("additionalProperties")->as_bool(true) == false,
             "JsonValue::dump roundtrips nested JSON Schema cleanly");

  // 2) Multi-turn Gemma 4 chat template prefix-exactness invariant (Turn 1 prompt + reply is prefix of Turn 2!)
  auto mk_msg = [](std::string role, std::string content, std::string reasoning = "") {
    axd::server::ChatMessage m;
    m.role = std::move(role);
    m.content = std::move(content);
    m.reasoning_content = std::move(reasoning);
    return m;
  };
  std::vector<axd::server::ChatMessage> turn1 = {
      mk_msg("user", "Write binary_search"),
  };
  const std::string p1 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn1, false);
  const std::string assistant_reply = "def binary_search(a, x): return 0";
  std::vector<axd::server::ChatMessage> turn2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply),
      mk_msg("user", "Explain complexity"),
  };
  const std::string p2 = axd::server::format_chat_messages(axd::model::Family::Gemma4, turn2, false);
  const std::string expected_prefix = p1 + assistant_reply + "<turn|>\n";
  AXD_EXPECT(p2.starts_with(expected_prefix),
             "Gemma 4 Turn-2 prompt preserves Turn-1 prompt + assistant response as an exact byte/token prefix!");

  // 2b) Multi-turn Muse Glimmer 1.5 chat template prefix-exactness invariant (both `to=user` & official `to=self` reasoning)
  const std::string mp1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, false, "none");
  const std::string mp2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn2, false, "none");
  AXD_EXPECT(mp2.starts_with(mp1 + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=user) prompt preserves Turn-1 prompt + assistant response + <|eot|> as exact prefix!");

  const std::string r_thought = "Need standard O(log n) binary search.";
  std::vector<axd::server::ChatMessage> muse_think_t2 = {
      mk_msg("user", "Write binary_search"),
      mk_msg("assistant", assistant_reply, r_thought),
      mk_msg("user", "Explain complexity"),
  };
  const std::string mt1 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "low");
  const std::string mt2 = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, muse_think_t2, true, "low");
  AXD_EXPECT(mt1.find("Reasoning strength: 8.") != std::string::npos &&
                 mt1.ends_with("<|start|>assistant to=self<|message|>"),
             "Muse Glimmer 1.5 official to=self low reasoning uses strength 8 and to=self header");
  AXD_EXPECT(mt2.starts_with(mt1 + r_thought + "<|eom|><|start|>assistant to=user<|message|>" + assistant_reply + "<|eot|>"),
             "Muse Glimmer 1.5 Turn-2 (to=self) preserves Turn-1 prompt + reasoning + reply as exact KV prefix!");
  const std::string mt_xh = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, turn1, true, "xhigh");
  AXD_EXPECT(mt_xh.find("Reasoning strength: 512.") != std::string::npos,
             "Muse Glimmer 1.5 xhigh reasoning maps to strength 512");

  // 2c) Automatic domain router (`should_use_muse_thinking_auto`): prose/Q&A -> to=self, structured/code-only/JSON -> to=user
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Write a detailed step-by-step explanation of how a hash map works.")}, false),
             "EN prose explanation routes to to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xed\x95\xb4\xec\x8b\x9c \xeb\xa7\xb5\xec\x9d\xb4 \xec\x96\xb4\xeb\x96\xbb\xea\xb2\x8c \xeb\x8f\x99\xec\x9e\x91\xed\x95\x98\xeb\x8a\x94\xec\xa7\x80 \xec\x84\xa4\xeb\xaa\x85\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO prose explanation routes to to=self reasoning");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Count from 1 to 200. Output only the numbers.")}, false),
             "EN structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "def binary_search(nums, target): Output only Python source.")}, false),
             "EN code-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "1\xeb\xb6\x80\xed\x84\xb0 200\xea\xb9\x8c\xec\xa7\x80 \xec\x88\xab\xec\x9e\x90\xeb\xa7\x8c \xec\xb6\x9c\xeb\xa0\xa5\xed\x95\xb4 \xec\xa3\xbc\xec\x84\xb8\xec\x9a\x94.")}, false),
             "KO structured enumeration routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Emit only a JSON array of GPU metrics.")}, false),
             "Free JSON-only request routes to direct to=user");
  AXD_EXPECT(!axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain hash maps.")}, true),
             "Active JSON Schema grammar always forces direct to=user");
  // Narrowed heuristic checks (v0.5.1): normal coding/explanation questions should NOT be misrouted to no-thinking!
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Explain why def foo(x) fails on empty input.")}, false),
             "Code debugging explanation question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "Here is my snippet:\n```python\ndef f(x): return x+1\n```\nWhy does it fail?")}, false),
             "Fenced code question stays on to=self reasoning");
  AXD_EXPECT(axd::server::should_use_muse_thinking_auto({mk_msg("user", "\xec\x84\x9c\xec\x9a\xb8\xeb\xb6\x80\xed\x84\xb0 \xeb\xb6\x80\xec\x82\xb0\xea\xb9\x8c\xec\xa7\x80 KTX\xeb\xa1\x9c \xec\x96\xbc\xeb\xa7\x88\xeb\x82\x98 \xea\xb1\xb8\xeb\xa0\xa4?")}, false),
             "Korean '~부터 ~까지' travel question stays on to=self reasoning");

  // 3) Streaming StopSequenceFilter holdback across partial multi-chunk stop prefixes
  axd::server::StopSequenceFilter sf({"END_TURN", "\n---\n"});
  std::string out, chunk;
  AXD_EXPECT(!sf.push("Hello END", chunk), "Partial stop prefix held back without premature stop");
  out += chunk;
  AXD_EXPECT(out == "Hello ", "Safe prefix before 'END' emitted immediately");
  AXD_EXPECT(!sf.push(" world\n--", chunk), "Non-matching 'END ' released while '\\n--' held back");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Held-back 'END' released once mismatch confirmed");
  AXD_EXPECT(sf.push("-\nignored_trailing", chunk), "Full '\\n---\\n' match triggers immediate stop");
  out += chunk;
  AXD_EXPECT(out == "Hello END world", "Matched stop sequence and trailing text excluded from output");

  std::printf(" [PASS] OpenAI HTTP/SSE JSON DOM, Gemma 4 Multi-Turn Prefix Template & StopSequenceFilter\n");
}

#if defined(AXD_HAVE_CUDA)

void test_specinfer_multibranch_unbiasedness() {
  // Verify Theorem 3.1 exact target distribution (`KL == 0`) on a 5-node hybrid multi-branch tree:
  //   node 0 (root) -> child 1 (stochastic primary), child 2 (deterministic Rank-2) -> child 4 (det cont), child 3 (det Rank-3)
  const int V = 6;
  axd::engine::TreeWindow tree;
  tree.tokens = {0, 1, 2, 3, 4};
  tree.parent = {-1, 0, 0, 0, 2};
  const int32_t node_stoch[5] = {-1, 0, -1, -1, -1};

  const float logits[5 * V] = {
      // node 0: true P proportional to varied logits
      1.10f, 1.45f, 1.30f, 0.95f, 0.40f, -0.20f,
      // node 1
      0.20f, 0.80f, 1.50f, 0.10f, -0.30f, 0.60f,
      // node 2 (has det child 4)
      -0.10f, 0.50f, 0.30f, 1.10f, 1.40f, 0.00f,
      // node 3
      0.50f, 0.40f, 0.30f, 0.20f, 0.10f, 0.00f,
      // node 4
      0.00f, 0.10f, 0.20f, 0.30f, 0.40f, 0.50f,
  };
  const float temp = 0.7f;
  // Intentionally miscalibrated Top-3 draft probabilities at step 0 (overestimates tok 1, underestimates tok 2 & 3!):
  const int32_t sparse_ids[3] = {1, 2, 5};
  const float sparse_probs[3] = {0.62f, 0.13f, 0.25f};

  auto exact_softmax = [&](const float* row) {
    std::vector<double> p(V);
    double mx = -1e30, s = 0.0;
    for (int i = 0; i < V; ++i) mx = std::max(mx, static_cast<double>(row[i]) / temp);
    for (int i = 0; i < V; ++i) { p[i] = std::exp(static_cast<double>(row[i]) / temp - mx); s += p[i]; }
    for (int i = 0; i < V; ++i) p[i] /= s;
    return p;
  };
  const auto p0_true = exact_softmax(logits + 0 * V);
  const auto p2_true = exact_softmax(logits + 2 * V);

  std::mt19937_64 rng(20261219ULL);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int trials = 80000;
  std::vector<int> cnt_step1(V, 0);
  std::vector<int> cnt_after_node2(V, 0);
  int node2_visits = 0;
  std::vector<int32_t> acc;

  for (int t = 0; t < trials; ++t) {
    // Draw primary child token `c1 ~ sparse_probs` just like k_dflash2_selector_parallel!
    double r = u01(rng);
    int32_t c1 = sparse_ids[2];
    if (r < sparse_probs[0]) c1 = sparse_ids[0];
    else if (r < sparse_probs[0] + sparse_probs[1]) c1 = sparse_ids[1];
    tree.tokens[1] = c1;
    // Ensure deterministic backup siblings under root are distinct from sampled `c1`:
    tree.tokens[2] = (c1 != 2) ? 2 : 0;
    tree.tokens[3] = (c1 != 3 && tree.tokens[2] != 3) ? 3 : 4;

    int32_t bonus = -1;
    axd::spec::verify_specinfer_tree_sample(
        tree, logits, V, temp, node_stoch, sparse_ids, sparse_probs, 3, nullptr,
        -1, -1, 10, [](int32_t) { return false; }, rng, acc, bonus);

    const int32_t first_out = (acc.size() >= 2) ? tree.tokens[static_cast<size_t>(acc[1])] : bonus;
    ++cnt_step1[static_cast<size_t>(first_out)];
    if (acc.size() >= 2 && acc[1] == 2) {
      ++node2_visits;
      const int32_t second_out = (acc.size() >= 3) ? tree.tokens[static_cast<size_t>(acc[2])] : bonus;
      ++cnt_after_node2[static_cast<size_t>(second_out)];
    }
  }

  double max_err0 = 0.0, max_err2 = 0.0;
  for (int i = 0; i < V; ++i) {
    max_err0 = std::max(max_err0, std::fabs(static_cast<double>(cnt_step1[i]) / trials - p0_true[i]));
    if (node2_visits > 2000) {
      max_err2 = std::max(max_err2, std::fabs(static_cast<double>(cnt_after_node2[i]) / node2_visits - p2_true[i]));
    }
  }
  AXD_EXPECT(max_err0 < 0.008 && node2_visits > 3000 && max_err2 < 0.015,
             "SpecInfer Multi-Branch Tree Rejection Sampling is strictly lossless (empirical TV -> 0)");
  std::printf(" [PASS] SpecInfer Multi-Branch Tree T=0.7 Unbiasedness (80K trials: max_TV0=%.4f, backup_rescues=%d, max_TV2=%.4f)\n",
              max_err0, node2_visits, max_err2);
}

void test_adaptive_relax_recycling_and_grammar_jump() {
  // 1) AdaptiveRelaxState: warmup -> high-exact bypass -> periodic probe -> drift backoff
  axd::spec::AdaptiveRelaxState ar;
  AXD_EXPECT(ar.effective_relax_r(0.0f, true) == 0.0f, "base_r=0 always returns 0");
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "warmup window 0 returns base_r");
  ar.observe(10, 9, 0, 0.30f);
  ar.observe(10, 9, 0, 0.30f);
  AXD_EXPECT(ar.effective_relax_r(0.30f, true) == 0.0f, "high exact ratio >= 0.76 triggers strict exact bypass");
  for (int w = 0; w < 8; ++w) ar.observe(10, 9, 0, 0.0f);
  AXD_EXPECT(std::fabs(ar.effective_relax_r(0.30f, true) - 0.30f) < 1e-6f, "periodic probe re-engages after 8 bypasses");

  axd::spec::AdaptiveRelaxState ar_drift;
  for (int w = 0; w < 8; ++w) {
    ar_drift.observe(8, (w % 2 == 0) ? 2 : 0, (w % 2 == 0) ? 1 : 0, 0.30f);
  }
  const float r_after_drift = ar_drift.effective_relax_r(0.30f, true);
  AXD_EXPECT(r_after_drift == 0.0f || r_after_drift > 0.30f, "post-relax collapse tightens or bypasses");

  // 2) TokenRecyclingCache: rejected-branch carryover + trigram + adjacency
  auto rc = std::make_unique<axd::spec::TokenRecyclingCache>();
  const int32_t nodes[3] = {10, 20, 30};
  const int32_t parents[3] = {-1, 0, 0};
  const int32_t argmaxes[3] = {20, 40, 50};
  const uint8_t acc_f[3] = {1, 1, 0};  // node 2 (tok 30) was rejected, its target argmax 50 is harvested as carryover!
  rc->record_verified_window(nodes, parents, argmaxes, nullptr, acc_f, 3, 5);
  const auto prop_co = rc->propose_continuation(30, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_co.source == axd::spec::TokenRecyclingCache::kCarryover && prop_co.top1 == 50,
             "TokenRecyclingCache harvests rejected-branch carryover transition");
  const auto prop_tri = rc->propose_continuation(20, 10, 0.0f, -1, 0.45f);
  AXD_EXPECT(prop_tri.source == axd::spec::TokenRecyclingCache::kTrigram && prop_tri.top1 == 40,
             "TokenRecyclingCache recalls verified trigram transition");

  // 3) verify_relaxed_from_topk20: exact priority + relaxed pass + protected/special token guard
  axd::engine::TreeWindow tw;
  tw.tokens = {0, 2, 3};
  tw.parent = {-1, 0, 1};
  axd::engine::Top20Row rows[3];
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 20; ++k) { rows[r].ids[k] = -1; rows[r].vals[k] = -1e38f; }
  }
  // Node 0: argmax=1 (z=10.0), runner-up=2 (z=9.0 -> exp(-1.0)=0.368 >= 0.30 -> relaxed accept!)
  rows[0].ids[0] = 1; rows[0].vals[0] = 10.0f;
  rows[0].ids[1] = 2; rows[0].vals[1] = 9.0f;
  // Node 1: argmax=7 (EOS/protected! z=10.0), runner-up=3 (z=9.9) -> MUST NOT override protected argmax!
  rows[1].ids[0] = 7; rows[1].vals[0] = 10.0f;
  rows[1].ids[1] = 3; rows[1].vals[1] = 9.9f;
  rows[2].ids[0] = 4; rows[2].vals[0] = 10.0f;

  std::vector<int32_t> acc_nodes;
  int32_t bonus = -1;
  const int rel_n = axd::spec::verify_relaxed_from_topk20(
      tw, rows, 0.30, 8,
      [](int32_t t) { return t == 7; },
      [](int32_t t) { return t == 7; },
      acc_nodes, bonus);
  AXD_EXPECT(rel_n == 1 && acc_nodes.size() == 2 && acc_nodes[1] == 1 && bonus == 7,
             "verify_relaxed_from_topk20 accepts node 1 via R=0.30 and refuses to override protected EOS argmax 7");

  // 4) JsonSchemaGrammar::forced_tokens (Lossless Grammar Jump-Forward)
  axd::tok::VocabConfig v;
  v.model = "gpt2";
  v.tokens = {"<eos>", "{", "}", "\"", ":", "name", "\"name\":", "true", "tr", "ue", "x"};
  v.scores.assign(v.tokens.size(), -1.0f);
  v.types = {3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  v.eos_id = 0;
  axd::tok::Tokenizer tok(v);
  auto trie = axd::spec::VocabByteTrie::build(tok);
  const std::string schema = R"({"type":"object","properties":{"name":{"type":"boolean"}},"required":["name"],"additionalProperties":false})";
  axd::spec::JsonSchemaGrammar g(schema, trie, {0});
  auto st = g.start_state();
  st = g.advance(st, 1);  // '{'
  const auto jf = g.forced_tokens(st, 4);
  AXD_EXPECT(!jf.empty() && jf[0] == 6, "forced_tokens jumps mandatory literal '\"name\":' in 1 token");

  // 5) ProseState: Korean markdown prose stays prose()==true while Korean JSON is prose()==false!
  axd::tok::VocabConfig kv;
  kv.model = "spm";
  kv.tokens = {"<eos>", "해시", "맵은", "키를", "값에", "연결하는", "자료구조", "입니다.", "\n\n", "###", ":", "`", "{", "}", "\""};
  kv.scores.assign(kv.tokens.size(), -1.0f);
  kv.types.assign(kv.tokens.size(), 1);
  kv.types[0] = 3;
  axd::tok::Tokenizer ktok(kv);
  auto ptab = axd::spec::ProseTable::from_tokenizer(ktok);
  axd::spec::ProseState ps_ko(ptab);
  // Push 20 tokens of Korean markdown prose including headings, paragraph breaks, and colon:
  for (int i = 0; i < 3; ++i) {
    ps_ko.push(1); ps_ko.push(2); ps_ko.push(3); ps_ko.push(4); ps_ko.push(5); ps_ko.push(6); ps_ko.push(7);
  }
  ps_ko.push(8); ps_ko.push(9); ps_ko.push(10); ps_ko.push(8);
  AXD_EXPECT(ps_ko.prose(), "ProseState recognizes Korean markdown prose with Hangul wcwidth=2 weighting");
  axd::spec::ProseState ps_json(ptab);
  ps_json.push(12); ps_json.push(14); ps_json.push(1); ps_json.push(14); ps_json.push(10);
  AXD_EXPECT(!ps_json.prose(), "ProseState rejects Korean JSON immediately via brace_depth");

  std::printf(" [PASS] AdaptiveRelaxState + TokenRecyclingCache + Top20 verify_relaxed + Grammar Jump-Forward + KO ProseState\n");
}
#endif

void test_vision_preprocessing_and_geometry() {
  // 1) smart_resize_muse aspect-preserving grid under token cap
  const auto [rh1, rw1] = axd::vision::smart_resize_muse(480, 640, 28, 4096);
  AXD_EXPECT((rh1 % 28) == 0 && (rw1 % 28) == 0, "smart_resize outputs multiples of patch*merge (28)");
  AXD_EXPECT((rh1 / 28) * (rw1 / 28) <= 4096, "smart_resize respects max_image_tokens");
  AXD_EXPECT(std::abs(static_cast<double>(rh1) / rw1 - 480.0 / 640.0) < 0.06, "smart_resize preserves 4:3 aspect ratio");

  const auto [rh2, rw2] = axd::vision::smart_resize_muse(4000, 4000, 28, 4096);
  AXD_EXPECT(rh2 == 1792 && rw2 == 1792, "smart_resize caps 4000x4000 to 64x64 merged tokens (1792x1792)");

  // 2) base64 decode
  const auto dec = axd::vision::base64_decode("SGVsbG8h");
  AXD_EXPECT(dec.size() == 6 && std::memcmp(dec.data(), "Hello!", 6) == 0, "base64_decode decodes ASCII cleanly");

  // 3) preprocess_muse_image (T, C, P, P) temporal duplication & [-1, 1] normalization
  axd::vision::RgbImage img;
  img.width = 56;
  img.height = 28;
  img.rgb.resize(static_cast<size_t>(img.width * img.height * 3));
  for (int y = 0; y < img.height; ++y) {
    for (int x = 0; x < img.width; ++x) {
      const size_t i = static_cast<size_t>(y * img.width + x) * 3u;
      img.rgb[i + 0] = 255;  // R -> +1.0
      img.rgb[i + 1] = 0;    // G -> -1.0
      img.rgb[i + 2] = 128;  // B -> ~0.00392
    }
  }
  const auto prep = axd::vision::preprocess_muse_image(img, 14, 2, 2, 4096);
  AXD_EXPECT(prep.grid_h == 2 && prep.grid_w == 4 && prep.num_patches == 8 && prep.num_merged_tokens == 2,
             "preprocess_muse_image computes exact non-square patch/merged grid");
  AXD_EXPECT(prep.patch_dim == 1176 && prep.pixel_values.size() == 8u * 1176u, "patch_dim == 1176");
  // Verify (t=0, c=0) == +1.0, (t=0, c=1) == -1.0, and t=1 duplicates t=0 identically:
  AXD_EXPECT(std::abs(prep.pixel_values[0] - 1.0f) < 1e-4f, "patch (t=0, c=0) R=+1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[196] - (-1.0f)) < 1e-4f, "patch (t=0, c=1) G=-1.0");
  AXD_EXPECT(std::abs(prep.pixel_values[588 + 0] - 1.0f) < 1e-4f && std::abs(prep.pixel_values[588 + 196] - (-1.0f)) < 1e-4f,
             "patch layout is (T, C, P, P) with temporal duplication");

  // 4) Non-square multi-window geometry (grid_h=34, grid_w=66 -> 2x3 = 6 windows)
  const auto geo = axd::vision::build_muse_vision_geometry(34, 66, 32, 14, 2, 96, 10000.0f);
  const int N = 34 * 66;
  AXD_EXPECT(geo.num_patches == N && geo.num_merged_tokens == N / 4, "geometry counts match");
  AXD_EXPECT(geo.cu_window_seqlens.size() == 7 && geo.cu_window_seqlens.back() == N,
             "34x66 grid splits into 2x3=6 windows covering all N patches");
  bool inv_ok = true;
  for (int i = 0; i < N; ++i) {
    if (geo.reverse_window_index[static_cast<size_t>(geo.window_index[static_cast<size_t>(i)])] != i) {
      inv_ok = false;
      break;
    }
  }
  AXD_EXPECT(inv_ok, "reverse_window_index is exact inverse of window_index");
  // Verify 2D Axial RoPE recomposition symmetry: cos[0..47] == cos[48..95] and sin[0..47] == sin[48..95]
  bool rope_ok = true;
  for (int d = 0; d < 48; ++d) {
    if (std::abs(geo.rope_cos[static_cast<size_t>(d)] - geo.rope_cos[static_cast<size_t>(48 + d)]) > 1e-6f ||
        std::abs(geo.rope_sin[static_cast<size_t>(d)] - geo.rope_sin[static_cast<size_t>(48 + d)]) > 1e-6f) {
      rope_ok = false;
      break;
    }
  }
  AXD_EXPECT(rope_ok, "2D axial RoPE halves are identical for rotate_half");

  // 5) Sentinel-safe Muse chat template preserves real image placeholder while escaping user '<|'
  axd::server::ChatMessage vm_msg;
  vm_msg.role = "user";
  vm_msg.content = std::string(axd::server::kImagePlaceholderSentinel) + "What is <|patch|> in this photo?";
  vm_msg.images = {"a.png"};
  std::vector<axd::server::ChatMessage> vm = {vm_msg};
  const std::string fmt = axd::server::format_chat_messages(axd::model::Family::MuseGlimmer, vm, false, "none");
  AXD_EXPECT(fmt.find("<|message|><|patch|>What is < |patch|> in this photo?") != std::string::npos,
             "Real image sentinel emits <|patch|> while user-typed <|patch|> is safely escaped");
  std::printf(" [PASS] Vision Image Preprocessing, Lanczos-3, Non-Square Window/RoPE Geometry & Sentinel Safety\n");
}

void test_dflash_shared_act_state() {
  using namespace axd::spec;
  const uint32_t t_fitq = static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
  const uint32_t t_vtq = static_cast<uint32_t>(vx::GgmlType::VTQ_T3);
  const uint32_t t_f16 = static_cast<uint32_t>(vx::GgmlType::F16);

  DFlashSharedActState st;
  // 1) FITQ -> FITQ with WMMA reuses FitqRot128 without redundant quantization
  const auto p1 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(p1.run_quant_act && !p1.quant_vtq_r64 && st.f16 == DFlashActF16Kind::FitqRot128,
             "FITQ WMMA prepares FitqRot128");
  const auto p2 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(!p2.run_quant_act && !p2.run_cast_raw_f16, "Second FITQ WMMA reuses FitqRot128");
  // 2) Switching to VTQ triggers VtqRot64 conversion, and F16 triggers RawF16 cast
  const auto p3 = plan_dflash_shared_act(t_vtq, true, true, true, st);
  AXD_EXPECT(p3.run_quant_act && p3.quant_vtq_r64 && st.f16 == DFlashActF16Kind::VtqRot64,
             "VTQ switches shared buffer to VtqRot64");
  const auto p4 = plan_dflash_shared_act(t_f16, true, true, true, st);
  AXD_EXPECT(p4.run_cast_raw_f16 && st.f16 == DFlashActF16Kind::RawF16,
             "F16 switches shared buffer to RawF16");
  // 3) Returning to FITQ after F16 re-converts rather than reading stale RawF16!
  const auto p5 = plan_dflash_shared_act(t_fitq, true, true, true, st);
  AXD_EXPECT(p5.run_quant_act && st.f16 == DFlashActF16Kind::FitqRot128,
             "FITQ after F16 refreshes FitqRot128 cleanly");
  // 4) Ada sm_89 mixed transitions: AdaPair VTQ -> legacy QP M=1 -> NVFP4 -> legacy QP M=1 -> legacy QP M=16 -> AdaPair
  const uint32_t t_nvfp4 = static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4);
  DFlashSharedActState st_ada;
  const auto a1 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/true, /*M=*/16);
  AXD_EXPECT(a1.run_quant_act && a1.quant_vtq_r64 && a1.quant_allow_adapair &&
                 st_ada.xq == DFlashActXqKind::VtqAdaPair && st_ada.f16 == DFlashActF16Kind::None,
             "AdaPair VTQ populates VtqAdaPair in d_xq");
  const auto a2 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/1);
  AXD_EXPECT(a2.run_quant_act && a2.quant_vtq_r64 && !a2.quant_allow_adapair &&
                 st_ada.f16 == DFlashActF16Kind::VtqRot64,
             "Legacy QP M=1 after AdaPair prepares VtqRot64");
  const auto a3 = plan_dflash_shared_act(t_nvfp4, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/1);
  AXD_EXPECT(a3.run_cast_raw_f16 && st_ada.f16 == DFlashActF16Kind::RawF16,
             "NVFP4 marks shared FP16 buffer RawF16");
  const auto a4 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/1);
  AXD_EXPECT(a4.run_quant_act && a4.quant_vtq_r64 && st_ada.f16 == DFlashActF16Kind::VtqRot64,
             "Legacy QP M=1 after NVFP4 refreshes VtqRot64 instead of consuming stale RawF16");
  const auto a5 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/false, /*M=*/16);
  AXD_EXPECT(a5.run_quant_act && !a5.quant_allow_adapair && st_ada.xq == DFlashActXqKind::VtqQp,
             "Legacy QP M=16 refreshes d_xq from VtqAdaPair to VtqQp");
  const auto a6 = plan_dflash_shared_act(t_vtq, true, false, true, st_ada, /*allow_adapair=*/true, /*M=*/16);
  AXD_EXPECT(a6.run_quant_act && a6.quant_allow_adapair && st_ada.xq == DFlashActXqKind::VtqAdaPair,
             "Switching back to AdaPair refreshes d_xq from VtqQp to VtqAdaPair");
  std::printf(" [PASS] DFlash Mixed-Precision Shared Activation State Machine (FITQ/VTQ/AdaPair/NVFP4/F16)\n");
}

void test_v051_planner_wddm_and_ampere() {
  const auto muse_fitq = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::FITQ_T4));
  const auto muse_vtq = axd::model::make_preset_spec(
      "muse-glimmer-30b",
      static_cast<uint32_t>(vx::GgmlType::VTQ_T4),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T3P5),
      static_cast<uint32_t>(vx::GgmlType::VTQ_T4));

  // 1) WDDM single-deduction check on RTX 3060 12GB and RTX 3090 24GB
  auto hw_3060 = axd::plan::make_preset_card("rtx3060-12g");
  hw_3060.is_wddm = true;
  auto hw_3090 = axd::plan::make_preset_card("rtx3090-24g");
  hw_3090.is_wddm = true;

  axd::plan::PlanOptions po;
  po.max_context = 32768;
  po.spec_window_m = 16;
  po.drafter_vram_bytes = 1459ull * 1024 * 1024;  // 5L SWA fixed DFlash-2 reserve
  const auto sp3090 = axd::plan::build_split_plan(muse_fitq, hw_3090, po);
  AXD_EXPECT(sp3090.usable_vram_budget == hw_3090.vram_free_bytes - po.wddm_margin_bytes,
             "WDDM usable_vram_budget applies a single margin deduction (no double-deduction)");
  AXD_EXPECT(sp3090.ffn_vram_ratio == 1.0 && sp3090.host_pinned_dma_bytes == 0 && sp3090.host_avx2_ram_bytes == 0,
             "RTX 3090 24GB WDDM + Muse-30B FITQ + DFlash-2 + 32K KV stays 100% Full-VRAM");

  // 2) Vision VRAM reservation directly increases workspace_vram_bytes by exact vision_vram_bytes
  axd::plan::PlanOptions po_vis = po;
  po_vis.drafter_vram_bytes = 0;
  po_vis.spec_window_m = 1;
  const auto sp_base = axd::plan::build_split_plan(muse_fitq, hw_3090, po_vis);
  po_vis.vision_vram_bytes = 1200ull * 1024 * 1024;
  const auto sp_vis = axd::plan::build_split_plan(muse_fitq, hw_3090, po_vis);
  AXD_EXPECT(sp_vis.workspace_vram_bytes == sp_base.workspace_vram_bytes + po_vis.vision_vram_bytes &&
                 sp_vis.total_vram_used_bytes <= sp_vis.usable_vram_budget,
             "vision_vram_bytes increases workspace_vram_bytes by exact reserve inside WDDM budget");

  // 3) Non-FITQ (VTQ) offloaded model must NEVER allocate CPU AVX2 offload or GeGLU router
  axd::plan::PlanOptions po_spill;
  po_spill.max_context = 32768;
  po_spill.spec_window_m = 16;
  po_spill.drafter_vram_bytes = 1459ull * 1024 * 1024;
  po_spill.cpu_geglu_skip_ratio = 0.60;
  const auto sp_vtq_spill = axd::plan::build_split_plan(muse_vtq, hw_3060, po_spill);
  AXD_EXPECT(sp_vtq_spill.host_avx2_ram_bytes == 0 && sp_vtq_spill.vram_cpu_gate_router_bytes == 0,
             "Non-FITQ spill disables scalar CPU AVX2 offload & GeGLU gate router, routing offload to PCIe DMA only");
  AXD_EXPECT(sp_vtq_spill.host_pinned_dma_bytes > 0, "Non-FITQ spill routes overflow FFN slices to PCIe DMA");

  // 4) Non-multiple-of-128 n_ff is handled cleanly via atomic unsplit placement (never silently mis-slicing)
  auto bad_spec = muse_fitq;
  bad_spec.layers[0].n_ff = 1000;
  const auto pl_odd_nff = axd::plan::build_split_plan(bad_spec, hw_3090, po);
  const auto& lp0 = pl_odd_nff.layers[0];
  const int nz_parts = (lp0.vram_neurons() > 0 ? 1 : 0) + (lp0.dma_neurons() > 0 ? 1 : 0) + (lp0.cpu_neurons() > 0 ? 1 : 0);
  AXD_EXPECT(pl_odd_nff.layers.size() == bad_spec.layers.size() &&
                 lp0.vram_neurons_override >= 0 && nz_parts == 1 &&
                 (lp0.vram_neurons() + lp0.dma_neurons() + lp0.cpu_neurons()) == 1000,
             "build_split_plan handles non-128 n_ff atomically without mis-slicing");

  std::printf(" [PASS] v0.5.1 WDDM Single-Deduction Planner, Vision Reserve, Non-FITQ Spill & Alignment Guard\n");
}

void test_v051_muse_tool_calling_and_multiseq_parser() {
  // 1) Official Muse-Glimmer 1.5 chat template with tools, tool_choice, assistant tool_calls, and role="tool"
  axd::server::ToolDef weather_tool;
  weather_tool.name = "get_weather";
  weather_tool.description = "Get current weather for a city";
  weather_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "days": {"type": "integer"},
      "precise": {"type": "boolean"},
      "ratio": {"type": "number"},
      "zip_code": {"type": "string"},
      "tags": {"type": "array", "items": {"type": "string"}},
      "meta": {"type": "object"},
      "note": {"type": "null"}
    },
    "required": ["city"]
  })JSON");

  axd::server::ToolDef time_tool;
  time_tool.name = "get_time";
  time_tool.description = "Get current time in timezone";
  time_tool.parameters = axd::server::JsonValue::parse(R"JSON({
    "type": "object",
    "properties": {"tz": {"type": "string"}},
    "required": ["tz"]
  })JSON");

  axd::server::ChatMessage u1;
  u1.role = "user";
  u1.content = "What is the weather in Seoul?";

  axd::server::ChatFormatOptions opts;
  opts.enable_thinking = false;
  opts.reasoning_effort = "none";
  opts.tools = {weather_tool, time_tool};
  opts.tool_choice = axd::server::ToolChoiceMode::Auto;

  axd::server::MuseInitialChannel init_ch = axd::server::MuseInitialChannel::User;
  const std::string p_auto = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts, &init_ch);
  AXD_EXPECT(p_auto.find("get_weather") != std::string::npos &&
                 p_auto.find("<atem:function_calls>") != std::string::npos,
             "Muse tool prompt injects tool declarations and official <atem:function_calls> format");
  AXD_EXPECT(p_auto.ends_with("<|start|>assistant") && init_ch == axd::server::MuseInitialChannel::Header,
             "Muse tool prompt ends with <|start|>assistant (NEVER to=user) and sets MuseInitialChannel::Header");

  auto opts_named = opts;
  opts_named.tool_choice = axd::server::ToolChoiceMode::Named;
  opts_named.forced_tool_name = "get_weather";
  const std::string p_named = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1}, opts_named, &init_ch);
  AXD_EXPECT(p_named.ends_with("<|start|>assistant to=get_weather<|message|>") &&
                 init_ch == axd::server::MuseInitialChannel::Tool,
             "Named tool_choice forces <|start|>assistant to=get_weather<|message|> and MuseInitialChannel::Tool");

  axd::server::ChatMessage a1;
  a1.role = "assistant";
  a1.reasoning_content = "I should query Seoul weather.";
  a1.tool_calls = {{"call_1", "get_weather", R"({"city":"Seoul","days":3})"}};

  axd::server::ChatMessage t1;
  t1.role = "tool";
  t1.tool_call_id = "call_1";
  t1.content = R"({"temp_c": 22, "condition": "sunny"})";

  const std::string p_rt = axd::server::format_chat_messages(
      axd::model::Family::MuseGlimmer, {u1, a1, t1}, opts, &init_ch);
  AXD_EXPECT(p_rt.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">") != std::string::npos,
             "Assistant tool_calls serialize to official <|start|>assistant to=<name><|message|><atem:function_calls>\\n<atem:invoke>");
  AXD_EXPECT(p_rt.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n{\"temp_c\": 22, \"condition\": \"sunny\"}\n</tool_output><|eot|>") != std::string::npos,
             "role=tool resolves tool name via tool_call_id and formats per official chat_template.jinja");

  // 2) parse_atem_function_calls
  const std::string atem_xml =
      "<atem:function_calls>"
      "<atem:invoke name=\"get_weather\">"
      "<atem:parameter name=\"city\">Seoul\n  Line 2</atem:parameter>"
      "<atem:parameter name=\"days\">3</atem:parameter>"
      "<atem:parameter name=\"precise\">true</atem:parameter>"
      "<atem:parameter name=\"ratio\">0.75</atem:parameter>"
      "<atem:parameter name=\"zip_code\">01234</atem:parameter>"
      "<atem:parameter name=\"tags\">[\"korea\", \"capital\"]</atem:parameter>"
      "<atem:parameter name=\"meta\">{\"unit\":\"C\"}</atem:parameter>"
      "<atem:parameter name=\"note\">null</atem:parameter>"
      "</atem:invoke>"
      "</atem:function_calls>";
  const auto parsed_calls = axd::server::parse_atem_function_calls(atem_xml, {weather_tool});
  AXD_EXPECT(parsed_calls.size() == 1 && parsed_calls[0].name == "get_weather", "Parsed 1 ATEM tool call");
  if (!parsed_calls.empty()) {
    const auto args = axd::server::JsonValue::parse(parsed_calls[0].arguments);
    AXD_EXPECT(args.find("city")->as_string() == "Seoul\n  Line 2", "Multiline string preserves internal newlines/whitespace");
    AXD_EXPECT(args.find("days")->is_number() && args.find("days")->as_int64() == 3, "Integer schema parameter coerced to JSON number");
    AXD_EXPECT(args.find("precise")->is_bool() && args.find("precise")->as_bool() == true, "Boolean schema parameter coerced to JSON bool");
    AXD_EXPECT(args.find("ratio")->is_number() && std::fabs(args.find("ratio")->as_double() - 0.75) < 1e-6, "Number schema parameter coerced");
    AXD_EXPECT(args.find("zip_code")->is_string() && args.find("zip_code")->as_string() == "01234", "Leading-zero string preserved as string");
    AXD_EXPECT(args.find("tags")->is_array() && args.find("tags")->arr.size() == 2, "Array schema parameter parsed as JSON array");
    AXD_EXPECT(args.find("meta")->is_object() && args.find("meta")->find("unit")->as_string() == "C", "Object schema parameter parsed as JSON object");
    AXD_EXPECT(args.find("note")->is_null(), "Null schema parameter coerced to JSON null");
  }
  const auto ent_calls = axd::server::parse_atem_function_calls(
      "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"a&amp;b\">A & B <1></atem:parameter></atem:invoke></atem:function_calls>",
      {weather_tool});
  AXD_EXPECT(ent_calls.size() == 1 &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b") != nullptr &&
                 axd::server::JsonValue::parse(ent_calls[0].arguments).find("a&b")->as_string() == "A & B <1>",
             "ATEM XML attribute entity unescaping & raw parameter body preservation work");
  const auto raw_json_calls = axd::server::parse_atem_function_calls(R"({"city":"Busan","days":2})", {weather_tool}, "get_weather");
  AXD_EXPECT(raw_json_calls.size() == 1 && raw_json_calls[0].name == "get_weather" &&
                 axd::server::JsonValue::parse(raw_json_calls[0].arguments).find("city")->as_string() == "Busan",
             "Raw JSON fallback inside to=<tool> produces valid ToolCall");

  // 3) Multi-segment MuseOutputStreamParser
  axd::tok::VocabConfig vc;
  vc.model = "gpt2";
  vc.tokens = {
      "<|end_of_text|>", "<|start|>", "<|eom|>", "<|message|>",
      "assistant", " to=self", " to=user", " to=commentary", " to=get_weather", " to=get_time",
      "Thought1", "Thought2", "FinalAnswer", "PlanNote",
      "<atem:function_calls>", "<atem:invoke name=\"get_weather\">",
      "<atem:parameter name=\"city\">Seoul</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
      "<atem:invoke name=\"get_time\">", "<atem:parameter name=\"tz\">Asia/Seoul</atem:parameter>",
      "Hello ", " done."
  };
  vc.types.assign(vc.tokens.size(), 1);
  vc.types[0] = 3; vc.types[1] = 3; vc.types[2] = 3; vc.types[3] = 3;
  vc.bos_id = -1;
  vc.eos_id = 0;
  vc.add_bos = false;
  axd::tok::Tokenizer tok(vc);
  const int32_t id_start = 1, id_eom = 2, id_msg = 3;

  // Case A: Multi-segment to=self -> to=self -> to=user -> unexpected to=self -> to=user
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Self, "", {weather_tool, time_tool}, false);
    const std::vector<int32_t> seq = {
        10,
        id_eom, id_start, 4, 5, id_msg, 11,
        id_eom, id_start, 4, 6, id_msg, 12,
        id_eom, id_start, 4, 5, id_msg, 10,
        id_eom, id_start, 4, 6, id_msg, 22
    };
    std::string all_r, all_c;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("Thought2") != std::string::npos,
               "Multi-segment parser captures all to=self reasoning segments");
    AXD_EXPECT(all_c.find("Thought1") == std::string::npos && all_c.find("Thought2") == std::string::npos &&
                   all_c.find("to=self") == std::string::npos && all_c.find("FinalAnswer") != std::string::npos &&
                   all_c.find(" done.") != std::string::npos,
               "ZERO reasoning or header tokens leak into content across multi-segment to=self/to=user transitions");
  }

  // Case B: Header -> to=self -> to=commentary -> parallel to=get_weather + to=get_time
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool, time_tool}, true);
    const std::vector<int32_t> seq = {
        5, id_msg, 10,
        id_eom, id_start, 4, 7, id_msg, 13,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,
        id_eom, id_start, 4, 9, id_msg, 14, 19, 20, 17, 18
    };
    std::string all_r, all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_r += ch.reasoning_delta;
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_r += fin.reasoning_delta;
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_r.find("Thought1") != std::string::npos && all_r.find("PlanNote") == std::string::npos,
               "Only private to=self routes to reasoning_delta (not user-visible to=commentary)");
    AXD_EXPECT(all_c.find("PlanNote") != std::string::npos && all_c.find("Thought1") == std::string::npos &&
                   all_c.find("<atem:") == std::string::npos,
               "User-visible to=commentary routes to content_delta with ZERO private reasoning or ATEM XML leak");
    AXD_EXPECT(all_tc.size() == 2 && all_tc[0].name == "get_weather" && all_tc[1].name == "get_time",
               "Parallel tool calls across separate <|eom|><|start|> segments parsed into 2 ToolCalls");
  }

  // Case C: Inline <atem:function_calls> inside to=user
  {
    axd::server::MuseOutputStreamParser parser(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::User, "", {weather_tool}, true);
    const std::vector<int32_t> seq = {21, 14, 15, 16, 17, 18, 22};
    std::string all_c;
    std::vector<axd::server::ToolCall> all_tc;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      parser.push_token(id, ch);
      all_c += ch.content_delta;
      all_tc.insert(all_tc.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    parser.finish(fin);
    all_c += fin.content_delta;
    all_tc.insert(all_tc.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(all_tc.size() == 1 && all_tc[0].name == "get_weather", "Inline <atem:function_calls> inside to=user parsed into ToolCall");
    AXD_EXPECT(all_c.find("<atem:") == std::string::npos && all_c.find("Hello ") != std::string::npos,
               "Inline <atem:function_calls> held back cleanly without leaking XML into content");
  }

  // Case D: tool_choice enforcement (Mode::Discard when disabled, Named forced tool, parallel_tool_calls=false)
  {
    axd::server::MuseOutputStreamParser p_disabled(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "", {weather_tool}, false);
    const std::vector<int32_t> seq = {8, id_msg, 14, 15, 16, 17, 18};
    std::string r, c;
    std::vector<axd::server::ToolCall> tcs;
    for (int32_t id : seq) {
      axd::server::MuseParsedChunk ch;
      p_disabled.push_token(id, ch);
      r += ch.reasoning_delta;
      c += ch.content_delta;
      tcs.insert(tcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin;
    p_disabled.finish(fin);
    r += fin.reasoning_delta;
    c += fin.content_delta;
    tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
    AXD_EXPECT(tcs.empty() && c.empty() && r.empty(),
               "tools_enabled=false discards to=<tool> segments (empty tool_calls, content, AND reasoning_content)");

    axd::server::MuseOutputStreamParser parser_named(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Header, "",
        {weather_tool, time_tool}, true, axd::server::ToolChoiceMode::Named, "get_weather", false);
    const std::vector<int32_t> seq2 = {
        9, id_msg, 14, 19, 20, 17, 18,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18,
        id_eom, id_start, 4, 8, id_msg, 14, 15, 16, 17, 18
    };
    std::vector<axd::server::ToolCall> tcs2;
    for (int32_t id : seq2) {
      axd::server::MuseParsedChunk ch;
      parser_named.push_token(id, ch);
      tcs2.insert(tcs2.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin2;
    parser_named.finish(fin2);
    tcs2.insert(tcs2.end(), fin2.tool_calls.begin(), fin2.tool_calls.end());
    AXD_EXPECT(tcs2.size() == 1 && tcs2[0].name == "get_weather",
               "Named tool_choice + parallel_tool_calls=false enforces exact tool name and single-call cap");
  }

  // Case E: Truncated ATEM call must NEVER fabricate a completed ToolCall
  {
    const auto trunc1 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seo", {weather_tool});
    AXD_EXPECT(trunc1.empty(), "Truncated <atem:parameter> without closing tag yields 0 ToolCalls");
    const auto trunc2 = axd::server::parse_atem_function_calls(
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Seoul</atem:parameter>", {weather_tool});
    AXD_EXPECT(trunc2.empty(), "Truncated <atem:invoke> without </atem:invoke> yields 0 ToolCalls");

    axd::server::MuseOutputStreamParser p_trunc(
        tok, id_start, id_eom, id_msg, axd::server::MuseInitialChannel::Tool, "get_weather", {weather_tool}, true);
    const std::vector<int32_t> seq_t = {14, 15, 16};
    std::vector<axd::server::ToolCall> tcs_t;
    for (int32_t id : seq_t) {
      axd::server::MuseParsedChunk ch;
      p_trunc.push_token(id, ch);
      tcs_t.insert(tcs_t.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
    axd::server::MuseParsedChunk fin_t;
    p_trunc.finish(fin_t);
    tcs_t.insert(tcs_t.end(), fin_t.tool_calls.begin(), fin_t.tool_calls.end());
    AXD_EXPECT(tcs_t.empty(), "MuseOutputStreamParser::finish() discards truncated BodyTool invocation");
  }

  std::printf(" [PASS] v0.5.1 Muse-Glimmer 1.5 Tool Calling (ATEM XML, Coercion, Parallel, ToolChoice, Truncation) & 0%%-Leak Parser\n");
}

void test_v051_quant_and_ref_regression() {
  // 1) quantize_row_q8_0 uses FP16-rounded scale (tight reconstruction error)
  {
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> src(64), dst(64);
    for (float& v : src) v = nd(rng);
    std::vector<uint8_t> q8(vx::quant::row_bytes(static_cast<uint32_t>(vx::GgmlType::Q8_0), 64));
    vx::quant::quantize_row_q8_0(src.data(), 64, q8.data());
    vx::quant::dequant_row(static_cast<uint32_t>(vx::GgmlType::Q8_0), q8.data(), 64, dst.data());
    float max_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(src[i] - dst[i]));
    AXD_EXPECT(max_err < 0.05f, "quantize_row_q8_0 FP16-scale roundtrip error is tight");
  }

  // 2) VTQ canonical <-> Quadpair Super-Tile pack/unpack bit-exactness (with non-mult-8 tail) + dequant finiteness
  {
    std::mt19937 rng(7070);
    const int K = 256, nb = K / 128, M = 11;
    for (int vt : {vx::quant::vtq::kVTQ_T2, vx::quant::vtq::kVTQ_T2P5, vx::quant::vtq::kVTQ_T3,
                   vx::quant::vtq::kVTQ_T3P5, vx::quant::vtq::kVTQ_T4, vx::quant::vtq::kVTQ_T5}) {
      const size_t rb = vx::quant::row_bytes(static_cast<uint32_t>(vt), K);
      std::vector<uint8_t> src(static_cast<size_t>(M) * rb);
      for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(rng() & 0xFFu);
      const int bb = vx::quant::vtq::block_bytes(vt);
      for (int r = 0; r < M; ++r) {
        for (int b = 0; b < nb; ++b) {
          src[r * rb + b * bb + 0] = 0x00u;
          src[r * rb + b * bb + 1] = 0x38u;
        }
      }
      std::vector<uint8_t> qp(src.size()), row_out(rb);
      vx::quant::vtq::pack_vtq_matrix_qp(vt, src.data(), static_cast<int64_t>(rb), qp.data(), M, nb);
      bool exact = true;
      for (int r = 0; r < M; ++r) {
        vx::quant::vtq::unpack_vtq_row_qp(vt, qp.data(), M, nb, r, row_out.data());
        if (std::memcmp(row_out.data(), src.data() + r * rb, rb) != 0) exact = false;
      }
      AXD_EXPECT(exact, "VTQ pack_vtq_matrix_qp + unpack_vtq_row_qp is bit-exact across all 6 tiers + tail");
      std::vector<float> dq(K);
      vx::quant::dequant_row(static_cast<uint32_t>(vt), src.data(), K, dq.data());
      bool all_fin = true;
      for (float v : dq) if (!std::isfinite(v)) all_fin = false;
      AXD_EXPECT(all_fin, "VTQ dequant_row produces 100% finite outputs");
    }
  }

  // 3) FITQ_T2 / FITQ_T3 CPU AVX2 kSafeFastU8 (int16 overflow regression test!)
  {
    const int H = 256, N_CPU = 128;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> fg(H * N_CPU), fu(H * N_CPU), fd(N_CPU * H), x(H);
    for (float& v : fg) v = nd(rng);
    for (float& v : fu) v = nd(rng);
    for (float& v : fd) v = nd(rng);
    for (int i = 0; i < H; ++i) x[i] = (i & 1) ? 4.0f : -4.0f;

    for (uint32_t tp : {static_cast<uint32_t>(vx::GgmlType::FITQ_T2), static_cast<uint32_t>(vx::GgmlType::FITQ_T3)}) {
      const size_t rb_gu = vx::quant::row_bytes(tp, H);
      const size_t rb_dn = vx::quant::row_bytes(tp, N_CPU);
      std::vector<uint8_t> qg(N_CPU * rb_gu), qu(N_CPU * rb_gu), qd(H * rb_dn);
      for (int r = 0; r < N_CPU; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fg.data() + r * H, H, qg.data() + r * rb_gu);
        vx::quant::encode_fitq128_host_test(tp, fu.data() + r * H, H, qu.data() + r * rb_gu);
      }
      for (int r = 0; r < H; ++r) {
        vx::quant::encode_fitq128_host_test(tp, fd.data() + r * N_CPU, N_CPU, qd.data() + r * rb_dn);
      }
      axd::kern::cpu::CpuFfnSlice sl{};
      sl.type = tp;
      sl.n_embd = H;
      sl.n_cpu = N_CPU;
      sl.rb_gu = rb_gu;
      sl.rb_down = rb_dn;
      sl.gate = qg.data();
      sl.up = qu.data();
      sl.down = qd.data();
      std::vector<float> y_fast(H, 0.0f), y_fp32(H, 0.0f);
      axd::kern::cpu::CpuFfnPool pool_fast(2, {}, false);
      axd::kern::cpu::CpuFfnPool pool_fp32(2, {}, true);
      pool_fast.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fast.data(), H);
      pool_fp32.compute_sync(axd::model::ActKind::SwiGLU, sl, x.data(), H, 1, y_fp32.data(), H);
      double sig = 0.0, err = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = static_cast<double>(y_fast[i]) - y_fp32[i];
        sig += static_cast<double>(y_fp32[i]) * y_fp32[i];
        err += d * d;
      }
      const double rel = std::sqrt(err / std::max(sig, 1e-12));
      AXD_EXPECT(rel < 0.03, "FITQ_T2/T3 AVX2 kSafeFastU8 matches exact FP32 with zero int16 saturation overflow");
    }
  }

  // 4) Synthetic Gemma4 reference model + GoldenCpuReference finite logits
  {
    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
    axd::ref::GoldenCpuReference ref(syn, 32, true);
    std::vector<float> logits(64, 0.0f);
    ref.forward_token(1, logits.data());
    bool all_fin = true;
    for (float v : logits) if (!std::isfinite(v)) all_fin = false;
    AXD_EXPECT(all_fin, "GoldenCpuReference INT8 KV forward_token produces finite logits");
  }

  std::printf(" [PASS] v0.5.1 Q8_0 FP16-Scale, VTQ-QP 6-Tier, FITQ AVX2 kSafeFastU8 & GoldenCpuRef\n");
}

void test_v051_tokenizer_and_json_schema_regression() {
  // 1) Tokenizer regressions
  {
    axd::tok::VocabConfig vc;
    vc.model = "gpt2";
    vc.tokens = {"<|eos|>", "<|unk|>", "<|unused|>", "<0x00>", "a", "b", "ab", "aa",
                 "\xC4\xA0", "0", "1"};
    vc.types = {axd::tok::kTokControl, axd::tok::kTokUnknown, axd::tok::kTokUnused, axd::tok::kTokNormal,
                1, 1, 1, 1, 1, 1, 1};
    vc.merges = {"a a", "a b"};
    vc.bos_id = -1;
    vc.eos_id = 0;
    vc.add_bos = false;
    axd::tok::Tokenizer tok(vc);
    AXD_EXPECT(tok.find_token_id("<|eos|>") == 0 && tok.find_token_id("missing_tok") == -1,
               "Tokenizer::find_token_id resolves exact token IDs");
    AXD_EXPECT(tok.is_special(0) && tok.is_special(1) && tok.is_special(2) && !tok.is_special(3),
               "kTokControl, kTokUnknown, and kTokUnused are all marked special");
    AXD_EXPECT(tok.token_to_bytes(3) == "<0x00>",
               "GPT-2 normal token '<0x00>' stays literal text instead of decaying to NUL byte");

    const std::string long_a(2000, 'a');
    const auto ids_long = tok.encode(long_a);
    AXD_EXPECT(ids_long.size() == 1000 && ids_long[0] == 7 && ids_long.back() == 7,
               "O(N log N) GPT-2 BPE merges 2000-byte piece cleanly into 1000 pairs");

    axd::tok::VocabConfig v_bad;
    v_bad.model = "llama";
    v_bad.tokens = {"<eos>", "<0xFF>", "A"};
    v_bad.scores = {0.0f, -1.0f, -1.0f};
    v_bad.types = {3, 6, 1};
    v_bad.bos_id = -1;
    v_bad.eos_id = 0;
    v_bad.add_bos = false;
    axd::tok::Tokenizer t_bad(v_bad);
    axd::tok::StreamDecoder sd(t_bad);
    const std::string s1 = sd.push(1);
    const std::string s2 = sd.push(2);
    AXD_EXPECT(s1 == "\xEF\xBF\xBD" && s2 == "A", "StreamDecoder emits U+FFFD for invalid UTF-8 byte without stalling");
  }

  // 2) JSON Schema Grammar v0.5.1 expansions & bug fixes
  static_assert(sizeof(axd::spec::JsonGrammarFrame) == 24, "JsonGrammarFrame packed size == 24");
  axd::tok::VocabConfig gv;
  gv.model = "llama";
  gv.tokens = {"<eos>", "{", "}", "[", "]", "\"", ":", ",", " ", "a", "b", "1", "0", "true", "false", "null"};
  gv.scores.assign(gv.tokens.size(), -1.0f);
  gv.types.assign(gv.tokens.size(), 1);
  gv.types[0] = 3;
  gv.bos_id = -1;
  gv.eos_id = 0;
  gv.add_bos = false;
  axd::tok::Tokenizer gtok(gv);
  auto trie = axd::spec::VocabByteTrie::build(gtok);

  {
    axd::spec::JsonSchemaGrammar g_obj(R"({"type":"object","additionalProperties":{"type":"integer"}})", trie, {0});
    const std::string key70(70, 'k');
    const std::string key128(128, 'm');
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key70 + "\": 42}"), "70-byte object key accepted (no 65B dead-end trap)");
    AXD_EXPECT(g_obj.validate_complete_json("{\"" + key128 + "\": 7}"), "128-byte object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\": 1}"), "Empty object key \"\" accepted when additionalProperties allowed");
    AXD_EXPECT(g_obj.validate_complete_json("{\"\xEC\x84\x9C\xEC\x9A\xB8\": 9}"), "UTF-8 Hangul object key accepted");
    AXD_EXPECT(g_obj.validate_complete_json("{\"a\\\"b\\u0041\": 3}"), "Escaped object key accepted");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"a\\z\": 3}"), "Invalid escape sequence in object key rejected");
    AXD_EXPECT(!g_obj.validate_complete_json("{\"x\": \"not_an_int\"}"), "additionalProperties sub-schema enforces integer type");
  }

  {
    const char* adv_schema = R"JSON({
      "$defs": {
        "node": {
          "type": "object",
          "properties": {
            "kind": {"const": "leaf"},
            "code": {"enum": [1, 10]},
            "tag": {"enum": ["a", "ab"]},
            "label": {"type": ["string", "null"]},
            "payload": {"anyOf": [{"type": "boolean"}, {"type": "integer"}]},
            "next": {"oneOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}
          },
          "required": ["kind", "code", "tag", "label", "payload"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/node"
    })JSON";
    axd::spec::JsonSchemaGrammar g_adv(adv_schema, trie, {0});
    AXD_EXPECT(g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{"kind":"leaf","code":10,"tag":"ab","label":"ok","payload":42,"next":null}})"),
               "const, enum ([1,10] & ['a','ab']), nullable type, anyOf/oneOf, and recursive $ref/$defs all validate");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"wrong","code":1,"tag":"a","label":null,"payload":true})"),
               "const rejects mismatched literal");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":2,"tag":"a","label":null,"payload":true})"),
               "enum rejects unlisted value");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":123,"payload":true})"),
               "nullable type:['string','null'] rejects integer");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":42})"),
               "recursive $ref in oneOf rejects invalid scalar (42)");
    AXD_EXPECT(!g_adv.validate_complete_json(
                   R"({"kind":"leaf","code":1,"tag":"a","label":null,"payload":true,"next":{}})"),
               "recursive $ref in oneOf rejects empty object missing required fields");

    bool threw_ambig = false;
    try {
      axd::spec::JsonSchemaGrammar g_ambig(
          R"({"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_ambig = true;
    }
    AXD_EXPECT(threw_ambig, "Ambiguous multi-object oneOf throws cleanly at compile time instead of accepting {}");

    bool threw_oneof_num = false;
    try {
      axd::spec::JsonSchemaGrammar g_num(R"({"oneOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_num = true;
    }
    AXD_EXPECT(threw_oneof_num, "oneOf [number, integer] throws cleanly to preserve mutual exclusivity");

    bool threw_oneof_enum = false;
    try {
      axd::spec::JsonSchemaGrammar g_en(R"({"oneOf":[{"enum":["A","B"]},{"enum":["B","C"]}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_enum = true;
    }
    AXD_EXPECT(threw_oneof_enum, "oneOf with overlapping enum value 'B' throws cleanly");

    bool threw_oneof_dup_ref = false;
    try {
      axd::spec::JsonSchemaGrammar g_dr(R"({"$defs":{"s":{"type":"string"}},"oneOf":[{"$ref":"#/$defs/s"},{"$ref":"#/$defs/s"}]})", trie, {0});
    } catch (const std::exception&) {
      threw_oneof_dup_ref = true;
    }
    AXD_EXPECT(threw_oneof_dup_ref, "oneOf with duplicate $ref branch throws cleanly");

    bool threw_oneof_anyof = false;
    try {
      axd::spec::JsonSchemaGrammar g_both(
          R"({"oneOf":[{"type":"integer"},{"type":"string"}],"anyOf":[{"type":"integer"},{"const":"auto"}]})",
          trie, {0});
    } catch (const std::exception&) {
      threw_oneof_anyof = true;
    }
    AXD_EXPECT(threw_oneof_anyof, "Combining oneOf and anyOf in one schema node throws cleanly at compile time");

    axd::spec::JsonSchemaGrammar g_any_num(R"({"anyOf":[{"type":"number"},{"type":"integer"}]})", trie, {0});
    AXD_EXPECT(g_any_num.validate_complete_json("1") && g_any_num.validate_complete_json("1.5"),
               "anyOf [number, integer] compiles and accepts both 1 and 1.5");
  }

  // 3) JsonValue::parse ERANGE overflow rejection & unpaired surrogate -> U+FFFD
  {
    bool threw_erange = false;
    try {
      (void)axd::server::JsonValue::parse("1e400");
    } catch (const std::exception&) {
      threw_erange = true;
    }
    AXD_EXPECT(threw_erange, "JsonValue::parse rejects out-of-range float literal (1e400)");
    const auto surr = axd::server::JsonValue::parse(R"("\uD800")");
    AXD_EXPECT(surr.is_string() && surr.as_string() == "\xEF\xBF\xBD",
               "JsonValue::parse converts unpaired UTF-16 surrogate to U+FFFD");
    const auto pair = axd::server::JsonValue::parse(R"("\uD83D\uDE00")");
    AXD_EXPECT(pair.is_string() && pair.as_string() == "\xF0\x9F\x98\x80",
               "JsonValue::parse decodes valid UTF-16 surrogate pair to 4-byte UTF-8");
  }

  std::printf(" [PASS] v0.5.1 Tokenizer (O(N log N) BPE/RFC3629), Advanced JSON Schema ($ref/enum/anyOf/128B key) & JsonValue\n");
}

void test_v051_platform_utf8_and_mapped_file() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path();
  const std::string ko_name = "axd_test_" + std::to_string(vx::platform::now_ns()) + "_\xED\x85\x8C\xEC\x8A\xA4\xED\x8A\xB8.bin";
  const fs::path ko_path = tmp_dir / vx::platform::utf8_path(ko_name);
  const std::string rt_utf8 = vx::platform::path_to_utf8(ko_path);
  AXD_EXPECT(rt_utf8.find(ko_name) != std::string::npos, "utf8_path / path_to_utf8 roundtrips Korean UTF-8 cleanly");

  {
    std::ofstream ofs(ko_path, std::ios::binary | std::ios::trunc);
    const char payload[32] = "AmpereXceed-Dense-UTF8-Test!!!!";
    ofs.write(payload, sizeof(payload));
  }
  {
    vx::platform::MappedFile mf(ko_path);
    AXD_EXPECT(mf.size() == 32 && mf.data() != nullptr, "MappedFile opens Korean UTF-8 path cleanly");
    mf.advise_willneed(0, 16);
    mf.advise_willneed(16, 16);
    mf.advise_willneed(100, 16);
  }
  std::error_code ec;
  fs::remove(ko_path, ec);

  const std::string env_val = "v0.5.1_\xEC\x84\x9C\xEC\x9A\xB8";
  AXD_EXPECT(vx::platform::set_env_utf8("AXD_TEST_UTF8_VAR", env_val), "set_env_utf8 succeeds");
  const auto got = vx::platform::env_utf8("AXD_TEST_UTF8_VAR");
  AXD_EXPECT(got.has_value() && *got == env_val, "env_utf8 roundtrips Korean UTF-8 value");

  std::printf(" [PASS] v0.5.1 Platform UTF-8 Paths, MappedFile tiny-file advise_willneed & env_utf8\n");
}

void test_dense_multimodel_rope_and_presets() {
  // 1) Gemma 4 12B preset matches live google/gemma-4-12B-it config (num_global_key_value_heads=1, ctx=262144)
  const auto g12 = axd::model::make_preset_spec("gemma4-12b");
  AXD_EXPECT(g12.ctx_train == 262144, "gemma4-12b preset ctx_train == 262144");
  AXD_EXPECT(g12.layers.size() == 48 && g12.layers[0].n_head_kv == 8 && g12.layers[5].n_head_kv == 1,
             "gemma4-12b preset uses 8 SWA KV heads and 1 Global KV head");

  // 2) Llama-3.3-70B preset populates Llama-3 smoothstep RoPE scaling (factor=8.0, low=1, high=4, orig=8192)
  const auto l70 = axd::model::make_preset_spec("llama3-70b");
  AXD_EXPECT(l70.layers.size() == 80 && std::fabs(l70.layers[0].rope_llama3_factor - 8.0f) < 1e-6f &&
                 l70.layers[0].rope_llama3_orig_ctx == 8192,
             "llama3-70b preset configures Llama-3 smoothstep RoPE scaling");

  // 3) GoldenCpuReference applies Llama-3 smoothstep RoPE scaling (strictly diverges from unscaled factor=1.0)
  auto syn_unscaled = axd::ref::make_synthetic_gemma4_fitq(
      2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, /*use_gpu_encoder=*/false);
  for (auto& ls : syn_unscaled.spec.layers) {
    ls.rope_base = 500000.0f;
    ls.rope_proportional = false;
    ls.rope_dim = ls.head_dim;
    ls.rope_llama3_factor = 1.0f;
  }
  auto syn_scaled = syn_unscaled;
  for (auto& ls : syn_scaled.spec.layers) {
    ls.rope_llama3_factor = 8.0f;
    ls.rope_llama3_low_freq = 1.0f;
    ls.rope_llama3_high_freq = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
  }
  axd::ref::GoldenCpuReference ref_unscaled(syn_unscaled, 32, false);
  axd::ref::GoldenCpuReference ref_scaled(syn_scaled, 32, false);
  std::vector<float> lg_u(64, 0.0f), lg_s(64, 0.0f);
  for (int32_t tok : {1, 7, 13, 21}) {
    ref_unscaled.forward_token(tok, lg_u.data());
    ref_scaled.forward_token(tok, lg_s.data());
  }
  float max_diff = 0.0f;
  for (int i = 0; i < 64; ++i) {
    AXD_EXPECT(std::isfinite(lg_s[static_cast<size_t>(i)]), "Llama-3 RoPE scaled logits are finite");
    max_diff = std::max(max_diff, std::fabs(lg_u[static_cast<size_t>(i)] - lg_s[static_cast<size_t>(i)]));
  }
  AXD_EXPECT(max_diff > 1e-4f, "Llama-3 smoothstep RoPE scaling alters attention logits vs unscaled RoPE");

  // 4) Qwen3 non-thinking vs thinking chat format & Llama-3 chat format
  axd::server::ChatMessage um;
  um.role = "user";
  um.content = "Hello";
  const std::string q_nothink = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, false);
  const std::string q_think = axd::server::format_chat_messages(axd::model::Family::Qwen, {um}, true);
  AXD_EXPECT(q_nothink.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
             "Qwen3 non-thinking template emits empty <think> block");
  AXD_EXPECT(q_think.ends_with("<|im_start|>assistant\n"),
             "Qwen3 thinking template ends with <|im_start|>assistant\\n");
  const std::string l_fmt = axd::server::format_chat_messages(axd::model::Family::Llama, {um}, false);
  AXD_EXPECT(l_fmt.find("<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n") != std::string::npos,
             "Llama-3.3 chat template matches official header/eot_id format");

  std::printf(" [PASS] Multi-Model Dense Presets (Gemma4-12B, Llama-3.3-70B), Llama-3 RoPE Scaling & Qwen3/Llama3 Chat Templates\n");
}

void test_universal_ggml_kquant_dequant() {
  using vx::GgmlType;
  const uint32_t new_types[] = {
      static_cast<uint32_t>(GgmlType::Q4_1),   static_cast<uint32_t>(GgmlType::Q5_0),
      static_cast<uint32_t>(GgmlType::Q5_1),   static_cast<uint32_t>(GgmlType::Q2_K),
      static_cast<uint32_t>(GgmlType::Q3_K),   static_cast<uint32_t>(GgmlType::Q4_K),
      static_cast<uint32_t>(GgmlType::Q5_K),   static_cast<uint32_t>(GgmlType::Q6_K),
      static_cast<uint32_t>(GgmlType::IQ4_NL), static_cast<uint32_t>(GgmlType::IQ4_XS),
  };
  for (uint32_t tp : new_types) {
    AXD_EXPECT(vx::quant::can_dequant_type(tp), "can_dequant_type supports all 10 new GGML formats");
  }

  auto put_f16 = [](uint8_t* p, float v) {
    const uint16_t h = vx::quant::fp32_to_fp16(v);
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>(h >> 8);
  };

  // 1) Q4_1: d=0.5, m=-1.0, qs[j] = (lo=3, hi=10) -> lo: 3*0.5-1 = 0.5, hi: 10*0.5-1 = 4.0
  {
    uint8_t blk[20] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, -1.0f);
    for (int j = 0; j < 16; ++j) blk[4 + j] = static_cast<uint8_t>(3u | (10u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q4_1), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 0.5f) < 1e-5f && std::fabs(y[16] - 4.0f) < 1e-5f, "Q4_1 golden vector exact");
  }

  // 2) Q5_0: d=0.25, qh=0x00010001 (bit 0 and bit 16 set), qs[0] = (lo=5, hi=2) -> lo=(5+16-16)*0.25=1.25, hi=(2+16-16)*0.25=0.5
  {
    uint8_t blk[22] = {};
    put_f16(blk, 0.25f);
    blk[2] = 0x01u; blk[4] = 0x01u;
    blk[6] = static_cast<uint8_t>(5u | (2u << 4));
    blk[7] = static_cast<uint8_t>(4u | (1u << 4));  // high bit 0 -> (4-16)*0.25=-3.0, (1-16)*0.25=-3.75
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_0), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 1.25f) < 1e-5f && std::fabs(y[16] - 0.5f) < 1e-5f &&
                   std::fabs(y[1] - (-3.0f)) < 1e-5f && std::fabs(y[17] - (-3.75f)) < 1e-5f,
               "Q5_0 golden vector exact");
  }

  // 3) Q5_1: d=0.5, m=2.0, qh=0x00010001, qs[0]=(lo=1, hi=3) -> lo=17*0.5+2=10.5, hi=19*0.5+2=11.5
  {
    uint8_t blk[24] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 2.0f);
    blk[4] = 0x01u; blk[6] = 0x01u;
    blk[8] = static_cast<uint8_t>(1u | (3u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_1), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - 10.5f) < 1e-5f && std::fabs(y[16] - 11.5f) < 1e-5f, "Q5_1 golden vector exact");
  }

  // 4) Q2_K: d=0.5, dmin=0.25, scales[0]=(sc=3, m=2), qs[0]=0b11_10_01_00
  //    e=0: (0.5*3)*0 - (0.25*2) = -0.5; e=32 (j=1, shift=2, scales[2]=(sc=4, m=1)): (0.5*4)*1 - 0.25 = 1.75
  {
    uint8_t blk[84] = {};
    blk[0] = static_cast<uint8_t>(3u | (2u << 4));
    blk[2] = static_cast<uint8_t>(4u | (1u << 4));
    blk[16] = 0xE4u;  // bits: 00, 01, 10, 11
    put_f16(blk + 80, 0.5f);
    put_f16(blk + 82, 0.25f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q2_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - (-0.5f)) < 1e-5f && std::fabs(y[32] - 1.75f) < 1e-5f, "Q2_K golden vector exact");
  }

  // 5) Q3_K: d=0.25, is=0 -> sc=34 (+2), is=8 -> sc=30 (-2), hm[0]=0x01 (sub=0 bit set -> +0; sub=4 bit 0 -> -4)
  //    qs[0] & 3 = 3 -> e=0: 0.25 * 2 * 3 = 1.5; qs[32] & 3 = 1 -> e=128: 0.25 * (-2) * (1 - 4) = +1.5
  {
    uint8_t blk[110] = {};
    blk[0] = 0x01u;
    blk[32] = 0x03u;
    blk[64] = 0x01u;
    // is=0: low4=2, hi2=2 (34 = 0b10_0010); is=8: low4=14, hi2=1 (30 = 0b01_1110)
    blk[96] = static_cast<uint8_t>(2u | (14u << 4));
    blk[104] = static_cast<uint8_t>(2u | (1u << 4));
    put_f16(blk + 108, 0.25f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q3_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 1.5f) < 1e-5f && std::fabs(y[128] - 1.5f) < 1e-5f, "Q3_K golden vector exact");
  }

  // 6) Q4_K: d=0.5, dmin=0.25, sc[0]=4, sc[4]=2 (is=0: s=4, m=2), sc[1]=6, sc[5]=1 (is=1: s=6, m=1)
  //    qs[0] = (lo=5, hi=3) -> e=0: 0.5*4*5 - 0.25*2 = 9.5; e=32: 0.5*6*3 - 0.25*1 = 8.75
  {
    uint8_t blk[144] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 0.25f);
    blk[4] = 4u; blk[8] = 2u;
    blk[5] = 6u; blk[9] = 1u;
    blk[16] = static_cast<uint8_t>(5u | (3u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q4_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 9.5f) < 1e-5f && std::fabs(y[32] - 8.75f) < 1e-5f, "Q4_K golden vector exact");
  }

  // 7) Q5_K: d=0.5, dmin=0.25, is=0 (s=2, m=4), qh[0]=0x03 (bits 0 and 1 set), ql[0]=(lo=1, hi=2)
  //    is=1 (s=3, m=0) -> e=0: 0.5*2*(1+16) - 0.25*4 = 16.0; e=32: 0.5*3*(2+16) - 0 = 27.0
  {
    uint8_t blk[176] = {};
    put_f16(blk, 0.5f);
    put_f16(blk + 2, 0.25f);
    blk[4] = 2u; blk[8] = 4u;
    blk[5] = 3u; blk[9] = 0u;
    blk[16] = 0x03u;
    blk[48] = static_cast<uint8_t>(1u | (2u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q5_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 16.0f) < 1e-5f && std::fabs(y[32] - 27.0f) < 1e-5f, "Q5_K golden vector exact");
  }

  // 8) Q6_K: d=0.5, sc[0]=3, sc[4]=-2, ql[0]=(lo=4, hi=2), qh[0]=(q1_hi=2 -> 36-32=+4; q3_hi=1 -> 18-32=-14)
  //    e=0: 0.5 * 3 * 4 = 6.0; e=64: 0.5 * (-2) * (-14) = 14.0
  {
    uint8_t blk[210] = {};
    blk[0] = static_cast<uint8_t>(4u | (2u << 4));
    blk[128] = static_cast<uint8_t>(2u | (1u << 4));
    blk[192] = static_cast<uint8_t>(3);
    blk[196] = static_cast<uint8_t>(static_cast<int8_t>(-2));
    put_f16(blk + 208, 0.5f);
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::Q6_K), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 6.0f) < 1e-5f && std::fabs(y[64] - 14.0f) < 1e-5f, "Q6_K golden vector exact");
  }

  // 9) IQ4_NL: d=0.25, qs[0]=(lo=0 -> -127, hi=15 -> +113)
  {
    uint8_t blk[18] = {};
    put_f16(blk, 0.25f);
    blk[2] = static_cast<uint8_t>(0u | (15u << 4));
    float y[32] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::IQ4_NL), blk, 32, y);
    AXD_EXPECT(std::fabs(y[0] - (-127.0f * 0.25f)) < 1e-4f && std::fabs(y[16] - (113.0f * 0.25f)) < 1e-4f,
               "IQ4_NL golden vector exact");
  }

  // 10) IQ4_XS: d=0.125, ib=0 ls=34 (dl=+0.25), qs[0]=(lo=8 -> +1, hi=7 -> -10)
  {
    uint8_t blk[136] = {};
    put_f16(blk, 0.125f);
    blk[2] = 0x02u;  // sh bits 0..1 = 2 -> 32
    blk[4] = 0x02u;  // sl low4 = 2 -> ls = 34
    blk[8] = static_cast<uint8_t>(8u | (7u << 4));
    float y[256] = {};
    vx::quant::dequant_row(static_cast<uint32_t>(GgmlType::IQ4_XS), blk, 256, y);
    AXD_EXPECT(std::fabs(y[0] - 0.25f) < 1e-5f && std::fabs(y[16] - (-2.5f)) < 1e-5f, "IQ4_XS golden vector exact");
  }

  std::printf(" [PASS] Universal GGML K-Quant / Legacy / IQ4 Host Dequant Golden Vectors (10 formats)\n");
}

void test_universal_rope_templates_and_think_parser() {
  // 1) RoPE scaling variants: Linear, YaRN, LongRoPE
  {
    axd::model::LayerSpec ls;
    ls.head_dim = 64;
    ls.rope_dim = 64;
    ls.rope_base = 10000.0f;
    ls.rope_scaling_kind = axd::model::RopeScalingKind::Linear;
    ls.rope_llama3_factor = 4.0f;
    std::vector<float> inv;
    float mscale = 0.0f;
    axd::model::compute_rope_inv_freq(ls, 2048, inv, mscale);
    AXD_EXPECT(inv.size() == 32 && std::fabs(inv[0] - 0.25f) < 1e-6f && std::fabs(mscale - 1.0f) < 1e-6f,
               "Linear RoPE divides base inv_freq by factor");

    ls.rope_scaling_kind = axd::model::RopeScalingKind::YaRN;
    ls.rope_llama3_factor = 4.0f;
    ls.rope_llama3_orig_ctx = 8192;
    ls.rope_yarn_beta_fast = 32.0f;
    ls.rope_yarn_beta_slow = 1.0f;
    axd::model::compute_rope_inv_freq(ls, 16384, inv, mscale);
    const float exp_ms = 0.1f * std::log(4.0f) + 1.0f;
    AXD_EXPECT(inv.size() == 32 && std::fabs(mscale - exp_ms) < 1e-5f &&
                   std::fabs(inv[0] - 1.0f) < 1e-5f && inv[31] < 0.0005f,
               "YaRN RoPE preserves high freq, scales low freq, and computes exact mscale");

    ls.rope_scaling_kind = axd::model::RopeScalingKind::LongRoPE;
    ls.rope_llama3_factor = 32.0f;
    ls.rope_llama3_orig_ctx = 4096;
    ls.rope_short_factor.assign(32, 1.5f);
    ls.rope_long_factor.assign(32, 8.0f);
    std::vector<float> inv_s, inv_l;
    float ms_s = 0.0f, ms_l = 0.0f;
    axd::model::compute_rope_inv_freq(ls, 2048, inv_s, ms_s);
    axd::model::compute_rope_inv_freq(ls, 16384, inv_l, ms_l);
    AXD_EXPECT(std::fabs(inv_s[0] - (1.0f / 1.5f)) < 1e-5f && std::fabs(inv_l[0] - 0.125f) < 1e-5f && ms_l > 1.1f,
               "LongRoPE applies short_factor/long_factor and attention scaling factor");
  }

  // 2) Jinja chat template auto-detection + rendering for Mistral / Phi3 / DeepSeek / Exaone
  {
    using axd::model::ChatTemplateKind;
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("{% for m in messages %}[INST] {{ m.content }} [/INST]{% endfor %}") ==
                   ChatTemplateKind::MistralInst,
               "detect_chat_template_from_jinja detects Mistral [INST]");
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("<|user|>\n{{ m.content }}<|end|>\n<|assistant|>\n") ==
                   ChatTemplateKind::Phi3,
               "detect_chat_template_from_jinja detects Phi-3");
    AXD_EXPECT(axd::model::detect_chat_template_from_jinja("[|user|]{{ m.content }}[|endofturn|][|assistant|]") ==
                   ChatTemplateKind::Exaone,
               "detect_chat_template_from_jinja detects EXAONE");

    axd::server::ChatMessage sys{"system", "Be brief.", "", "", "", {}, {}};
    axd::server::ChatMessage usr{"user", "Hi", "", "", "", {}, {}};
    axd::server::ChatFormatOptions opts;
    opts.template_hint = ChatTemplateKind::MistralInst;
    const std::string m_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {sys, usr}, opts);
    AXD_EXPECT(m_out == "[INST] Be brief.\n\nHi [/INST]", "MistralInst template formats system+user cleanly");

    opts.template_hint = ChatTemplateKind::Phi3;
    const std::string p_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {usr}, opts);
    AXD_EXPECT(p_out == "<|user|>\nHi<|end|>\n<|assistant|>\n", "Phi3 template matches official format");

    opts.template_hint = ChatTemplateKind::Exaone;
    const std::string e_out = axd::server::format_chat_messages(axd::model::Family::GenericDense, {usr}, opts);
    AXD_EXPECT(e_out == "[|user|]Hi[|endofturn|]\n[|assistant|]", "EXAONE template matches official format");
  }

  // 3) ThinkTagStreamParser: partial tag boundaries, <thought> support, and non-think HTML passthrough
  {
    axd::server::ThinkTagStreamParser tp(false);
    std::string reas, cont, r, c;
    const std::vector<std::string> chunks = {"<thi", "nk>\nstep ", "1</th", "ink>\n\nAnswer: <th>ok</th>"};
    for (const auto& ch : chunks) {
      tp.push(ch, r, c);
      reas += r;
      cont += c;
    }
    tp.finish(r, c);
    reas += r;
    cont += c;
    AXD_EXPECT(reas == "step 1" && cont == "Answer: <th>ok</th>",
               "ThinkTagStreamParser splits <think> across partial token chunks without mangling HTML <th>");

    axd::server::ThinkTagStreamParser tp2(false);
    reas.clear(); cont.clear();
    tp2.push("<thou", r, c); reas += r; cont += c;
    tp2.push("ght>plan</thou", r, c); reas += r; cont += c;
    tp2.push("ght>\nDone", r, c); reas += r; cont += c;
    tp2.finish(r, c); reas += r; cont += c;
    AXD_EXPECT(reas == "plan" && cont == "Done", "ThinkTagStreamParser handles <thought>...</thought>");

    // Special-token `<think>` / `</think>` (CONTROL type, as in Qwen3/DeepSeek) must NOT be stripped by skip_special!
    axd::tok::VocabConfig tvc;
    tvc.model = "gpt2";
    tvc.tokens = {"<think>", "</think>", "step", "42"};
    tvc.types = {3, 3, 1, 1};  // 3 = CONTROL (special)
    axd::tok::Tokenizer ttok(tvc);
    const auto tids = axd::server::ThinkSpecialIds::resolve(ttok);
    AXD_EXPECT(tids.think_open == 0 && tids.think_close == 1, "ThinkSpecialIds resolves special <think> / </think>");
    axd::server::ThinkTagStreamParser tp3(false);
    axd::tok::StreamDecoder tdec(ttok);
    reas.clear(); cont.clear();
    for (int32_t id : {0, 2, 1, 3}) {
      tp3.push_token(id, tids, tdec, r, c);
      reas += r; cont += c;
    }
    const std::string rem3 = tdec.flush();
    if (!rem3.empty()) { tp3.push(rem3, r, c); reas += r; cont += c; }
    tp3.finish(r, c); reas += r; cont += c;
    AXD_EXPECT(reas == "step" && cont == "42",
               "ThinkTagStreamParser intercepts special/control <think> & </think> tokens");
  }

  // 4) LayerNorm + non-gated GELU + biases + head_dim=80 + non-128 n_ff=200 GoldenCpuReference & Planner
  {
    axd::ref::RawDenseWeights rw;
    auto& sp = rw.spec;
    sp.name = "synthetic-layernorm-d80";
    sp.family = axd::model::Family::GenericDense;
    sp.act = axd::model::ActKind::GELU;
    sp.norm_kind = axd::model::NormKind::LayerNorm;
    sp.n_layer = 1;
    sp.n_embd = 160;
    sp.n_vocab = 64;
    sp.rms_eps = 1e-5f;
    sp.embd_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.head_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.attn_type = static_cast<uint32_t>(vx::GgmlType::F32);
    sp.ffn_type = static_cast<uint32_t>(vx::GgmlType::F32);

    axd::model::LayerSpec ls;
    ls.layer_idx = 0;
    ls.n_head = 2;
    ls.n_head_kv = 2;
    ls.head_dim = 80;
    ls.rope_dim = 80;
    ls.rope_base = 10000.0f;
    ls.rope_scaling_kind = axd::model::RopeScalingKind::YaRN;
    ls.rope_llama3_factor = 2.0f;
    ls.rope_llama3_orig_ctx = 4096;
    ls.n_ff = 200;  // non-128 multiple!
    ls.has_ffn_gate = false;
    ls.has_qkv_bias = true;
    ls.has_o_bias = true;
    ls.has_ffn_bias = true;
    ls.has_norm_bias = true;
    ls.layer_attn_type = sp.attn_type;
    ls.layer_ffn_type = sp.ffn_type;
    sp.layers.push_back(ls);

    std::mt19937 rng(9911);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto fill_f32_bytes = [&](int rows, int cols) {
      axd::ref::RawTensor t;
      t.type = static_cast<uint32_t>(vx::GgmlType::F32);
      t.nrows = rows;
      t.ncols = cols;
      t.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
      auto* fp = reinterpret_cast<float*>(t.owned.data());
      for (int i = 0; i < rows * cols; ++i) fp[i] = nd(rng);
      return t;
    };
    auto fill_vec = [&](int n, float bias_val) {
      std::vector<float> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = bias_val + nd(rng) * 0.1f;
      return v;
    };

    rw.token_embd = fill_f32_bytes(sp.n_vocab, sp.n_embd);
    rw.output_norm = fill_vec(sp.n_embd, 1.0f);
    rw.output_norm_bias = fill_vec(sp.n_embd, 0.05f);
    rw.output_head = fill_f32_bytes(sp.n_vocab, sp.n_embd);

    axd::ref::RawLayerWeights lw;
    lw.attn_norm = fill_vec(sp.n_embd, 1.0f);
    lw.attn_norm_bias = fill_vec(sp.n_embd, -0.03f);
    lw.ffn_norm = fill_vec(sp.n_embd, 1.0f);
    lw.ffn_norm_bias = fill_vec(sp.n_embd, 0.04f);
    lw.wq = fill_f32_bytes(ls.q_dim(), sp.n_embd);
    lw.wk = fill_f32_bytes(ls.kv_dim(), sp.n_embd);
    lw.wv = fill_f32_bytes(ls.kv_dim(), sp.n_embd);
    lw.wo = fill_f32_bytes(sp.n_embd, ls.q_dim());
    lw.bq = fill_vec(ls.q_dim(), 0.01f);
    lw.bk = fill_vec(ls.kv_dim(), -0.01f);
    lw.bv = fill_vec(ls.kv_dim(), 0.02f);
    lw.bo = fill_vec(sp.n_embd, 0.03f);
    lw.ffn_up = fill_f32_bytes(ls.n_ff, sp.n_embd);
    lw.ffn_down = fill_f32_bytes(sp.n_embd, ls.n_ff);
    lw.b_ffn_up = fill_vec(ls.n_ff, 0.02f);
    lw.b_ffn_down = fill_vec(sp.n_embd, -0.02f);
    rw.layers.push_back(std::move(lw));

    axd::ref::GoldenCpuReference ref(rw, 16, false);
    std::vector<float> logits(static_cast<size_t>(sp.n_vocab), 0.0f);
    ref.forward_token(5, logits.data());
    ref.forward_token(12, logits.data());
    bool all_fin = true;
    float spread = 0.0f;
    for (float v : logits) {
      if (!std::isfinite(v)) all_fin = false;
      spread = std::max(spread, std::fabs(v - logits[0]));
    }
    AXD_EXPECT(all_fin && spread > 1e-4f, "LayerNorm + non-gated GELU + biases + head_dim=80 GoldenCpuReference valid");

    // Planner must cleanly handle non-128 n_ff=200 (atomic VRAM override) and K-quant 256-neuron split alignment!
    sp.bytes_embd = rw.token_embd.owned.size();
    sp.bytes_head = rw.output_head.owned.size();
    sp.bytes_norms = static_cast<uint64_t>(sp.n_embd) * 8u;
    const auto& l0 = rw.layers[0];
    const uint64_t a0 = l0.wq.owned.size() + l0.wk.owned.size() + l0.wv.owned.size() + l0.wo.owned.size();
    const uint64_t f0 = l0.ffn_up.owned.size() + l0.ffn_down.owned.size();
    sp.layer_attn_bytes = {a0};
    sp.layer_ffn_bytes = {f0};
    sp.bytes_attn_total = a0;
    sp.bytes_ffn_total = f0;

    axd::plan::HardwareEnvelope hw;
    hw.vram_total_bytes = 12ull << 30;
    hw.vram_free_bytes = 8ull << 30;
    hw.host_ram_avail_bytes = 32ull << 30;
    hw.pcie_h2d_bw_gbs = 12.0;
    hw.cpu_avx2_bw_gbs = 25.0;
    axd::plan::PlanOptions popts;
    popts.max_context = 256;
    const auto pl_atomic = axd::plan::build_split_plan(sp, hw, popts);
    AXD_EXPECT(pl_atomic.layers.size() == 1 && pl_atomic.layers[0].vram_neurons() == 200 &&
                   pl_atomic.vram_cpu_gate_router_bytes == 0,
               "Planner handles non-128 n_ff=200 cleanly via atomic override");

    axd::model::DenseModelSpec kq_spec = axd::model::make_preset_spec(
        "llama3-70b", static_cast<uint32_t>(vx::GgmlType::Q4_K), static_cast<uint32_t>(vx::GgmlType::Q4_K));
    for (auto& kls : kq_spec.layers) {
      kls.ffn_down_type = static_cast<uint32_t>(vx::GgmlType::Q6_K);
      kls.ffn_gate_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
      kls.ffn_up_type = static_cast<uint32_t>(vx::GgmlType::Q4_K);
    }
    hw.vram_free_bytes = 3ull << 30;  // Force hybrid split across VRAM / DMA / CPU
    const auto pl_kq = axd::plan::build_split_plan(kq_spec, hw, popts);
    bool aligned256 = true;
    for (const auto& lp : pl_kq.layers) {
      if ((lp.vram_neurons() % 256) != 0 || (lp.dma_neurons() % 256) != 0 || (lp.cpu_neurons() % 256) != 0) {
        aligned256 = false;
      }
    }
    AXD_EXPECT(aligned256, "Planner enforces 256-neuron split alignment for K-quant Q6_K ffn_down");
  }

  std::printf(" [PASS] Universal RoPE (Linear/YaRN/LongRoPE), Multi-Family Templates, ThinkTagStreamParser, LayerNorm & Planner\n");
}

void write_minimal_gguf(const std::filesystem::path& path,
                        const std::vector<std::pair<std::string, float>>& f32_kvs,
                        const std::vector<std::tuple<std::string, std::vector<uint64_t>, std::vector<float>>>& tensors) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  AXD_EXPECT(static_cast<bool>(out), "write_minimal_gguf opens temp file");
  auto w32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto w64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); };
  auto wf32 = [&](float v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto wstr = [&](std::string_view s) {
    w64(static_cast<uint64_t>(s.size()));
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
  };
  out.write("GGUF", 4);
  w32(3u);  // GGUF v3
  w64(static_cast<uint64_t>(tensors.size()));
  w64(static_cast<uint64_t>(f32_kvs.size()));
  for (const auto& [k, v] : f32_kvs) {
    wstr(k);
    w32(static_cast<uint32_t>(vx::gguf::ValueType::F32));
    wf32(v);
  }
  uint64_t cur_off = 0;
  for (const auto& [name, shape, data] : tensors) {
    wstr(name);
    w32(static_cast<uint32_t>(shape.size()));
    for (uint64_t d : shape) w64(d);
    w32(static_cast<uint32_t>(vx::GgmlType::F32));
    w64(cur_off);
    const uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
    cur_off = (cur_off + nbytes + 31ull) & ~31ull;
  }
  const uint64_t pos = static_cast<uint64_t>(out.tellp());
  const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
  for (uint64_t i = 0; i < pad; ++i) out.put('\0');
  for (const auto& [name, shape, data] : tensors) {
    (void)name;
    (void)shape;
    const uint64_t nbytes = static_cast<uint64_t>(data.size()) * sizeof(float);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(nbytes));
    const uint64_t tpad = ((nbytes + 31ull) & ~31ull) - nbytes;
    for (uint64_t i = 0; i < tpad; ++i) out.put('\0');
  }
}

void test_v070_commercial_features() {
  // 1) Dynamic Paged KV + Zero-Copy Radix Prefix Sharing + LRU Eviction + SWA trim
  {
    axd::engine::PagedKvManager pm;
    pm.init(/*num_blocks=*/8, /*max_slots=*/4);
    std::vector<int32_t> p1(40);
    for (int i = 0; i < 40; ++i) p1[static_cast<size_t>(i)] = 100 + i;

    int shared0 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(0, p1, shared0, true) && shared0 == 0,
               "PagedKvManager first slot starts at 0 shared tokens");
    AXD_EXPECT(pm.ensure_capacity(0, 40), "PagedKvManager allocates 3 blocks for 40 tokens");
    pm.commit_tokens(0, p1, true);
    const int32_t blk0 = pm.slot_block_table(0)[0];
    const int32_t blk1 = pm.slot_block_table(0)[1];
    AXD_EXPECT(blk0 >= 0 && blk1 >= 0 && blk0 != blk1, "PagedKvManager assigns distinct physical blocks");

    // Slot 1 shares the exact first 32 tokens (2 full 16-token blocks) ZERO-COPY!
    std::vector<int32_t> p2 = p1;
    p2[35] = 9999;
    int shared1 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(1, p2, shared1, true) && shared1 == 32,
               "PagedKvManager shares 32 prefix tokens (2 blocks) zero-copy");
    AXD_EXPECT(pm.slot_block_table(1)[0] == blk0 && pm.slot_block_table(1)[1] == blk1,
               "PagedKvManager slot 1 maps identical physical blocks for shared prefix");
    const auto st1 = pm.stats();
    AXD_EXPECT(st1.prefix_hit_blocks == 2 && st1.blocks_active == 4,
               "PagedKvManager records prefix_hit_blocks=2 and shares 2 blocks across slots (4 active vs 6 unshared)");

    // Release slots -> blocks remain cached, then allocate on slot 2 with different tokens to trigger LRU eviction
    pm.release_slot(0);
    pm.release_slot(1);
    const auto st_idle = pm.stats();
    AXD_EXPECT(st_idle.blocks_active == 0 && st_idle.blocks_cached == 2,
               "Released sealed blocks stay in LRU Radix cache");

    std::vector<int32_t> p3(128, 777);  // needs 8 blocks -> forces evicting the 2 cached blocks!
    int shared2 = -1;
    AXD_EXPECT(pm.prepare_slot_for_prompt(2, p3, shared2, true) && shared2 == 0,
               "Different prompt misses Radix cache cleanly");
    AXD_EXPECT(pm.ensure_capacity(2, 128), "LRU eviction frees all 8 blocks for new 128-token sequence");
    pm.trim_swa_prefix(2, 48);
    AXD_EXPECT(pm.stats().blocks_active == 5, "trim_swa_prefix frees first 3 SWA blocks (48 tokens)");
    pm.release_slot(2);
  }

  // 2) Runtime LoRA CLI arg parser (Windows drive letter safe!) + GGUF LoRA loader
  {
    const auto a1 = axd::model::parse_lora_cli_arg("C:\\models\\adapter.gguf:0.75");
    AXD_EXPECT(a1.path == "C:\\models\\adapter.gguf" && std::fabs(a1.scale - 0.75f) < 1e-6f,
               "parse_lora_cli_arg parses Windows path with :scale");
    const auto a2 = axd::model::parse_lora_cli_arg("C:\\models\\adapter.gguf");
    AXD_EXPECT(a2.path == "C:\\models\\adapter.gguf" && std::fabs(a2.scale - 1.0f) < 1e-6f,
               "parse_lora_cli_arg preserves Windows drive colon without scale");

    const auto syn = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, false);
    const int H = syn.spec.n_embd;
    const int Q = syn.spec.layers[0].q_dim();
    const int R = 4;
    std::vector<float> la(static_cast<size_t>(R) * H, 0.25f);
    std::vector<float> lb(static_cast<size_t>(Q) * R, 0.5f);
    const auto tmp_lora = std::filesystem::temp_directory_path() /
                          ("axd_test_lora_" + std::to_string(vx::platform::now_ns()) + ".gguf");
    write_minimal_gguf(tmp_lora, {{"adapter.lora.alpha", 8.0f}},
                       {{"blk.0.attn_q.weight.lora_a", {static_cast<uint64_t>(H), static_cast<uint64_t>(R)}, la},
                        {"blk.0.attn_q.weight.lora_b", {static_cast<uint64_t>(R), static_cast<uint64_t>(Q)}, lb}});
    const auto loaded = axd::model::load_lora_gguf(tmp_lora, syn.spec, 0.5f);
    std::error_code ec;
    std::filesystem::remove(tmp_lora, ec);
    AXD_EXPECT(loaded.pairs.size() == 1 && loaded.pairs[0].layer == 0 &&
                   loaded.pairs[0].target == axd::model::LoraTarget::AttnQ &&
                   loaded.pairs[0].rank == R && loaded.pairs[0].in_dim == H && loaded.pairs[0].out_dim == Q &&
                   std::fabs(loaded.pairs[0].scale - 1.0f) < 1e-5f,  // (alpha=8 / R=4) * user_scale=0.5 == 1.0
               "load_lora_gguf parses alpha, dims, and effective scale cleanly");
  }

  // 3) Split GGUF multi-shard loader (`-00001-of-00002.gguf` + `-00002-of-00002.gguf`)
  {
    const auto stamp = std::to_string(vx::platform::now_ns());
    const auto s1 = std::filesystem::temp_directory_path() / ("axd_split_" + stamp + "-00001-of-00002.gguf");
    const auto s2 = std::filesystem::temp_directory_path() / ("axd_split_" + stamp + "-00002-of-00002.gguf");
    write_minimal_gguf(s1, {{"general.test_val", 1.5f}}, {{"tensor_a", {8}, {1, 2, 3, 4, 5, 6, 7, 8}}});
    write_minimal_gguf(s2, {}, {{"tensor_b", {4}, {9, 10, 11, 12}}});
    {
      auto mf = vx::gguf::ModelFiles::open(s1);
      AXD_EXPECT(mf.shards().size() == 2, "Split GGUF automatically discovers and opens all shards");
      const auto* ta = mf.tensor("tensor_a");
      const auto* tb = mf.tensor("tensor_b");
      AXD_EXPECT(ta != nullptr && tb != nullptr && ta->shard == 0 && tb->shard == 1,
                 "Split GGUF resolves tensors across shard 0 and shard 1");
      if (tb) {
        const float* fb = reinterpret_cast<const float*>(mf.tensor_data(*tb));
        AXD_EXPECT(std::fabs(fb[0] - 9.0f) < 1e-6f && std::fabs(fb[3] - 12.0f) < 1e-6f,
                   "Split GGUF tensor_data reads shard 1 payload accurately");
      }
    }
    std::error_code ec;
    std::filesystem::remove(s1, ec);
    std::filesystem::remove(s2, ec);
  }

  // 4) Gemma 4 SWA Vision Bidirectional Mask & PLE (`ple_dim`) Golden CPU Reference
  {
    // signature: (t, pq, mp, cta_t_end, vb, tb, is_sliding, sliding_window)
    AXD_EXPECT(axd::model::gemma4_flash_prefill_mask_allows(/*t=*/3, /*pq=*/1, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/1, /*tb=*/1, true, 4),
               "Gemma 4 SWA mask allows bidirectional attention within same image");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/4, /*pq=*/1, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/1, /*tb=*/2, true, 4),
               "Gemma 4 SWA mask blocks attention to future distinct image");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/1, /*pq=*/0, /*mp=*/0, /*cta_t_end=*/6, /*vb=*/-1, /*tb=*/1, true, 4),
               "Gemma 4 SWA mask keeps causal masking for text tokens");
    AXD_EXPECT(!axd::model::gemma4_flash_prefill_mask_allows(/*t=*/0, /*pq=*/5, /*mp=*/2, /*cta_t_end=*/6, /*vb=*/-1, /*tb=*/-1, true, 4),
               "Gemma 4 SWA mask enforces sliding window lower bound mp");

    auto syn_base = axd::ref::make_synthetic_gemma4_fitq(
        2, 128, 256, 64, static_cast<uint32_t>(vx::GgmlType::FITQ_T4), 4, false);
    auto syn_ple = syn_base;
    syn_ple.spec.ple_dim = 32;
    const int P = syn_ple.spec.ple_dim;
    const int H = syn_ple.spec.n_embd;
    const int V = syn_ple.spec.n_vocab;
    const int L = syn_ple.spec.n_layer;
    std::mt19937 prng(20260707);
    std::normal_distribution<float> pnd(0.0f, 0.2f);
    auto fill_f32_rt = [&](axd::ref::RawTensor& rt, int rows, int cols) {
      rt.type = static_cast<uint32_t>(vx::GgmlType::F32);
      rt.nrows = rows;
      rt.ncols = cols;
      rt.owned.resize(static_cast<size_t>(rows) * cols * sizeof(float));
      float* p = reinterpret_cast<float*>(rt.owned.data());
      for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) p[i] = pnd(prng);
    };
    fill_f32_rt(syn_ple.ple_table, V, L * P);
    fill_f32_rt(syn_ple.ple_model_proj, L * P, H);
    syn_ple.ple_proj_norm.assign(static_cast<size_t>(P), 1.0f);
    for (int l = 0; l < L; ++l) {
      fill_f32_rt(syn_ple.layers[static_cast<size_t>(l)].ple_gate, P, H);
      fill_f32_rt(syn_ple.layers[static_cast<size_t>(l)].ple_proj, H, P);
      syn_ple.layers[static_cast<size_t>(l)].ple_post_norm.assign(static_cast<size_t>(H), 1.0f);
    }
    axd::ref::GoldenCpuReference ref_base(syn_base, 32, false);
    axd::ref::GoldenCpuReference ref_ple(syn_ple, 32, false);
    std::vector<float> lb(64, 0.0f), lp(64, 0.0f);
    ref_base.forward_token(5, lb.data());
    ref_ple.forward_token(5, lp.data());
    float max_d = 0.0f;
    bool all_fin = true;
    for (int i = 0; i < 64; ++i) {
      if (!std::isfinite(lp[static_cast<size_t>(i)])) all_fin = false;
      max_d = std::max(max_d, std::fabs(lb[static_cast<size_t>(i)] - lp[static_cast<size_t>(i)]));
    }
    AXD_EXPECT(all_fin && max_d > 1e-3f, "Gemma 4 PLE GoldenCpuReference produces finite distinct logits");
  }

  // 5) Multi-GPU Pipeline Plan & FP4 KV VRAM savings
  {
    const auto spec30 = axd::model::make_preset_spec("muse-glimmer-30b");
    auto hw = axd::plan::make_preset_card("rtx3090-24g");
    axd::plan::PlanOptions po_i8;
    po_i8.max_context = 16384;
    po_i8.kv_fp8_or_q8 = true;
    po_i8.kv_fp4 = false;
    const auto pl_i8 = axd::plan::build_split_plan(spec30, hw, po_i8);

    axd::plan::PlanOptions po_f4 = po_i8;
    po_f4.kv_fp4 = true;
    const auto pl_f4 = axd::plan::build_split_plan(spec30, hw, po_f4);
    AXD_EXPECT(pl_f4.kv_cache_vram_bytes < pl_i8.kv_cache_vram_bytes * 65 / 100,
               "FP4 KV reduces KV cache VRAM by >35% vs INT8 KV");
    AXD_EXPECT(vx::parse_kv_mode("fp4") == vx::KvMode::Fp4 && vx::parse_kv_mode("nvfp4") == vx::KvMode::Fp4,
               "parse_kv_mode recognizes fp4/nvfp4");

    axd::plan::PlanOptions po_mg;
    po_mg.max_context = 4096;
    po_mg.devices = {0, 1};
    po_mg.device_vram_free_bytes = {12ull << 30, 24ull << 30};
    const auto pl_mg = axd::plan::build_split_plan(spec30, hw, po_mg);
    int d0_cnt = 0, d1_cnt = 0;
    for (int d : pl_mg.layer_device) {
      if (d == 0) ++d0_cnt;
      else if (d == 1) ++d1_cnt;
    }
    AXD_EXPECT(static_cast<int>(pl_mg.layer_device.size()) == spec30.n_layer &&
                   d0_cnt > 0 && d1_cnt > d0_cnt && (d0_cnt + d1_cnt == spec30.n_layer),
               "Multi-GPU planner shards layers proportionally across GPUs (12G vs 24G)");
  }

  // 6) Constrained Tool Arguments Schema + Generic Tool Call Parser
  {
    axd::server::ToolDef t1;
    t1.name = "get_weather";
    t1.parameters = axd::server::JsonValue::parse(
        R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false})");
    axd::server::ToolDef t2;
    t2.name = "calc";
    t2.parameters = axd::server::JsonValue::parse(
        R"({"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"],"additionalProperties":false})");

    const std::string s_named = axd::server::build_constrained_tool_schema({t1, t2}, axd::server::ToolChoiceMode::Named, "get_weather");
    const std::string s_req1 = axd::server::build_constrained_tool_schema({t1}, axd::server::ToolChoiceMode::Required);
    AXD_EXPECT(!s_named.empty() && !s_req1.empty(), "build_constrained_tool_schema produces valid schemas");

    axd::tok::VocabConfig tv;
    tv.model = "llama";
    tv.tokens = {"<eos>", "{", "}", "\"", ":", ",", "city", "Seoul", "days", "3", "name", "get_weather", "arguments"};
    tv.scores.assign(tv.tokens.size(), -1.0f);
    tv.types.assign(tv.tokens.size(), 1);
    tv.types[0] = 3;
    tv.bos_id = -1; tv.eos_id = 0; tv.add_bos = false;
    axd::tok::Tokenizer ttok(tv);
    auto ttrie = axd::spec::VocabByteTrie::build(ttok);

    axd::spec::JsonSchemaGrammar g_named(s_named, ttrie, {0});
    AXD_EXPECT(g_named.validate_complete_json(R"({"city":"Seoul","days":3})"), "Constrained Named tool schema accepts valid args");
    AXD_EXPECT(!g_named.validate_complete_json(R"({"city":"Seoul","days":"bad"})"), "Constrained Named tool schema rejects invalid arg type");

    axd::spec::JsonSchemaGrammar g_req(s_req1, ttrie, {0});
    AXD_EXPECT(g_req.validate_complete_json(R"({"name":"get_weather","arguments":{"city":"Seoul"}})"),
               "Constrained Required tool schema accepts valid {name, arguments}");

    const auto p_tag = axd::server::parse_generic_tool_calls(
        "Sure! <tool_call>{\"name\":\"calc\",\"arguments\":{\"expr\":\"2+2\"}}</tool_call>",
        {t1, t2}, axd::server::ToolChoiceMode::Auto);
    AXD_EXPECT(p_tag.size() == 1 && p_tag[0].name == "calc" && p_tag[0].arguments == R"({"expr":"2+2"})",
               "parse_generic_tool_calls parses <tool_call> JSON block");

    const auto p_raw = axd::server::parse_generic_tool_calls(
        R"({"city":"Busan","days":2})", {t1, t2}, axd::server::ToolChoiceMode::Named, "get_weather");
    AXD_EXPECT(p_raw.size() == 1 && p_raw[0].name == "get_weather" && p_raw[0].arguments == R"({"city":"Busan","days":2})",
               "parse_generic_tool_calls wraps forced Named raw JSON arguments");
  }

  std::printf(" [PASS] v0.7.0 Paged+Radix KV, LoRA GGUF, Split GGUF Shards, Gemma 4 PLE/Mask, Multi-GPU Plan, FP4-KV & Constrained Tools\n");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("Running AmpereXceed-Dense Host Unit Tests...\n");
  try {
    test_gemma4_31b_anatomy_and_planner();
    test_dual_tokenizer();
    test_avx2_fitq_pool_invariance();
    test_json_schema_grammar();
    test_fitq_sp_roundtrip_and_prose_detector();
    test_vision_preprocessing_and_geometry();
    test_dflash_shared_act_state();
    test_openai_server_protocol_and_chat();
    test_v051_planner_wddm_and_ampere();
    test_v051_muse_tool_calling_and_multiseq_parser();
    test_v051_quant_and_ref_regression();
    test_v051_tokenizer_and_json_schema_regression();
    test_v051_platform_utf8_and_mapped_file();
    test_dense_multimodel_rope_and_presets();
    test_universal_ggml_kquant_dequant();
    test_universal_rope_templates_and_think_parser();
    test_v070_commercial_features();
#if defined(AXD_HAVE_CUDA)
    test_specinfer_multibranch_unbiasedness();
    test_adaptive_relax_recycling_and_grammar_jump();
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[EXCEPTION] %s\n", e.what());
    ++g_fails;
  }
  if (g_fails == 0) {
    std::printf("ALL HOST TESTS PASSED (0 failures).\n");
    return 0;
  }
  std::fprintf(stderr, "%d host test failure(s).\n", g_fails);
  return 1;
}
