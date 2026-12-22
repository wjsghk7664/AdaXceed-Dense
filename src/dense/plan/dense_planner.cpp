#include "plan/dense_planner.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "core/error.h"

namespace axd::plan {

namespace {

// On Windows WDDM, `cudaMemGetInfo` reports per-process virtual WDDM quota even when other desktop
// processes hold 2+ GiB of physical GDDR6, risking silent WDDM paging over PCIe.
// Querying `nvml.dll` via PCI bus ID (`nvmlDeviceGetHandleByPciBusId_v2`) returns the TRUE physical
// free GDDR for the exact CUDA device (never mixing up CUDA vs NVML ordinals) and cleanly shuts down NVML.
uint64_t query_nvml_physical_free_vram(std::string_view pci_bus_id, int fallback_gpu_idx) {
#if defined(_WIN32)
  struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  HMODULE h = LoadLibraryW(L"nvml.dll");
  if (!h) {
    wchar_t pf[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", pf, MAX_PATH);
    if (n > 0 && n < MAX_PATH - 40) {
      std::wstring nvsmi = std::wstring(pf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
      h = LoadLibraryExW(nvsmi.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
  }
  if (!h) return 0;
  using FnInit = int (*)();
  using FnShutdown = int (*)();
  using FnGetByPci = int (*)(const char*, void**);
  using FnGetDev = int (*)(unsigned int, void**);
  using FnGetMem = int (*)(void*, NvmlMemory*);
  auto fn_init = reinterpret_cast<FnInit>(GetProcAddress(h, "nvmlInit_v2"));
  auto fn_shutdown = reinterpret_cast<FnShutdown>(GetProcAddress(h, "nvmlShutdown"));
  auto fn_by_pci = reinterpret_cast<FnGetByPci>(GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2"));
  auto fn_dev = reinterpret_cast<FnGetDev>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
  auto fn_mem = reinterpret_cast<FnGetMem>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
  uint64_t phys_free = 0;
  if (fn_init && fn_mem && fn_init() == 0) {
    void* dev = nullptr;
    bool got_dev = false;
    if (!pci_bus_id.empty() && fn_by_pci) {
      std::string pci_s(pci_bus_id);
      got_dev = (fn_by_pci(pci_s.c_str(), &dev) == 0 && dev != nullptr);
    }
    if (!got_dev && fn_dev) {
      got_dev = (fn_dev(static_cast<unsigned int>(std::max(0, fallback_gpu_idx)), &dev) == 0 && dev != nullptr);
    }
    NvmlMemory mem{};
    if (got_dev && fn_mem(dev, &mem) == 0) {
      phys_free = static_cast<uint64_t>(mem.free);
    }
    if (fn_shutdown) fn_shutdown();
  }
  FreeLibrary(h);
  return phys_free;
#else
  (void)pci_bus_id;
  (void)fallback_gpu_idx;
  return 0;
#endif
}

}  // namespace

uint64_t query_physical_free_vram_bytes(int gpu_idx, std::string_view pci_bus_id) {
  return query_nvml_physical_free_vram(pci_bus_id, gpu_idx);
}

HardwareEnvelope envelope_from_probe(const vx::probe::Result& pr, int gpu_idx) {
  HardwareEnvelope env;
  env.host_ram_avail_bytes = pr.mem.available > 0 ? pr.mem.available : pr.mem.total;

  // Deterministic Memory-Controller NUMA Node Selector:
  // On multi-die systems (e.g. Threadripper 2970WX: Nodes {0, 2} own local quad-channel DDR4 while Nodes {1, 3} have 0 local DRAM!),
  // select ALL NUMA nodes that physically own local DRAM (`max(mem_total, mem_free) > 512 MiB`) and count exact physical cores
  // on those DRAM dies (12 physical cores = 6 + 6 on {0, 2}), leaving SMT siblings free so main thread never preempts workers!
  std::unordered_set<int> dram_node_set;
  for (const auto& n : pr.mem.nodes) {
    if (std::max(n.mem_total, n.mem_free) > (512ull * 1024 * 1024) && !n.cpus.empty()) {
      env.active_numa_nodes.push_back(n.id);
      dram_node_set.insert(n.id);
    }
  }

  double sum_selected_nodes_bw = 0.0;
  int selected_workers = 0;
  if (!dram_node_set.empty()) {
    std::unordered_set<int> seen_phys;
    for (const auto& lc : pr.cpu.cpus) {
      if (lc.kind == vx::platform::CoreKind::Efficiency) continue;
      if (dram_node_set.count(lc.numa_node) == 0) continue;
      const int core_key = (lc.core >= 0) ? (lc.package * 65536 + lc.core) : lc.id;
      if (seen_phys.insert(core_key).second) ++selected_workers;
    }
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0 && dram_node_set.count(mb.node) > 0) {
        sum_selected_nodes_bw += mb.read_gbs;
      }
    }
  } else {
    double max_node_bw = 0.0;
    for (const auto& mb : pr.membw) {
      if (mb.node >= 0) max_node_bw = std::max(max_node_bw, mb.read_gbs);
    }
    if (max_node_bw > 1.0 && pr.membw.size() > 1) {
      for (const auto& mb : pr.membw) {
        if (mb.node >= 0 && mb.read_gbs >= max_node_bw * 0.72) {
          env.active_numa_nodes.push_back(mb.node);
          sum_selected_nodes_bw += mb.read_gbs;
          selected_workers += std::max(1, mb.threads);
        }
      }
    }
  }

  double all_bw = 0.0;
  for (const auto& mb : pr.worker_bw_curve) all_bw = std::max(all_bw, mb.read_gbs);
  for (const auto& mb : pr.membw) if (mb.node < 0) all_bw = std::max(all_bw, mb.read_gbs);

  const double raw_ram_bw = std::max(sum_selected_nodes_bw, all_bw);
  if (!env.active_numa_nodes.empty() && selected_workers > 0) {
    env.cpu_workers = selected_workers;
  } else {
    env.active_numa_nodes.clear();
    env.cpu_workers = std::max(1, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : 8);
  }
  env.cpu_total_phys_cores = std::max(env.cpu_workers, pr.cpu.physical_cores > 0 ? pr.cpu.physical_cores : env.cpu_workers);
  // Under concurrent PCIe H2D DMA (~13 GB/s sharing DDR4 channels with CPU cores!), net concurrent Dual-NUMA
  // `vpmaddubsw` INT8 AVX2 read rate is ~66% of unloaded raw DRAM stream BW (~35 GB/s on 2970WX {0,2}).
  env.cpu_avx2_bw_gbs = std::max(18.0, (raw_ram_bw > 5.0 ? raw_ram_bw : 50.0) * 0.66);

  const vx::probe::GpuInfo* found_gpu = nullptr;
  for (const auto& g : pr.gpus) {
    if (g.index == gpu_idx) { found_gpu = &g; break; }
  }
  if (!found_gpu && gpu_idx >= 0 && static_cast<size_t>(gpu_idx) < pr.gpus.size()) {
    found_gpu = &pr.gpus[gpu_idx];
  }
  if (!found_gpu && !pr.gpus.empty()) {
    found_gpu = &pr.gpus[0];
  }
  int resolved_gpu_idx = gpu_idx;
  if (found_gpu) {
    const auto& g = *found_gpu;
    resolved_gpu_idx = g.index;
    env.gpu_name = std::format("{} (sm_{}{})", g.name, g.cc_major, g.cc_minor);
    env.cc_major = g.cc_major;
    env.cc_minor = g.cc_minor;
    env.is_wddm = (g.driver_model == "WDDM");
    env.vram_total_bytes = g.vram_total;
    env.vram_free_bytes = g.vram_free > 0 ? g.vram_free : static_cast<uint64_t>(g.vram_total * 0.94);
    const uint64_t nvml_free = query_nvml_physical_free_vram(g.pci_bus_id, g.index);
    if (nvml_free > 0 && nvml_free < env.vram_free_bytes) {
      env.vram_free_bytes = nvml_free;
    }
    // Note: Do NOT subtract a second WDDM margin here — `build_split_plan` applies the single physical
    // `opts.wddm_margin_bytes` guard above `env.vram_free_bytes` (fixes prior double-counted -1856 MiB loss!).
  }
  for (const auto& lk : pr.links) {
    if (lk.gpu == resolved_gpu_idx) {
      if (lk.hbm_gbs > 10.0) env.gddr_bw_gbs = lk.hbm_gbs;
      if (lk.h2d_gbs > 1.0) env.pcie_h2d_bw_gbs = lk.h2d_gbs;
      break;
    }
  }
  return env;
}

HardwareEnvelope make_preset_card(std::string_view slug) {
  HardwareEnvelope e;
  if (slug == "v100-16g" || slug == "v100") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 830.0;  // Practical sustained HBM2 BW on V100 SXM2 (900 GB/s peak)
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 65.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-pcie-16g") {
    e.gpu_name = "NVIDIA Tesla V100-PCIE-16GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15950ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 16;
  } else if (slug == "v100-32g") {
    e.gpu_name = "NVIDIA Tesla V100-SXM2-32GB (sm_70, HBM2 900 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31800ull * 1024 * 1024;
    e.gddr_bw_gbs = 835.0;
    e.pcie_h2d_bw_gbs = 12.8;
    e.cpu_avx2_bw_gbs = 70.0;
    e.cpu_workers = 16;
  } else if (slug == "t4-16g") {
    e.gpu_name = "NVIDIA Tesla T4 16GB (sm_75, GDDR6 320 GB/s)";
    e.cc_major = 7;
    e.cc_minor = 5;
    e.is_wddm = false;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15700ull * 1024 * 1024;
    e.gddr_bw_gbs = 295.0;
    e.pcie_h2d_bw_gbs = 12.5;
    e.cpu_avx2_bw_gbs = 55.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3060-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 3060 12GB (sm_86, PCIe 3.0/4.0)";
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11500ull * 1024 * 1024;
    e.gddr_bw_gbs = 328.0;
    e.pcie_h2d_bw_gbs = 13.0;
    e.cpu_avx2_bw_gbs = 50.0;
    e.cpu_workers = 12;
    e.active_numa_nodes = {0, 2};
  } else if (slug == "rtx3070-8g" || slug == "rtx3060ti-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 3070 8GB (sm_86, PCIe 4.0)";
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 415.0;
    e.pcie_h2d_bw_gbs = 24.0;
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3080-10g") {
    e.gpu_name = "NVIDIA GeForce RTX 3080 10GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 10ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 9450ull * 1024 * 1024;
    e.gddr_bw_gbs = 690.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx3090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 3090 24GB (sm_86, GDDR6X)";
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 850.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else if (slug == "a100-80g") {
    e.gpu_name = "NVIDIA A100-SXM4-80GB (sm_80, HBM2e)";
    e.cc_major = 8;
    e.cc_minor = 0;
    e.is_wddm = false;
    e.vram_total_bytes = 80ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 79200ull * 1024 * 1024;
    e.gddr_bw_gbs = 1935.0;
    e.pcie_h2d_bw_gbs = 26.0;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx4060-8g") {
    e.gpu_name = "NVIDIA GeForce RTX 4060 8GB (sm_89, GDDR6, 24MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 8ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 7550ull * 1024 * 1024;
    e.gddr_bw_gbs = 250.0;
    e.pcie_h2d_bw_gbs = 12.5;  // PCIe Gen4 x8
    e.cpu_avx2_bw_gbs = 54.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4060ti-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 4060 Ti 16GB (sm_89, GDDR6, 32MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 268.0;
    e.pcie_h2d_bw_gbs = 12.5;  // PCIe Gen4 x8
    e.cpu_avx2_bw_gbs = 58.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4070-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 4070 12GB (sm_89, GDDR6X, 36MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11400ull * 1024 * 1024;
    e.gddr_bw_gbs = 465.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4070s-12g" || slug == "rtx4070super-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 4070 Super 12GB (sm_89, GDDR6X, 48MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11400ull * 1024 * 1024;
    e.gddr_bw_gbs = 470.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 60.0;
    e.cpu_workers = 12;
  } else if (slug == "rtx4070tis-16g" || slug == "rtx4070tisuper-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 4070 Ti Super 16GB (sm_89, GDDR6X, 48MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 620.0;
    e.pcie_h2d_bw_gbs = 24.5;
    e.cpu_avx2_bw_gbs = 62.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx4080-16g" || slug == "rtx4080s-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 4080 Super 16GB (sm_89, GDDR6X, 64MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 685.0;
    e.pcie_h2d_bw_gbs = 25.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx4090-24g") {
    e.gpu_name = "NVIDIA GeForce RTX 4090 24GB (sm_89, GDDR6X, 72MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.vram_total_bytes = 24ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 23000ull * 1024 * 1024;
    e.gddr_bw_gbs = 960.0;
    e.pcie_h2d_bw_gbs = 25.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "l40s-48g") {
    e.gpu_name = "NVIDIA L40S 48GB (sm_89, GDDR6, 96MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.is_wddm = false;
    e.vram_total_bytes = 48ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 47200ull * 1024 * 1024;
    e.gddr_bw_gbs = 810.0;
    e.pcie_h2d_bw_gbs = 25.5;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx6000ada-48g") {
    e.gpu_name = "NVIDIA RTX 6000 Ada 48GB (sm_89, GDDR6 ECC, 96MB L2)";
    e.cc_major = 8;
    e.cc_minor = 9;
    e.is_wddm = false;
    e.vram_total_bytes = 48ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 47200ull * 1024 * 1024;
    e.gddr_bw_gbs = 890.0;
    e.pcie_h2d_bw_gbs = 25.5;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5070-12g") {
    e.gpu_name = "NVIDIA GeForce RTX 5070 12GB (sm_120a, GDDR7)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.vram_total_bytes = 12ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 11400ull * 1024 * 1024;
    e.gddr_bw_gbs = 672.0;
    e.pcie_h2d_bw_gbs = 32.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5080-16g") {
    e.gpu_name = "NVIDIA GeForce RTX 5080 16GB (sm_120a, GDDR7)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.vram_total_bytes = 16ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 15200ull * 1024 * 1024;
    e.gddr_bw_gbs = 960.0;
    e.pcie_h2d_bw_gbs = 45.0;
    e.cpu_avx2_bw_gbs = 64.0;
    e.cpu_workers = 16;
  } else if (slug == "rtx5090-32g") {
    e.gpu_name = "NVIDIA GeForce RTX 5090 32GB (sm_120a, GDDR7)";
    e.cc_major = 12;
    e.cc_minor = 0;
    e.vram_total_bytes = 32ull * 1024 * 1024 * 1024;
    e.vram_free_bytes = 31000ull * 1024 * 1024;
    e.gddr_bw_gbs = 1792.0;
    e.pcie_h2d_bw_gbs = 50.0;
    e.cpu_avx2_bw_gbs = 80.0;
    e.cpu_workers = 16;
  } else {
    vx::fail("make_preset_card: unknown card '{}' (expected v100-16g, v100-32g, t4-16g, rtx3060-12g, rtx3070-8g, rtx3080-10g, rtx3090-24g, a100-80g, rtx4090-24g, rtx5070-12g, rtx5080-16g, rtx5090-32g)", slug);
  }
  return e;
}

SplitPlan build_split_plan(const model::DenseModelSpec& m, const HardwareEnvelope& hw, const PlanOptions& opts) {
  SplitPlan p;
  p.hw = hw;
  p.opts = opts;
  p.layers.resize(m.n_layer);

  // 1. Strict physical GDDR6 WDDM safety margin (prevents Windows WDDM from silently paging weights to PCIe shared RAM!).
  const uint64_t margin = hw.is_wddm ? opts.wddm_margin_bytes : (256ull * 1024 * 1024);
  const uint64_t cap_total = (hw.vram_total_bytes > margin) ? (hw.vram_total_bytes - margin) : 0;
  const uint64_t free_safe = (hw.vram_free_bytes > margin) ? (hw.vram_free_bytes - margin) : (hw.vram_free_bytes / 2);
  p.usable_vram_budget = std::min(cap_total, free_safe);

  // 2. Exact per-layer KV Cache sizing matching HybridDenseEngine / Fitq1EngineBackend allocations (`2 * kv_dim` per layer).
  //    FP4-KV (NVFP4-E2M1 + FWHT-32 + 1 fp16 scale / 32 dims) = 0.5625 B/elem (-45.5% vs INT8, -71.9% vs FP16!).
  const double elem_bytes = opts.kv_fp4 ? 0.5625 : (opts.kv_fp8_or_q8 ? 1.03125 : 2.0);
  uint64_t kv_opt = 0;
  uint64_t kv_naive = 0;
  const int ctx = std::max(64, opts.max_context);
  const int slots = std::clamp(opts.max_slots, 1, 32);
  const int spec_pad = std::max(32, opts.spec_window_m) + 8;  // matches kMaxSpecWindow (32) + 8
  if (slots > 1 && opts.paged_kv_pool_tokens > 0) {
    const int pool_toks = std::max(ctx, opts.paged_kv_pool_tokens);
    p.paged_kv_global_blocks = (pool_toks + 15) / 16;
    p.paged_kv_swa_blocks = (pool_toks + 15) / 16;
  }
  std::vector<uint64_t> layer_kv_bytes(static_cast<size_t>(m.n_layer), 0);
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    kv_naive += static_cast<uint64_t>(ctx) * 2ull * ls.kv_dim() * 2ull * static_cast<uint64_t>(slots);

    uint64_t layer_tok_rows = 0;
    if (slots > 1 && opts.paged_kv_pool_tokens > 0) {
      const int pool_blks = ls.is_sliding ? p.paged_kv_swa_blocks : p.paged_kv_global_blocks;
      layer_tok_rows = static_cast<uint64_t>(pool_blks) * 16ull + static_cast<uint64_t>(slots) * static_cast<uint64_t>(spec_pad);
    } else {
      const int eff_tokens = ls.is_sliding
                                 ? (ls.sliding_window + 512 + spec_pad)
                                 : (ctx + spec_pad);
      layer_tok_rows = static_cast<uint64_t>(eff_tokens) * static_cast<uint64_t>(slots);
    }
    const uint64_t lkv = static_cast<uint64_t>(std::ceil(static_cast<double>(layer_tok_rows) * 2.0 * ls.kv_dim() * elem_bytes));
    layer_kv_bytes[static_cast<size_t>(l)] = lkv;
    kv_opt += lkv;
  }
  p.kv_cache_vram_bytes = kv_opt;
  p.naive_kv_cache_bytes = kv_naive;

  // 3. Exact Activation + Prefill/DMA Staging Workspace:
  uint64_t max_l_ffn = 0;
  for (uint64_t fb : m.layer_ffn_bytes) max_l_ffn = std::max(max_l_ffn, fb);
  const uint64_t batch_ws_extra = (slots > 1) ? (128ull * 1024 * 1024) : 0ull;
  const uint64_t core_stage_ws =
      (m.is_fitq1_container ? (368ull * 1024 * 1024) : (224ull * 1024 * 1024)) + batch_ws_extra;
  const uint64_t base_ws = core_stage_ws + opts.vision_vram_bytes;
  p.drafter_vram_bytes = (opts.spec_window_m > 1) ? opts.drafter_vram_bytes : 0;

  // Build per-device descriptors & independent RankRoutes (supports homogeneous, intra-arch, and cross-arch multi-GPU!).
  const bool multi_gpu = (opts.devices.size() > 1 && m.n_layer >= static_cast<int>(opts.devices.size()));
  const size_t ng = multi_gpu ? opts.devices.size() : 1u;
  std::vector<DeviceHint> devs(ng);
  std::vector<uint64_t> dev_usable(ng, p.usable_vram_budget);
  std::vector<vx::arch::RankRoute> rank_routes;
  rank_routes.reserve(ng);

  if (!multi_gpu) {
    devs[0].device = opts.devices.empty() ? 0 : opts.devices[0];
    devs[0].name = hw.gpu_name;
    devs[0].cc_major = hw.cc_major;
    devs[0].cc_minor = hw.cc_minor;
    devs[0].is_wddm = hw.is_wddm;
    devs[0].vram_total_bytes = hw.vram_total_bytes;
    devs[0].vram_free_bytes = hw.vram_free_bytes;
    devs[0].gddr_bw_gbs = std::max(10.0, hw.gddr_bw_gbs);
    rank_routes.push_back(vx::arch::resolve_rank_route(
        vx::arch::ModelFamily::Dense, 0, devs[0].device, devs[0].cc_major, devs[0].cc_minor,
        devs[0].sm_count, 0, devs[0].vram_total_bytes, devs[0].gddr_bw_gbs, devs[0].name));
  } else {
    uint64_t total_multi_vram = 0;
    for (size_t g = 0; g < ng; ++g) {
      DeviceHint dh{};
      dh.device = opts.devices[g];
      dh.name = hw.gpu_name;
      dh.cc_major = hw.cc_major;
      dh.cc_minor = hw.cc_minor;
      dh.is_wddm = hw.is_wddm;
      dh.vram_total_bytes = hw.vram_total_bytes;
      dh.vram_free_bytes = hw.vram_free_bytes;
      dh.gddr_bw_gbs = std::max(10.0, hw.gddr_bw_gbs);
      if (g < opts.device_hints.size()) {
        const auto& h = opts.device_hints[g];
        if (!h.name.empty()) dh.name = h.name;
        if (h.cc_major > 0) { dh.cc_major = h.cc_major; dh.cc_minor = h.cc_minor; }
        if (h.sm_count > 0) dh.sm_count = h.sm_count;
        dh.is_wddm = h.is_wddm;
        if (h.vram_total_bytes > 0) dh.vram_total_bytes = h.vram_total_bytes;
        if (h.vram_free_bytes > 0) dh.vram_free_bytes = h.vram_free_bytes;
        if (h.gddr_bw_gbs > 0.0) dh.gddr_bw_gbs = h.gddr_bw_gbs;
      } else if (g < opts.device_vram_free_bytes.size() && opts.device_vram_free_bytes[g] > 0) {
        dh.vram_free_bytes = opts.device_vram_free_bytes[g];
        dh.vram_total_bytes = dh.vram_free_bytes;
        uint64_t max_listed_vram = dh.vram_free_bytes;
        for (uint64_t v : opts.device_vram_free_bytes) max_listed_vram = std::max(max_listed_vram, v);
        if (max_listed_vram > 0 && dh.vram_free_bytes < max_listed_vram) {
          // Without explicit DeviceHints, scale estimated GDDR BW sublinearly with VRAM tier
          // (e.g. 12 GB 192-bit card paired with 24 GB 384-bit card -> ~0.64x BW).
          const double v_ratio = static_cast<double>(dh.vram_free_bytes) / static_cast<double>(max_listed_vram);
          dh.gddr_bw_gbs = std::max(64.0, std::max(10.0, hw.gddr_bw_gbs) * std::pow(v_ratio, 0.65));
        }
      }
      const uint64_t mg = dh.is_wddm ? opts.wddm_margin_bytes : (256ull * 1024 * 1024);
      const uint64_t ct = (dh.vram_total_bytes > mg) ? (dh.vram_total_bytes - mg) : 0;
      const uint64_t fs = (dh.vram_free_bytes > mg) ? (dh.vram_free_bytes - mg) : (dh.vram_free_bytes / 2);
      dev_usable[g] = std::min(ct > 0 ? ct : fs, fs);
      total_multi_vram += dev_usable[g];
      devs[g] = dh;
      rank_routes.push_back(vx::arch::resolve_rank_route(
          vx::arch::ModelFamily::Dense, static_cast<int>(g), dh.device, dh.cc_major, dh.cc_minor,
          dh.sm_count, 0, dh.vram_total_bytes, dh.gddr_bw_gbs, dh.name));
    }
    p.usable_vram_budget = total_multi_vram;
  }
  p.route_summary = vx::arch::summarize_cluster_routes(std::move(rank_routes));

  // Assign contiguous layers across GPUs (Heterogeneous 2-Pass Capacity x Bandwidth DP or explicit --gpu-share).
  p.layer_device.assign(static_cast<size_t>(m.n_layer), devs[0].device);
  std::vector<int> layer_owner_stage(static_cast<size_t>(m.n_layer), 0);
  std::vector<int> stage_l_begin(ng, 0), stage_l_end(ng, m.n_layer);

  if (multi_gpu) {
    const int NL = m.n_layer;
    const uint64_t head_and_norms_est = m.bytes_head + m.bytes_norms;
    bool explicit_share_ok = (opts.gpu_share.size() == ng);
    double share_sum = 0.0;
    if (explicit_share_ok) {
      for (double s : opts.gpu_share) {
        if (!std::isfinite(s) || s <= 0.0) { explicit_share_ok = false; break; }
        share_sum += s;
      }
    }

    if (explicit_share_ok && share_sum > 0.0) {
      int assigned = 0;
      for (size_t g = 0; g < ng; ++g) {
        const int end_l = (g + 1 == ng)
                              ? NL
                              : std::clamp(assigned + std::max(1, static_cast<int>(std::llround(
                                              static_cast<double>(NL) * (opts.gpu_share[g] / share_sum)))),
                                           assigned + 1,
                                           NL - static_cast<int>(ng - 1 - g));
        stage_l_begin[g] = assigned;
        stage_l_end[g] = end_l;
        assigned = end_l;
      }
    } else {
      // Prefix sums for O(1) slice cost queries inside DP.
      std::vector<uint64_t> pref_kv(static_cast<size_t>(NL + 1), 0);
      std::vector<uint64_t> pref_wt(static_cast<size_t>(NL + 1), 0);
      for (int l = 0; l < NL; ++l) {
        pref_kv[static_cast<size_t>(l + 1)] = pref_kv[static_cast<size_t>(l)] + layer_kv_bytes[static_cast<size_t>(l)];
        pref_wt[static_cast<size_t>(l + 1)] = pref_wt[static_cast<size_t>(l)] + m.layer_attn_bytes[l] + m.layer_ffn_bytes[l];
      }

      auto run_hetero_dp = [&](bool require_full_vram) -> std::vector<int> {
        struct DpSt { double obj = std::numeric_limits<double>::infinity(); double sum_ms = 0.0; double max_ms = 0.0; int prev = -1; };
        std::vector<std::vector<DpSt>> dp(ng + 1, std::vector<DpSt>(static_cast<size_t>(NL + 1)));
        dp[0][0] = {0.0, 0.0, 0.0, -1};
        const double pcie_bw = std::max(4.0, hw.pcie_h2d_bw_gbs);

        for (size_t k = 1; k <= ng; ++k) {
          const size_t g = k - 1;
          const bool is_first = (g == 0);
          const bool is_last = (k == ng);
          const uint64_t fixed_extra = core_stage_ws + (is_first ? opts.vision_vram_bytes : 0ull) +
                                       (is_last ? (head_and_norms_est + p.drafter_vram_bytes) : 0ull);
          const double bw_g = std::max(10.0, devs[g].gddr_bw_gbs);
          for (int j = static_cast<int>(k); j <= NL - static_cast<int>(ng - k); ++j) {
            for (int i = static_cast<int>(k - 1); i < j; ++i) {
              if (!std::isfinite(dp[k - 1][static_cast<size_t>(i)].obj)) continue;
              const uint64_t kv_g = pref_kv[static_cast<size_t>(j)] - pref_kv[static_cast<size_t>(i)];
              const uint64_t wt_g = pref_wt[static_cast<size_t>(j)] - pref_wt[static_cast<size_t>(i)];
              const uint64_t need_fixed = kv_g + fixed_extra;
              if (need_fixed > dev_usable[g]) continue;
              const uint64_t rem_g = dev_usable[g] - need_fixed;
              if (require_full_vram && wt_g > rem_g) continue;

              const uint64_t res_wt = std::min(wt_g, rem_g);
              const uint64_t spill_wt = (wt_g > rem_g) ? (wt_g - rem_g) : 0ull;
              const double stage_ms = (static_cast<double>(res_wt + (is_last ? head_and_norms_est : 0ull)) / 1e9) / bw_g * 1000.0 +
                                      (static_cast<double>(spill_wt) / 1e9) / pcie_bw * 1000.0;
              const auto& prev = dp[k - 1][static_cast<size_t>(i)];
              const double n_sum = prev.sum_ms + stage_ms;
              const double n_max = std::max(prev.max_ms, stage_ms);
              // Balance pipeline stage latency (0.75 * max * K) + total decode latency (0.25 * sum):
              const double n_obj = 0.75 * n_max * static_cast<double>(k) + 0.25 * n_sum;
              if (n_obj < dp[k][static_cast<size_t>(j)].obj) {
                dp[k][static_cast<size_t>(j)] = {n_obj, n_sum, n_max, i};
              }
            }
          }
        }
        if (!std::isfinite(dp[ng][static_cast<size_t>(NL)].obj)) return {};
        std::vector<int> cuts(ng + 1, 0);
        cuts[ng] = NL;
        int cur = NL;
        for (size_t k = ng; k >= 1; --k) {
          cur = dp[k][static_cast<size_t>(cur)].prev;
          cuts[k - 1] = cur;
        }
        return cuts;
      };

      std::vector<int> cuts = run_hetero_dp(/*require_full_vram=*/true);
      if (cuts.empty()) cuts = run_hetero_dp(/*require_full_vram=*/false);
      if (cuts.size() == ng + 1) {
        for (size_t g = 0; g < ng; ++g) {
          stage_l_begin[g] = cuts[g];
          stage_l_end[g] = cuts[g + 1];
        }
      } else {
        // Capacity-weighted proportional fallback if even fixed reservations are extremely tight.
        std::vector<double> w_share(ng, 1.0);
        double w_sum = 0.0;
        for (size_t g = 0; g < ng; ++g) {
          w_share[g] = std::max(1.0, static_cast<double>(dev_usable[g]) * std::sqrt(std::max(10.0, devs[g].gddr_bw_gbs)));
          w_sum += w_share[g];
        }
        int assigned = 0;
        for (size_t g = 0; g < ng; ++g) {
          const int end_l = (g + 1 == ng)
                                ? NL
                                : std::clamp(assigned + std::max(1, static_cast<int>(std::llround(
                                                static_cast<double>(NL) * (w_share[g] / w_sum)))),
                                             assigned + 1,
                                             NL - static_cast<int>(ng - 1 - g));
          stage_l_begin[g] = assigned;
          stage_l_end[g] = end_l;
          assigned = end_l;
        }
      }
    }

    for (size_t g = 0; g < ng; ++g) {
      for (int l = stage_l_begin[g]; l < stage_l_end[g]; ++l) {
        p.layer_device[static_cast<size_t>(l)] = devs[g].device;
        layer_owner_stage[static_cast<size_t>(l)] = static_cast<int>(g);
      }
    }
  }

  // Per-stage independent VRAM budgets (eliminates lumped-pool silent OOM on smaller heterogeneous GPUs!).
  const uint64_t head_and_norms = m.bytes_head + m.bytes_norms;
  std::vector<uint64_t> stage_kv(ng, 0);
  std::vector<uint64_t> stage_ws(ng, 0);
  std::vector<uint64_t> stage_wt_total(ng, 0);
  std::vector<uint64_t> dev_rem(ng, 0);
  uint64_t total_ws_sum = 0;
  uint64_t total_pp_sum = 0;

  for (size_t g = 0; g < ng; ++g) {
    const bool is_first = (g == 0);
    const bool is_last = (g + 1 == ng);
    uint64_t kv_g = 0, wt_g = 0, max_ffn_g = 0;
    for (int l = stage_l_begin[g]; l < stage_l_end[g]; ++l) {
      kv_g += layer_kv_bytes[static_cast<size_t>(l)];
      wt_g += m.layer_attn_bytes[l] + m.layer_ffn_bytes[l];
      max_ffn_g = std::max(max_ffn_g, m.layer_ffn_bytes[l]);
    }
    stage_kv[g] = kv_g;
    stage_wt_total[g] = wt_g;
    const uint64_t ws_base_g = core_stage_ws + (is_first ? opts.vision_vram_bytes : 0ull);
    const uint64_t draft_g = is_last ? p.drafter_vram_bytes : 0ull;
    const uint64_t head_g = is_last ? head_and_norms : 0ull;
    const bool fits_all_g = (kv_g + ws_base_g + draft_g + head_g + wt_g <= dev_usable[g]);
    const uint64_t pp_g = (!fits_all_g)
                              ? std::min<uint64_t>(360ull * 1024 * 1024, max_ffn_g * 3 + 16ull * 1024 * 1024)
                              : 0ull;
    stage_ws[g] = ws_base_g + pp_g;
    total_ws_sum += stage_ws[g];
    total_pp_sum += pp_g;

    if (kv_g + stage_ws[g] > dev_usable[g]) {
      vx::fail("dense_planner: GPU {} (stage {}) KV cache + workspace ({:.2f} GiB) exceeds usable VRAM ({:.2f} GiB)",
               devs[g].device, g, (kv_g + stage_ws[g]) / 1073741824.0, dev_usable[g] / 1073741824.0);
    }
    dev_rem[g] = dev_usable[g] - (kv_g + stage_ws[g]);
    if (is_last && p.drafter_vram_bytes > 0) {
      if (dev_rem[g] >= p.drafter_vram_bytes) {
        dev_rem[g] -= p.drafter_vram_bytes;
      } else {
        p.drafter_vram_bytes = 0;
      }
    }
  }
  p.dma_pingpong_vram_bytes = total_pp_sum;
  p.workspace_vram_bytes = total_ws_sum;
  p.host_embd_ple_bytes = m.bytes_embd + m.bytes_ple_ram;

  auto consume_dev_vram = [&](size_t g, uint64_t need) -> bool {
    if (dev_rem[g] >= need) {
      dev_rem[g] -= need;
      return true;
    }
    return false;
  };

  // Pin Head + Norms on the terminal stage (stage ng - 1), and All Attention layers on their owning GPU.
  const size_t last_stage = ng - 1;
  if (consume_dev_vram(last_stage, head_and_norms)) {
    p.pinned_head_vram_bytes = head_and_norms;
  } else {
    p.pinned_head_vram_bytes = m.bytes_norms;
    consume_dev_vram(last_stage, std::min(dev_rem[last_stage], m.bytes_norms));
    p.host_avx2_ram_bytes += m.bytes_head;
  }

  std::vector<int> attn_order;
  for (int l = 0; l < m.n_layer; ++l) if (!m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l = 0; l < m.n_layer; ++l) if (m.layers[l].is_sliding) attn_order.push_back(l);
  for (int l : attn_order) {
    const size_t g = static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)]);
    if (consume_dev_vram(g, m.layer_attn_bytes[l])) {
      p.layers[l].attn_in_vram = true;
      p.pinned_attn_vram_bytes += m.layer_attn_bytes[l];
      ++p.attn_layers_in_vram;
    } else {
      p.layers[l].attn_in_vram = false;
      p.host_avx2_ram_bytes += m.layer_attn_bytes[l];
    }
  }

  // 4. Hybrid FFN split across VRAM, Async PCIe DMA (GPU), and Dual-NUMA INT8-AVX2 (CPU, FITQ-128 & FITQ 1.0).
  // Non-FITQ types (e.g. VTQ, K-quants) lack pre-unpacked INT8 AVX2 CPU kernels and fall back to scalar dequant on CPU,
  // so route 100% of spilled non-FITQ blocks through fast GPU PCIe DMA slabs instead of scalar CPU offload!
  bool all_layers_gated = true;
  bool all_fitq1_packed = true;
  for (int l = 0; l < m.n_layer; ++l) {
    if (!m.layers[l].has_ffn_gate) all_layers_gated = false;
    const uint32_t ft = m.layers[l].eff_ffn_down_type();
    if (!(ft >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
          ft <= static_cast<uint32_t>(vx::GgmlType::FITQ_T5))) {
      all_fitq1_packed = false;
    }
  }
  const bool ffn_is_fitq = all_layers_gated &&
                           ((m.is_fitq1_container && all_fitq1_packed) ||
                            (!m.is_fitq1_container &&
                             m.ffn_type >= static_cast<uint32_t>(vx::GgmlType::FITQ_T2) &&
                             m.ffn_type <= static_cast<uint32_t>(vx::GgmlType::FITQ_T5)));
  const bool allow_cpu_ffn = opts.enable_cpu_avx2_overlap && (ffn_is_fitq || !opts.enable_pcie_dma_overlap);
  const double skip_r = (!m.is_fitq1_container && ffn_is_fitq && m.act == model::ActKind::GeGLU)
                            ? std::clamp(opts.cpu_geglu_skip_ratio, 0.0, 0.85)
                            : 0.0;
  const bool use_vram_gate_router = allow_cpu_ffn && (skip_r > 0.01);

  std::vector<int> layer_eff_align(static_cast<size_t>(m.n_layer), 1);
  std::vector<bool> layer_atomic_unsplit(static_cast<size_t>(m.n_layer), false);
  int64_t total_blocks_all = 0;
  for (int l = 0; l < m.n_layer; ++l) {
    const auto& ls = m.layers[l];
    p.layers[l].layer_idx = l;
    int eff_align = std::max(1, ls.ffn_slice_align_blocks128);
    if (!m.is_fitq1_container) {
      const auto dinfo = vx::ggml_type_info(ls.eff_ffn_down_type());
      if (dinfo && dinfo->block_elems == 256) {
        eff_align = std::lcm(eff_align, 2);
      }
    }
    const bool splittable = (ls.n_ff >= 128 * eff_align) && ((ls.n_ff % (128 * eff_align)) == 0) &&
                            (!m.is_fitq1_container || all_fitq1_packed);
    layer_eff_align[static_cast<size_t>(l)] = eff_align;
    layer_atomic_unsplit[static_cast<size_t>(l)] = !splittable;
    if (splittable) {
      p.layers[l].total_ffn_blocks128 = ls.n_ff / 128;
      total_blocks_all += p.layers[l].total_ffn_blocks128;
    } else {
      p.layers[l].total_ffn_blocks128 = std::max(1, (ls.n_ff + 127) / 128);
      total_blocks_all += p.layers[l].total_ffn_blocks128;
    }
  }

  // Effective CPU read throughput (accounting for pre-unpacked zero-decode INT8/uint8 weights in DDR4 vs compressed FITQ over PCIe!):
  double avg_fitq_blk_b = 50.0;
  if (total_blocks_all > 0 && m.n_embd > 0) {
    avg_fitq_blk_b = static_cast<double>(m.bytes_ffn_total) /
                     (3.0 * static_cast<double>(total_blocks_all) * static_cast<double>(m.n_embd));
  }
  const bool can_unpack_i8 = ffn_is_fitq && (hw.host_ram_avail_bytes > (12ull * 1024 * 1024 * 1024));
  const double unpack_ratio = can_unpack_i8
                                  ? ((m.is_fitq1_container ? 128.0 : 132.0) / std::max(34.0, avg_fitq_blk_b))
                                  : 1.0;

  // When a dedicated VRAM block drafter (e.g. DFlash `B = 16`, `drafter_vram_bytes > 512 MiB`) executes sustained `M = 16..32`
  // verification windows every round, `sm_86` IMMA Tensor Core compute over PCIe DMA remains M-invariant while AVX2 CPU
  // scales across ALL physical cores (`cpu_total_phys_cores`, e.g. 24 cores on 2970WX) with `MR=2` bias-free `u8` GEMM!
  const bool sustained_large_m = (p.drafter_vram_bytes >= (512ull * 1024 * 1024)) && (opts.spec_window_m >= 8);
  const double core_compute_boost =
      std::clamp(static_cast<double>(std::max(hw.cpu_total_phys_cores, hw.cpu_workers)) / std::max(1, hw.cpu_workers), 1.0, 2.0);
  // Calibrated on Threadripper 2970WX (22P convoy-free MR=2 u8 AVX2) + RTX 3060 (PCIe 3.0 x16 13.16 GB/s):
  // hits exact `DMA == Attention + CPU` overlap (~60% DMA on AR, ~83-84% DMA on FITQ 1.0 DFlash-2, ~65% on GGUF DFlash-2)!
  const double mr2_u8_boost = m.is_fitq1_container ? 0.45 : 1.00;
  const double batch_cpu_factor = sustained_large_m
                                      ? std::min(1.0, (core_compute_boost * mr2_u8_boost) /
                                                          (1.0 + 0.14 * static_cast<double>(std::min(opts.spec_window_m, 24) - 1)))
                                      : (m.is_fitq1_container ? 0.75 : ((opts.spec_window_m > 4) ? 0.92 : 1.0));
  const double m_cpu_eff = batch_cpu_factor * (use_vram_gate_router ? 0.68 : 1.0);
  const double active_frac = use_vram_gate_router ? (1.0 - skip_r) : 1.0;
  const double bw_dma = opts.enable_pcie_dma_overlap ? hw.pcie_h2d_bw_gbs : 0.0;
  const double cpu_bytes_factor = (use_vram_gate_router ? ((2.0 / 3.0) * active_frac) : 1.0) * unpack_ratio;
  const double eff_bw_cpu_logical = allow_cpu_ffn
                                        ? ((hw.cpu_avx2_bw_gbs * m_cpu_eff) / std::max(0.1, cpu_bytes_factor))
                                        : 0.0;
  const double auto_dma_share = (bw_dma + eff_bw_cpu_logical > 1e-6) ? (bw_dma / (bw_dma + eff_bw_cpu_logical)) : 0.0;
  const double dma_share = (opts.dma_share_override >= 0.0)
                               ? std::clamp(opts.dma_share_override, 0.0, 1.0)
                               : auto_dma_share;

  // Compute per-device FFN VRAM fraction independently so no single GPU can silently exceed its own budget!
  std::vector<uint64_t> stage_ffn_bytes(ng, 0);
  for (int l = 0; l < m.n_layer; ++l) {
    stage_ffn_bytes[static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)])] += m.layer_ffn_bytes[l];
  }
  std::vector<double> stage_vram_frac(ng, 1.0);
  for (size_t g = 0; g < ng; ++g) {
    if (stage_ffn_bytes[g] > dev_rem[g] && stage_ffn_bytes[g] > 0) {
      if (use_vram_gate_router) {
        const double gate_tax = (1.0 - dma_share) * (1.0 / 3.0);
        const double rhs = static_cast<double>(dev_rem[g]) / static_cast<double>(stage_ffn_bytes[g]);
        stage_vram_frac[g] = std::clamp((rhs - gate_tax) / std::max(1e-6, 1.0 - gate_tax), 0.0, 1.0);
      } else {
        stage_vram_frac[g] = std::clamp(static_cast<double>(dev_rem[g]) / static_cast<double>(stage_ffn_bytes[g]), 0.0, 1.0);
      }
    }
  }

  int64_t vram_blks_sum = 0, dma_blks_sum = 0, cpu_blks_sum = 0;
  uint64_t max_single_layer_dma = 0;

  for (int l = 0; l < m.n_layer; ++l) {
    const size_t g = static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)]);
    uint64_t& rem_vram = dev_rem[g];
    const double vram_frac = stage_vram_frac[g];
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const int align = layer_eff_align[static_cast<size_t>(l)];
    if (layer_atomic_unsplit[static_cast<size_t>(l)]) {
      const uint64_t fbytes = m.layer_ffn_bytes[l];
      const int nff = m.layers[l].n_ff;
      if (fbytes <= rem_vram) {
        rem_vram -= fbytes;
        lp.vram_ffn_blocks128 = tot;
        lp.vram_neurons_override = nff;
        lp.dma_neurons_override = 0;
        lp.cpu_neurons_override = 0;
        p.static_ffn_vram_bytes += fbytes;
        vram_blks_sum += tot;
      } else if (opts.enable_pcie_dma_overlap && !m.is_fitq1_container) {
        lp.dma_ffn_blocks128 = tot;
        lp.vram_neurons_override = 0;
        lp.dma_neurons_override = nff;
        lp.cpu_neurons_override = 0;
        p.host_pinned_dma_bytes += fbytes;
        max_single_layer_dma = std::max(max_single_layer_dma, fbytes);
        dma_blks_sum += tot;
      } else {
        lp.cpu_ffn_blocks128 = tot;
        lp.vram_neurons_override = 0;
        lp.dma_neurons_override = 0;
        lp.cpu_neurons_override = nff;
        p.host_avx2_ram_bytes += fbytes;
        p.host_avx2_active_bytes += fbytes;
        cpu_blks_sum += tot;
      }
      continue;
    }
    const uint64_t b_per_blk = (tot > 0) ? (m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b_per_blk = b_per_blk / 3;

    int v_blk = (static_cast<int>(std::floor(tot * vram_frac + 1e-9)) / align) * align;
    int over = tot - v_blk;
    int d_blk = 0, c_blk = 0;
    if (over > 0) {
      if (opts.enable_pcie_dma_overlap && allow_cpu_ffn) {
        const int max_d_aligned = (over / align) * align;
        d_blk = std::clamp(static_cast<int>(std::nearbyint((over * dma_share) / align)) * align, 0, max_d_aligned);
        c_blk = over - d_blk;
      } else if (opts.enable_pcie_dma_overlap) {
        d_blk = over;
      } else {
        c_blk = over;
      }
    }

    uint64_t vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                           (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    while (v_blk > 0 && vram_need_l > rem_vram) {
      const int step = std::min(v_blk, align);
      v_blk -= step;
      if (opts.enable_pcie_dma_overlap && !allow_cpu_ffn) d_blk += step;
      else c_blk += step;
      vram_need_l = static_cast<uint64_t>(v_blk) * b_per_blk +
                    (use_vram_gate_router ? static_cast<uint64_t>(c_blk) * gate_b_per_blk : 0ull);
    }
    const bool gate_fits = (vram_need_l <= rem_vram);
    if (gate_fits) {
      rem_vram -= vram_need_l;
      lp.cpu_gate_in_vram = (use_vram_gate_router && c_blk > 0);
    } else {
      const uint64_t plain_v = static_cast<uint64_t>(v_blk) * b_per_blk;
      rem_vram -= std::min(rem_vram, plain_v);
      lp.cpu_gate_in_vram = false;
    }

    lp.vram_ffn_blocks128 = v_blk;
    lp.dma_ffn_blocks128 = d_blk;
    lp.cpu_ffn_blocks128 = c_blk;

    p.static_ffn_vram_bytes += static_cast<uint64_t>(v_blk) * b_per_blk;
    const uint64_t l_dma_bytes = static_cast<uint64_t>(d_blk) * b_per_blk;
    p.host_pinned_dma_bytes += l_dma_bytes;
    max_single_layer_dma = std::max(max_single_layer_dma, l_dma_bytes);

    if (lp.cpu_gate_in_vram) {
      const uint64_t gb = static_cast<uint64_t>(c_blk) * gate_b_per_blk;
      const uint64_t udb = static_cast<uint64_t>(c_blk) * (b_per_blk - gate_b_per_blk);
      p.vram_cpu_gate_router_bytes += gb;
      p.host_avx2_ram_bytes += udb;
      p.host_avx2_active_bytes += static_cast<uint64_t>(std::ceil(udb * active_frac));
    } else {
      const uint64_t cb = static_cast<uint64_t>(c_blk) * b_per_blk;
      p.host_avx2_ram_bytes += cb;
      p.host_avx2_active_bytes += cb;
    }

    vram_blks_sum += v_blk;
    dma_blks_sum += d_blk;
    cpu_blks_sum += c_blk;
  }

  // Exact-size the 2-slot DMA + 2-slot Prefill CPU ping-pong buffers (single-GPU exact parity + per-GPU multi-GPU!).
  if (!multi_gpu) {
    uint64_t max_single_layer_cpu = 0;
    for (int l = 0; l < m.n_layer; ++l) {
      const int tot = p.layers[l].total_ffn_blocks128;
      const uint64_t b_per_blk = (tot > 0) ? (m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot)) : 0;
      max_single_layer_cpu = std::max(max_single_layer_cpu, static_cast<uint64_t>(p.layers[l].cpu_ffn_blocks128) * b_per_blk);
    }
    const uint64_t exact_pp = ((dma_blks_sum > 0) ? (2ull * max_single_layer_dma) : 0ull) +
                              ((cpu_blks_sum > 0) ? (2ull * max_single_layer_cpu) : 0ull) +
                              ((dma_blks_sum + cpu_blks_sum > 0) ? (4ull * 1024 * 1024) : 0ull);
    if (exact_pp < p.dma_pingpong_vram_bytes) {
      const uint64_t refund = p.dma_pingpong_vram_bytes - exact_pp;
      p.dma_pingpong_vram_bytes = exact_pp;
      p.workspace_vram_bytes = base_ws + exact_pp;
      stage_ws[0] = p.workspace_vram_bytes;
      dev_rem[0] += refund;
    }
  }

  for (int l : attn_order) {
    const size_t g = static_cast<size_t>(layer_owner_stage[static_cast<size_t>(l)]);
    uint64_t& rem_vram = dev_rem[g];
    if (rem_vram == 0) continue;
    if (layer_atomic_unsplit[static_cast<size_t>(l)]) continue;
    auto& lp = p.layers[l];
    const int tot = lp.total_ffn_blocks128;
    const int align = layer_eff_align[static_cast<size_t>(l)];
    const uint64_t b_per_blk = (tot > 0) ? (m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot)) : 0;
    const uint64_t gate_b = b_per_blk / 3;
    if (b_per_blk == 0) continue;

    while (lp.cpu_ffn_blocks128 >= align || lp.dma_ffn_blocks128 >= align) {
      const double cur_spill = static_cast<double>(lp.cpu_ffn_blocks128 + lp.dma_ffn_blocks128);
      const bool can_cpu = (lp.cpu_ffn_blocks128 >= align);
      const bool can_dma = (lp.dma_ffn_blocks128 >= align);
      const bool prefer_cpu = (!can_dma) ||
                              (can_cpu &&
                               (static_cast<double>(lp.cpu_ffn_blocks128) / cur_spill) >= (1.0 - dma_share));
      const bool take_cpu = prefer_cpu && can_cpu;
      const uint64_t step_b = static_cast<uint64_t>(align) * b_per_blk;
      const uint64_t step_gb = static_cast<uint64_t>(align) * gate_b;
      const uint64_t net_vram_cost = (take_cpu && lp.cpu_gate_in_vram) ? (step_b - step_gb) : step_b;
      if (rem_vram < net_vram_cost) break;
      rem_vram -= net_vram_cost;
      p.static_ffn_vram_bytes += step_b;
      lp.vram_ffn_blocks128 += align;
      vram_blks_sum += align;
      if (take_cpu) {
        lp.cpu_ffn_blocks128 -= align;
        cpu_blks_sum -= align;
        if (lp.cpu_gate_in_vram) {
          p.vram_cpu_gate_router_bytes -= step_gb;
          const uint64_t udb = step_b - step_gb;
          p.host_avx2_ram_bytes -= udb;
          p.host_avx2_active_bytes = (p.host_avx2_active_bytes > static_cast<uint64_t>(udb * active_frac))
                                         ? (p.host_avx2_active_bytes - static_cast<uint64_t>(udb * active_frac))
                                         : 0;
          if (lp.cpu_ffn_blocks128 == 0) lp.cpu_gate_in_vram = false;
        } else {
          p.host_avx2_ram_bytes -= step_b;
          p.host_avx2_active_bytes -= step_b;
        }
      } else {
        lp.dma_ffn_blocks128 -= align;
        dma_blks_sum -= align;
        p.host_pinned_dma_bytes -= step_b;
      }
    }
  }

  // Record exact per-GPU stage budgets & per-stage estimated latency for inspection and verification.
  p.per_device_budgets.resize(ng);
  for (size_t g = 0; g < ng; ++g) {
    auto& b = p.per_device_budgets[g];
    b.device = devs[g].device;
    b.layer_begin = stage_l_begin[g];
    b.layer_end = stage_l_end[g];
    b.usable_vram_bytes = dev_usable[g];
    b.kv_vram_bytes = stage_kv[g];
    b.workspace_vram_bytes = stage_ws[g];
    const uint64_t used_g = (dev_usable[g] >= dev_rem[g]) ? (dev_usable[g] - dev_rem[g]) : dev_usable[g];
    const uint64_t fixed_g = b.kv_vram_bytes + b.workspace_vram_bytes;
    b.weight_vram_bytes = (used_g > fixed_g) ? (used_g - fixed_g) : 0ull;
    uint64_t ov_g = 0;
    for (int l = b.layer_begin; l < b.layer_end; ++l) {
      if (!p.layers[l].attn_in_vram) ov_g += m.layer_attn_bytes[l];
      const int tot = p.layers[l].total_ffn_blocks128;
      if (tot > 0) {
        const uint64_t b_per_blk = m.layer_ffn_bytes[l] / static_cast<uint64_t>(tot);
        ov_g += static_cast<uint64_t>(p.layers[l].dma_ffn_blocks128 + p.layers[l].cpu_ffn_blocks128) * b_per_blk;
      }
    }
    b.overflow_ram_bytes = ov_g;
    b.est_stage_ms = (static_cast<double>(b.weight_vram_bytes) / 1e9) / std::max(10.0, devs[g].gddr_bw_gbs) * 1000.0 +
                     (static_cast<double>(b.overflow_ram_bytes) / 1e9) / std::max(4.0, hw.pcie_h2d_bw_gbs) * 1000.0;
    if (g < p.route_summary.ranks.size()) b.route = p.route_summary.ranks[g];
  }

  p.total_vram_used_bytes = p.kv_cache_vram_bytes + p.workspace_vram_bytes + p.drafter_vram_bytes +
                            p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                            p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes;

  if (total_blocks_all > 0) {
    p.ffn_vram_ratio = static_cast<double>(vram_blks_sum) / total_blocks_all;
    p.ffn_dma_ratio = static_cast<double>(dma_blks_sum) / total_blocks_all;
    p.ffn_cpu_ratio = static_cast<double>(cpu_blks_sum) / total_blocks_all;
  }

  // 5. Roofline timing with Zero-Copy Spin-Doorbell (2.6 us RTT!) + Dual-NUMA `vpmaddubsw` + PCIe Full-Step Overlap:
  const uint64_t active_kv_bytes = std::min<uint64_t>(p.kv_cache_vram_bytes, 256ull * 1024 * 1024);
  const uint64_t gpu_bytes_read = p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes +
                                  p.static_ffn_vram_bytes + p.vram_cpu_gate_router_bytes +
                                  p.host_pinned_dma_bytes + active_kv_bytes;
  p.est_gpu_compute_ms = (static_cast<double>(gpu_bytes_read) / 1e9) / std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  p.est_pcie_dma_ms = (p.host_pinned_dma_bytes > 0 && bw_dma > 0.1)
                          ? ((static_cast<double>(p.host_pinned_dma_bytes) / 1e9) / bw_dma * 1000.0)
                          : 0.0;
  const double cpu_phys_bw = hw.cpu_avx2_bw_gbs * m_cpu_eff;
  p.est_cpu_avx2_ms = (p.host_avx2_active_bytes > 0 && cpu_phys_bw > 0.1)
                          ? ((static_cast<double>(p.host_avx2_active_bytes) * unpack_ratio / 1e9) / cpu_phys_bw * 1000.0)
                          : 0.0;

  const double attn_head_ms = (static_cast<double>(p.pinned_head_vram_bytes + p.pinned_attn_vram_bytes + active_kv_bytes) / 1e9) /
                              std::max(10.0, hw.gddr_bw_gbs) * 1000.0;
  const double gpu_ffn_ms = std::max(0.0, p.est_gpu_compute_ms - attn_head_ms);
  // Zero-copy spin-doorbell (`2.6 us` measured on 2970WX + RTX 3060!) * 60 layers = only `0.16 ms` total sync overhead!
  const double sync_overhead_ms = (p.host_avx2_active_bytes > 0) ? (m.n_layer * 0.004) : 0.15;

  p.est_ar_step_ms = std::max(attn_head_ms + std::max(gpu_ffn_ms, p.est_cpu_avx2_ms), p.est_pcie_dma_ms) + sync_overhead_ms;
  p.est_ar_tok_s = 1000.0 / std::max(0.1, p.est_ar_step_ms);

  p.est_draft_ms = (p.drafter_vram_bytes > 0)
                       ? ((static_cast<double>(p.drafter_vram_bytes) / 1e9) / std::max(50.0, hw.gddr_bw_gbs) * 1000.0 * 3.0 + 0.8)
                       : 0.20;
  const double verify_compute_ms = attn_head_ms * 1.05 + std::max(gpu_ffn_ms * 1.04, p.est_cpu_avx2_ms);
  p.est_verify_step_ms = std::max(p.est_draft_ms + verify_compute_ms, p.est_pcie_dma_ms) + sync_overhead_ms;

  p.est_spec_prose_tok_s = 4.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);
  p.est_spec_code_tok_s = 8.5 * 1000.0 / std::max(0.2, p.est_verify_step_ms);

  const uint64_t prefill_h2d_bytes = p.host_pinned_dma_bytes + p.host_avx2_ram_bytes;
  const double pf_chunks_4k = 4096.0 / 512.0;
  const double prefill_h2d_s = (prefill_h2d_bytes > 0)
                                   ? (pf_chunks_4k * (static_cast<double>(prefill_h2d_bytes) / 1e9) /
                                      std::max(1.0, hw.pcie_h2d_bw_gbs))
                                   : 0.0;
  double eff_tc_tops = std::max(40.0, hw.gddr_bw_gbs * 0.125);
  if (hw.cc_major == 7 && hw.cc_minor == 0) {
    eff_tc_tops = 102.0;  // Volta GV100 (Tesla V100): 125 TFLOPS HMMA.884 FP16->FP32 peak (~102 TFLOPS sustained + strip unpack)
  } else if (hw.cc_major == 7) {
    eff_tc_tops = 52.0;   // Turing TU104 (Tesla T4): 65 TFLOPS FP16 Tensor Core peak
  }
  const double prefill_4k_ops = 2.0 * static_cast<double>(m.total_params()) * 4096.0;
  const double prefill_compute_s = prefill_4k_ops / (eff_tc_tops * 1e12) + 0.12;
  p.est_prefill_tok_s = 4096.0 / (std::max(prefill_compute_s, prefill_h2d_s) + 0.02);

  return p;
}

std::string format_split_plan(const model::DenseModelSpec& m, const SplitPlan& p) {
  auto gib = [](uint64_t b) { return static_cast<double>(b) / 1073741824.0; };
  auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };

  std::string numa_str = "all";
  if (!p.hw.active_numa_nodes.empty()) {
    numa_str = "";
    for (size_t i = 0; i < p.hw.active_numa_nodes.size(); ++i) {
      if (i > 0) numa_str += ",";
      numa_str += std::to_string(p.hw.active_numa_nodes[i]);
    }
  }

  std::string out;
  const char* brand_name =
#ifdef CX_BRAND_NAME
      CX_BRAND_NAME;
#else
      "CUDAXceed-Dense";
#endif
  const char* ver_str =
#ifdef VX_VERSION_STR
      VX_VERSION_STR;
#else
      "0.8.0";
#endif
  const std::string arch_tag = std::format("sm_{}{}", p.hw.cc_major, p.hw.cc_minor);
  out += std::format("================================================================================\n");
  out += std::format(" {} v{} ({}) Full-VRAM & 3-Way Offload Plan\n", brand_name, ver_str, arch_tag);
  out += std::format("================================================================================\n");
  out += std::format(" Model          : {} ({}, {}, {:.2f}B params, {} layers)\n",
                     m.name, model::family_name(m.family), model::act_name(m.act),
                     m.total_params() / 1e9, m.n_layer);
  out += std::format(" Attention Topo : {} Local SWA + {} Global ({} K==V unified) | Tied Head: {}\n",
                     m.count_sliding_layers(), m.count_global_layers(), m.count_k_eq_v_layers(),
                     m.tied_lm_head ? "yes" : "no");
  if (m.is_fitq1_container && !m.fitq1_recipe_summary.empty()) {
    out += std::format(" Weight Recipe  : FITQ 1.0 ({}) | Eff={:.2f} bpw ({:.2f} GiB)\n",
                       m.fitq1_recipe_summary, m.effective_bpw(), gib(m.total_model_bytes()));
  } else {
    out += std::format(" Weight Recipe  : Attn={} | LocalFFN={} | GlobalFFN={} | Eff={:.2f} bpw ({:.2f} GiB)\n",
                       vx::ggml_type_name(m.attn_type), vx::ggml_type_name(m.ffn_type),
                       vx::ggml_type_name(m.global_ffn_type), m.effective_bpw(), gib(m.total_model_bytes()));
  }
  const int n_dev = std::max(1, static_cast<int>(p.opts.devices.size()));
  if (n_dev > 1) {
    uint64_t sum_phys = 0;
    for (const auto& r : p.route_summary.ranks) sum_phys += r.vram_bytes;
    if (sum_phys == 0) sum_phys = p.hw.vram_total_bytes * static_cast<uint64_t>(n_dev);
    if (p.route_summary.is_heterogeneous() && !p.route_summary.ranks.empty()) {
      std::string names;
      for (size_t i = 0; i < p.route_summary.ranks.size(); ++i) {
        if (i > 0) names += " + ";
        names += p.route_summary.ranks[i].name.empty() ? "CUDA GPU" : p.route_summary.ranks[i].name;
      }
      out += std::format(" Target GPU     : {} GPUs ({}) | Usable {:.2f} / {:.2f} GiB ({})\n",
                         n_dev, names, gib(p.usable_vram_budget), gib(sum_phys),
                         p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
    } else {
      out += std::format(" Target GPU     : {}x {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                         n_dev, p.hw.gpu_name, gib(p.usable_vram_budget), gib(sum_phys),
                         p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
    }
  } else {
    out += std::format(" Target GPU     : {} | Usable {:.2f} / {:.2f} GiB ({})\n",
                       p.hw.gpu_name, gib(p.usable_vram_budget), gib(p.hw.vram_total_bytes),
                       p.hw.is_wddm ? "WDDM Guard" : "Linux TCC/HBM2");
  }
  out += std::format(" Bandwidths     : HBM/GDDR {:.1f} GB/s | PCIe H2D {:.2f} GB/s | NUMA[{}] INT8-AVX2 {:.1f} GB/s ({} cores)\n",
                     p.hw.gddr_bw_gbs, p.hw.pcie_h2d_bw_gbs, numa_str, p.hw.cpu_avx2_bw_gbs, p.hw.cpu_workers);
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" VRAM Allocation Ledger ({:.2f} / {:.2f} GiB used):\n",
                     gib(p.total_vram_used_bytes), gib(p.usable_vram_budget));
  const char* kv_lbl = p.opts.kv_fp4 ? "FP4" : (p.opts.kv_fp8_or_q8 ? "INT8" : "FP16");
  const int disp_slots = std::clamp(p.opts.max_slots, 1, 32);
  if (p.paged_kv_global_blocks > 0) {
    out += std::format("   - {} Paged KV ({}x, pool={} tok) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, disp_slots, p.paged_kv_global_blocks * 16, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else if (disp_slots > 1) {
    out += std::format("   - {} KV Cache ({}x ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, disp_slots, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  } else {
    out += std::format("   - {} KV Cache (ctx={}) : {:6.1f} MiB  [Saved {:.2f} GiB vs naive {:.2f} GiB FP16 KV!]\n",
                       kv_lbl, p.opts.max_context, mib(p.kv_cache_vram_bytes),
                       gib(p.naive_kv_cache_bytes > p.kv_cache_vram_bytes ? p.naive_kv_cache_bytes - p.kv_cache_vram_bytes : 0),
                       gib(p.naive_kv_cache_bytes));
  }
  out += std::format("   - Workspace + PingPong   : {:6.1f} MiB  (Exact 2-layer DMA ring: {:.1f} MiB)\n",
                     mib(p.workspace_vram_bytes), mib(p.dma_pingpong_vram_bytes));
  out += std::format("   - VRAM Drafter (M={:2d})    : {:6.1f} MiB\n",
                     p.opts.spec_window_m, mib(p.drafter_vram_bytes));
  out += std::format("   - Pinned Head + Norms    : {:6.2f} GiB\n", gib(p.pinned_head_vram_bytes));
  out += std::format("   - Pinned Attention       : {:6.2f} GiB  ({}/{} layers 100% in VRAM)\n",
                     gib(p.pinned_attn_vram_bytes), p.attn_layers_in_vram, m.n_layer);
  out += std::format("   - Static VRAM FFN        : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks)\n",
                     gib(p.static_ffn_vram_bytes), p.ffn_vram_ratio * 100.0);
  if (p.vram_cpu_gate_router_bytes > 0) {
    out += std::format("   - VRAM GeGLU Gate Router : {:6.2f} GiB  (Routes CPU FFN -> skips {:.0f}% cold channels!)\n",
                       gib(p.vram_cpu_gate_router_bytes), p.opts.cpu_geglu_skip_ratio * 100.0);
  }
  out += std::format(" Host Memory-Controller NUMA RAM Ledger:\n");
  out += std::format("   - Async PCIe DMA FFN     : {:6.2f} GiB  ({:5.1f}% of FFN 128-blocks -> Stream 1 H2D)\n",
                     gib(p.host_pinned_dma_bytes), p.ffn_dma_ratio * 100.0);
  out += std::format("   - Dual-NUMA INT8-AVX2    : {:6.2f} GiB  ({:5.1f}% of FFN -> Active read {:.2f} GiB/step!)\n",
                     gib(p.host_avx2_ram_bytes), p.ffn_cpu_ratio * 100.0, gib(p.host_avx2_active_bytes));
  if (p.host_embd_ple_bytes > 0) {
    out += std::format("   - Host TokenEmbd / PLE   : {:6.2f} GiB  (O(1) row gather)\n", gib(p.host_embd_ple_bytes));
  }
  out += std::format("--------------------------------------------------------------------------------\n");
  out += std::format(" Roofline Timing & Throughput Projection:\n");
  out += std::format("   - Step Overlap           : GPU {:.1f} ms || PCIe DMA {:.1f} ms || CPU AVX2 {:.1f} ms (+Draft {:.1f} ms)\n",
                     p.est_gpu_compute_ms, p.est_pcie_dma_ms, p.est_cpu_avx2_ms, p.est_draft_ms);
  out += std::format("   - Pure AR Decode (M=1)   : {:6.1f} tok/s  ({:.1f} ms/tok)\n",
                     p.est_ar_tok_s, p.est_ar_step_ms);
  out += std::format("   - SpecDecode Prose       : {:6.1f} tok/s  (E[tau] = 4.5, M = {})\n",
                     p.est_spec_prose_tok_s, p.opts.spec_window_m);
  out += std::format("   - SpecDecode Code/JSON   : {:6.1f} tok/s  (E[tau] = 8.5, M = {})\n",
                     p.est_spec_code_tok_s, p.opts.spec_window_m);
  out += std::format("   - Pure Prefill (4K)      : {:6.0f} tok/s  ({})\n",
                     p.est_prefill_tok_s,
                     (p.hw.cc_major == 7) ? "Volta sm_70 FP16 WMMA Tensor Core" : "Double-Buffered H2D + Tensor Core");
  if (!p.per_device_budgets.empty()) {
    out += std::format("--------------------------------------------------------------------------------\n");
    out += p.route_summary.format_report(
        p.per_device_budgets.size() > 1 ? "hetero-pp" : "single",
        p.per_device_budgets.size() > 1 ? "Pinned Portable Host / Same-Arch NVLink P2P" : "local");
    if (p.per_device_budgets.size() > 1) {
      for (size_t g = 0; g < p.per_device_budgets.size(); ++g) {
        const auto& b = p.per_device_budgets[g];
        const uint64_t used_g = b.kv_vram_bytes + b.workspace_vram_bytes + b.weight_vram_bytes;
        out += std::format("   Stage {} (GPU {}): layers [{:2d}, {:2d}) | VRAM {:.2f}/{:.2f} GiB | Overflow {:.2f} GiB | Est {:.1f} ms\n",
                           g, b.device, b.layer_begin, b.layer_end, gib(used_g), gib(b.usable_vram_bytes),
                           gib(b.overflow_ram_bytes), b.est_stage_ms);
      }
    }
  }
  out += std::format("================================================================================\n");
  return out;
}

}  // namespace axd::plan
