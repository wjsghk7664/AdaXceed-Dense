---
name: Ampere Hardware Profile / Benchmark
about: Submit a verified NVIDIA Ampere GPU topology profile or benchmark result
title: "[Profile] "
labels: ["hardware-profile"]
---

### Hardware Topology
- **GPU(s)** (count, model, VRAM, clock):
- **Interconnect** (NVLink 3.0 / PCIe Gen4 / WDDM / Cross-NUMA):
- **CPU & Host RAM** (model, sockets/NUMA nodes, RAM capacity & channels):
- **Storage** (NVMe / SATA, if testing `VRS` offload):
- **AmpereXceed version** (`vx --version`):

### Verification Gate Results
- [ ] `cmake -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON` (`0` warnings)
- [ ] `ctest --test-dir build-ampere --output-on-failure` (all tests PASS)
- [ ] `vx sim` (`0` violations)
- [ ] `vx gpu-kcheck <model.gguf>` (`0` failures)

### Measurements (`vx probe` + Benchmark Output)
```text
# Paste vx probe and benchmark results here
```
