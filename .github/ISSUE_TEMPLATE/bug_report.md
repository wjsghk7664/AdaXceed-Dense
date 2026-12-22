---
name: Bug Report
about: Report a crash, incorrect output, build failure, or serving issue in AmpereXceed
title: "[Bug] "
labels: ["bug"]
---

### Summary
Describe the bug clearly and concisely.

### Environment
- **AmpereXceed version** (`vx --version`):
- **GPU(s)** (e.g., RTX 3070 8GB, RTX 3090 24GB, A100 80GB, CMP 170HX):
- **NVIDIA Driver & CUDA version** (`nvidia-smi`, `nvcc --version`):
- **OS & Compiler** (e.g., Windows 11 MSVC 2022, Ubuntu 24.04 GCC 13.3):
- **Model, mmproj & Drafter** (GGUF repo/quant, `mmproj-*.gguf`, `mtp.vxd`, optional `VX_DFLASH2_MODEL`):

### Exact Command & Environment Variables
```bash
# Paste the exact command and any VX_* variables used
```

### Observed Behavior / Logs
Paste the error message, relevant log lines, and driver/Xid status if GPU-related.

### Expected Behavior
What did you expect to happen?

### Hardware Probe (`vx probe`, optional)
<details>
<summary>Output of <code>vx probe</code></summary>

```text
# Paste vx probe output here
```
</details>
