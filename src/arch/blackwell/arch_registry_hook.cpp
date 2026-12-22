#include "arch/arch_hooks.h"
#include "kern/registry.h"

namespace vx::arch {

void register_blackwell_pack_entries(vx::kern::Registry& /*reg*/) {
  // Blackwell sm_100a / sm_120a / sm_121a specialized 5th-gen NVFP4 (m16n8k64.kind::mxf4nvf4),
  // W4A4 block-scaled prefill GEMM, MXFP8 Vision/Dense GEMM, and hardware E2M1/E4M3 conversion
  // paths are active via src/arch/blackwell/gpu_*_sm120.cuh and arch_policy.cuh.
}

}  // namespace vx::arch
