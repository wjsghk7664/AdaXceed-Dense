# Blackwell (sm_100a Datacenter B200/GB200 + sm_120a Consumer RTX 50xx/PRO 6000 + sm_121a Grace Blackwell GB10 DGX Spark)
# architecture optimization pack:
#   - 5th-gen Tensor Core block-scaled NVFP4 / MXFP4 (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale`)
#   - W4A4 block-scaled prefill GEMM (`gpu_nvfp4_w4a4_sm120.cuh`) & MXFP8 Vision/Dense GEMM (`gpu_mxfp8_gemm_sm120.cuh`)
#   - Hardware `cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.f32` & on-the-fly GGUF dequant (`gpu_ggml_dequant_sm120.cuh`)
target_sources(vxhost PRIVATE "${CMAKE_CURRENT_LIST_DIR}/arch_registry_hook.cpp")
