# Mistral 5 / NemoChonk Ampere sm_80/sm_86 native execution engine (src/mistral5).
# Host CPU AVX2/scalar FITQ 1.0 MoE kernels live in vxhost so both CUDA hybrid offload and
# host-only CTest builds (-DVX_CUDA=OFF) compile and verify them cleanly.
target_sources(vxhost PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/mistral5_fitq1_cpu.cpp
)

# Include from top-level CMakeLists.txt after src/serve/serve.cmake and
# `target_link_libraries(vxcuda PUBLIC vxserve)` so vx, vx-serve, and vx-prefill
# all receive the Mistral5 CUDA engine, backend, and CLI helpers through vxcuda.
if(VX_CUDA)
  target_sources(vxcuda PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_fitq1.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_kernels.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_engine.cu
    ${CMAKE_CURRENT_LIST_DIR}/mistral5_backend.cpp
  )
endif()
