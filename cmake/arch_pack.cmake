# cmake/arch_pack.cmake
# Pluggable per-architecture optimization pack loader for CUDAXceed forks.
# Upstream CUDAXceed defaults to CX_ARCH_PACK=portable (zero GPU-gen hardcoding).
# Architecture forks (VoltaXceed, AmpereXceed, BlackwellXceed, or user forks)
# drop their specialized kernels into src/arch/<pack>/ and set CX_ARCH_PACK=<pack>.

set(CX_ARCH_PACK "portable" CACHE STRING "Architecture optimization pack under src/arch/<pack>")
set(CX_ARCH_PACK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/arch/${CX_ARCH_PACK}")

if(NOT EXISTS "${CX_ARCH_PACK_DIR}/arch_pack.cmake")
  message(FATAL_ERROR
    "CX_ARCH_PACK='${CX_ARCH_PACK}' not found (missing ${CX_ARCH_PACK_DIR}/arch_pack.cmake). "
    "Available packs live under src/arch/<name>/.")
endif()

message(STATUS "CUDAXceed arch pack: ${CX_ARCH_PACK} (${CX_ARCH_PACK_DIR})")

string(TOUPPER "${CX_ARCH_PACK}" _CX_ARCH_PACK_UPPER)
string(REGEX REPLACE "[^A-Z0-9_]" "_" _CX_ARCH_PACK_UPPER "${_CX_ARCH_PACK_UPPER}")

add_compile_definitions(
  "CX_ARCH_PACK_NAME=\"${CX_ARCH_PACK}\""
  "CX_ARCH_PACK_${_CX_ARCH_PACK_UPPER}=1"
)

# Optional DFlash2 block-diffusion drafter plugin (default ON; OFF compiles lightweight stub)
option(CX_ENABLE_DFLASH2 "Enable optional DFlash2 block-diffusion drafter plugin" ON)

# Helper called after vxhost / vxcuda / vxspec / vxserve targets are defined.
function(cx_apply_arch_pack)
  foreach(_tgt vxhost vxcuda vxspec vxserve)
    if(TARGET ${_tgt})
      target_include_directories(${_tgt} BEFORE PUBLIC "${CX_ARCH_PACK_DIR}")
    endif()
  endforeach()
  include("${CX_ARCH_PACK_DIR}/arch_pack.cmake")
endfunction()
