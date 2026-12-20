# engine/src/muse_glimmer/CMakeLists.txt - native Strata engine for Muse-Glimmer (dense, sliding-window attention).
# Reads GGUF directly. No third-party tensor-library dependency; the quantized linear kernels are NemoChonk's.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_mg_standalone ON)
  project(strata_muse_glimmer LANGUAGES CXX)
else()
  set(_mg_standalone OFF)
endif()

# Shared engine version from engine/CMakeLists.txt (single source of truth)
set(MUSE_GLIMMER_VERSION "" CACHE STRING "override engine version")
if(NOT MUSE_GLIMMER_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _mg_shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_mg_shared_cmake}")
  set(MUSE_GLIMMER_VERSION "${CMAKE_MATCH_1}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

# Remember whether the caller chose the CUDA architectures before enable_language(CUDA) fills in nvcc's default.
set(_mg_arch_user_set OFF)
if((DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "") OR DEFINED ENV{CUDAARCHS})
  set(_mg_arch_user_set ON)
endif()
if(_mg_standalone)
  if(NOT _mg_arch_user_set)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89" CACHE STRING "CUDA SM architectures")
  endif()
  enable_language(CUDA)
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(_mg_target_cuda_archs "")
if(_mg_standalone AND NOT _mg_arch_user_set)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(_mg_target_cuda_archs "75;80;86;89;90;120a")
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
    set(_mg_target_cuda_archs "75;80;86;89;90")
  else()
    set(_mg_target_cuda_archs "75;80;86;89")
  endif()
endif()

get_filename_component(_mg_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_mg_nc "${_mg_engine_root}/src/nemochonk")

add_library(muse_glimmer_core STATIC
  mg_kernels.cu
  mg_nvfp4.cu
  mg_engine.cu
  ${_mg_nc}/nc_kernels.cu
  ${_mg_nc}/nc_kquant_kernels.cu
)
target_include_directories(muse_glimmer_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_mg_nc}
  ${_mg_engine_root}/include
  ${_mg_engine_root}
)
target_link_libraries(muse_glimmer_core PUBLIC CUDA::cudart CUDA::cublas Threads::Threads)

# The W4A4 prompt products use the block-scaled FP4 MMA, which only the arch-specific sm_120a / sm_121a targets have:
# this file is built for the Blackwell entries of the list, mapped to their "a" form (stubs for any other card).
include("${_mg_engine_root}/src/inkling2/cuda/ink_sm120a.cmake")
if(_mg_target_cuda_archs)
  ink_sm120a_archs(_mg_fp4_archs ${_mg_target_cuda_archs})
else()
  ink_sm120a_archs(_mg_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})
endif()
add_library(muse_glimmer_fp4 STATIC mg_fp4_gemm.cu)
target_include_directories(muse_glimmer_fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(muse_glimmer_fp4 PROPERTIES CUDA_ARCHITECTURES "${_mg_fp4_archs}")
target_compile_options(muse_glimmer_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
target_link_libraries(muse_glimmer_fp4 PUBLIC CUDA::cudart)
if(MSVC)
  set_target_properties(muse_glimmer_fp4 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
target_link_libraries(muse_glimmer_core PUBLIC muse_glimmer_fp4)

# Speculative decoding uses the main engine's DFlash2 drafter (strata::core::Dflash2Drafter), so it is only there
# when this directory is built as part of the Strata engine (-DSTRATA_BUILD_MUSE_GLIMMER=ON on a GPU build).
target_sources(muse_glimmer_core PRIVATE mg_draft.cpp)
if(TARGET strata_engine AND TARGET strata_kernels)
  target_compile_definitions(muse_glimmer_core PUBLIC MG_HAVE_DFLASH2=1)
  target_link_libraries(muse_glimmer_core PUBLIC strata_engine strata_kernels)
  message(STATUS "Muse-Glimmer: DFlash2 drafter enabled")
else()
  message(STATUS "Muse-Glimmer: no DFlash2 drafter (standalone build)")
endif()

option(MUSE_GLIMMER_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc to inspect register usage and spills" OFF)
target_compile_options(muse_glimmer_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MUSE_GLIMMER_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

add_executable(strata-muse-glimmer mg_main.cpp mg_serve.cpp)
target_compile_definitions(strata-muse-glimmer PRIVATE MUSE_GLIMMER_VERSION="${MUSE_GLIMMER_VERSION}")
target_link_libraries(strata-muse-glimmer PRIVATE muse_glimmer_core)
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-muse-glimmer)
endif()


add_executable(mg_unit_test mg_unit_test.cpp)
target_link_libraries(mg_unit_test PRIVATE muse_glimmer_core)
if(_mg_standalone)
  enable_testing()
endif()
if(_mg_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME mg_unit_test COMMAND mg_unit_test)
endif()

foreach(_t muse_glimmer_core strata-muse-glimmer mg_unit_test)
  if(_mg_target_cuda_archs)
    set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES "${_mg_target_cuda_archs}")
  endif()
  if(MSVC)
    set_target_properties(${_t} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
endforeach()
