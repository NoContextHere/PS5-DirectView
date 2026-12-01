# Shared CUDA + TensorRT runtime for the experimental neural stages.
# Included by src/experimental/nire/nire.cmake and src/experimental/rife/rife.cmake;
# safe to include more than once.
#
# Needs (Windows x64, NVIDIA Turing or newer):
#   * CUDA Toolkit (nvcc + MSVC integration), found with find_package(CUDAToolkit)
#   * TensorRT SDK zip from NVIDIA, pointed to with -DTENSORRT_ROOT=C:/path/to/TensorRT-11.x
# See docs/NIRE.md for tested-together versions.

if(DVTRT_INCLUDED)
  return()
endif()
set(DVTRT_INCLUDED TRUE)

if(NOT WIN32)
  message(FATAL_ERROR "The TensorRT stages are Windows-only (D3D11 interop).")
endif()

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  message(FATAL_ERROR "DIRECTVIEW_ENABLE_NIRE/RIFE need the CUDA Toolkit (nvcc). Install it or turn the option off.")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # 75 = Turing (RTX 20xx). Override with e.g. -DCMAKE_CUDA_ARCHITECTURES="75;89" for newer GPUs.
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT SDK root (contains include/ and lib/)")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT} PATH_SUFFIXES include)
# The import library names carry the major version on Windows (nvinfer_11.lib).
find_library(TENSORRT_NVINFER NAMES nvinfer_11 nvinfer_10 nvinfer HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib)
find_library(TENSORRT_ONNXPARSER NAMES nvonnxparser_11 nvonnxparser_10 nvonnxparser HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib)
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER OR NOT TENSORRT_ONNXPARSER)
  message(FATAL_ERROR "TensorRT not found. Pass -DTENSORRT_ROOT=<folder with include/ and lib/>.")
endif()
message(STATUS "TensorRT: ${TENSORRT_INCLUDE_DIR} ${TENSORRT_NVINFER}")

set(DVTRT_DIR ${CMAKE_CURRENT_LIST_DIR})
add_library(dvtrt STATIC
  ${DVTRT_DIR}/CudaUtil.h
  ${DVTRT_DIR}/EngineMeta.h ${DVTRT_DIR}/TrtEngine.h ${DVTRT_DIR}/TrtEngine.cpp
  ${DVTRT_DIR}/TrtBuilder.h ${DVTRT_DIR}/TrtBuilder.cpp
  ${DVTRT_DIR}/D3D11ApiLock.h ${DVTRT_DIR}/D3D11CudaInterop.h ${DVTRT_DIR}/D3D11CudaInterop.cpp
  ${DVTRT_DIR}/ImageKernels.h ${DVTRT_DIR}/ImageKernels.cu
)
target_compile_features(dvtrt PUBLIC cxx_std_20 PRIVATE cuda_std_17)
target_compile_definitions(dvtrt PUBLIC UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
target_compile_options(dvtrt PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8 /permissive->)
target_include_directories(dvtrt PUBLIC ${DVTRT_DIR} ${TENSORRT_INCLUDE_DIR})
# Log.h (dvlog) lives in src/; its implementation is linked from the app.
target_include_directories(dvtrt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
# Static cudart keeps the app from needing cudart64_*.dll; nvinfer DLLs are still needed at runtime.
target_link_libraries(dvtrt PUBLIC CUDA::cudart_static ${TENSORRT_NVINFER} ${TENSORRT_ONNXPARSER} d3d11 dxgi)
set_target_properties(dvtrt PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_RUNTIME_LIBRARY Static)
