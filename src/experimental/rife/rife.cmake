# RIFE 4.x frame generation (DIRECTVIEW_ENABLE_RIFE=ON). Windows + NVIDIA.
#
#   cmake -S . -B build -G "Visual Studio 17 2022" -A x64 ^
#         -DDIRECTVIEW_ENABLE_RIFE=ON -DTENSORRT_ROOT=C:/SDK/TensorRT-11.x ^
#         [-DONNXRUNTIME_ROOT=C:/SDK/onnxruntime-win-x64-gpu-1.x]
#
# TensorRT is the preferred backend. ONNXRUNTIME_ROOT (optional) adds the
# CUDA fallback backend (ONNX Runtime CUDA execution provider).
# See docs/RIFE-FRAME-GENERATION.md.

include(${CMAKE_CURRENT_SOURCE_DIR}/src/experimental/trt/trt.cmake)

set(DVRIFE_DIR ${CMAKE_CURRENT_LIST_DIR})
add_library(dvrife STATIC
  ${DVRIFE_DIR}/RifeStage.h ${DVRIFE_DIR}/RifeStage.cpp
  ${DVRIFE_DIR}/RifeBackend.h ${DVRIFE_DIR}/RifeBackend.cpp
  ${DVRIFE_DIR}/RifeKernels.h ${DVRIFE_DIR}/RifeKernels.cu
  ${DVRIFE_DIR}/RifePacer.h ${DVRIFE_DIR}/RifeAsync.h ${DVRIFE_DIR}/RifeModelInfo.h
  ${DVRIFE_DIR}/RifeDefaultModel.h ${DVRIFE_DIR}/RifeDefaultModel.cpp
)
target_include_directories(dvrife PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${DVRIFE_DIR})
target_compile_options(dvrife PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8 /permissive->)
target_link_libraries(dvrife PUBLIC dvtrt mfplat)

set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "Optional: ONNX Runtime GPU package (include/, lib/) for the CUDA fallback")
if(ONNXRUNTIME_ROOT)
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT} PATH_SUFFIXES include include/onnxruntime/core/session)
  find_library(ORT_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT} PATH_SUFFIXES lib)
  if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIB)
    message(FATAL_ERROR "ONNXRUNTIME_ROOT is set but onnxruntime_cxx_api.h / onnxruntime.lib were not found in it.")
  endif()
  target_compile_definitions(dvrife PRIVATE DIRECTVIEW_RIFE_ORT)
  target_include_directories(dvrife PRIVATE ${ORT_INCLUDE_DIR})
  target_link_libraries(dvrife PUBLIC ${ORT_LIB})
  message(STATUS "RIFE: ONNX Runtime CUDA fallback enabled (${ORT_LIB})")
else()
  message(STATUS "RIFE: TensorRT only (set ONNXRUNTIME_ROOT for the CUDA fallback backend)")
endif()

list(APPEND PS5DV_EXPERIMENTAL_LIBS dvrife)
