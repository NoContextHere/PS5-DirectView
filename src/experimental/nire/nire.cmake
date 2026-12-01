# NIRE backend (CUDA + TensorRT). Included from CMakeLists.txt when
# -DDIRECTVIEW_ENABLE_NIRE=ON; replaces NireStub.cpp. See docs/NIRE.md.
# Built as its own library (like RIFE) so the .cu file never sees the app's
# MSVC-only compile flags.
include(${CMAKE_CURRENT_LIST_DIR}/../trt/trt.cmake)

set(DVNIRE_DIR ${CMAKE_CURRENT_LIST_DIR})
add_library(dvnire STATIC
  ${DVNIRE_DIR}/NireStage.h ${DVNIRE_DIR}/NireStage.cpp
  ${DVNIRE_DIR}/NireDefaultModel.h ${DVNIRE_DIR}/NireDefaultModel.cpp
  ${DVNIRE_DIR}/NireEngineCache.h ${DVNIRE_DIR}/NireEngineCache.cpp
  ${DVNIRE_DIR}/NireKernels.h ${DVNIRE_DIR}/NireKernels.cu
  ${DVNIRE_DIR}/NireModelInfo.h ${DVNIRE_DIR}/NireTiling.h ${DVNIRE_DIR}/NireResample.h
  ${DVNIRE_DIR}/../MiniJson.h
)
target_include_directories(dvnire PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${DVNIRE_DIR})
target_compile_options(dvnire PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8 /permissive->)
target_link_libraries(dvnire PUBLIC dvtrt)
list(APPEND PS5DV_EXPERIMENTAL_LIBS dvnire)
