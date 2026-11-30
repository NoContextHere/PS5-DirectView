# NIRE backend (CUDA + TensorRT). Included from CMakeLists.txt when
# -DDIRECTVIEW_ENABLE_NIRE=ON; replaces NireStub.cpp. See docs/NIRE.md.
include(${CMAKE_CURRENT_LIST_DIR}/../trt/trt.cmake)
list(APPEND PS5DV_EXPERIMENTAL_SRC
  ${CMAKE_CURRENT_LIST_DIR}/NireStage.cpp
  ${CMAKE_CURRENT_LIST_DIR}/NireTiling.h
)
list(APPEND PS5DV_EXPERIMENTAL_LIBS dvtrt)
