# GPU self-check: PS5DirectView-SelfCheck.exe, a console program shipped next to
# PS5DirectView.exe in the NVIDIA build. It builds the TensorRT engines for this
# GPU's default NIRE and RIFE models (into DirectView's own engine cache), checks
# and times them, and writes a report. See docs/GPU-SELF-CHECK.md.
#
# Included from CMakeLists.txt when both DIRECTVIEW_ENABLE_NIRE and
# DIRECTVIEW_ENABLE_RIFE are ON; it reuses their libraries (dvnire, dvrife, dvtrt).

set(DVSELFCHECK_DIR ${CMAKE_CURRENT_LIST_DIR})
add_executable(PS5DirectViewSelfCheck
  ${DVSELFCHECK_DIR}/GpuSelfCheck.cpp
  ${DVSELFCHECK_DIR}/SelfCheckReport.h
  ${CMAKE_CURRENT_SOURCE_DIR}/src/Log.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/Log.h
)
target_include_directories(PS5DirectViewSelfCheck PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(PS5DirectViewSelfCheck PRIVATE cxx_std_20)
target_compile_definitions(PS5DirectViewSelfCheck PRIVATE ${PS5DV_WIN_DEFS} PS5DV_VERSION="${PROJECT_VERSION}")
target_compile_options(PS5DirectViewSelfCheck PRIVATE /W4 /EHsc /utf-8 /permissive-)
target_link_libraries(PS5DirectViewSelfCheck PRIVATE dvnire dvrife dvtrt d3d11 dxgi shell32 ole32 user32 advapi32)
set_target_properties(PS5DirectViewSelfCheck PROPERTIES OUTPUT_NAME "PS5DirectView-SelfCheck")
