cmake_minimum_required(VERSION 3.23)
project(PS5DirectView VERSION 1.0.2 LANGUAGES C CXX)

# DirectView is a Windows 10/11 x64 app (Direct3D 11, Media Foundation, Raw
# Input). On other systems only the portable unit tests can be configured, so
# they can be run on a Linux dev box or CI machine; the app itself is not built.
if(WIN32)
  set(PS5DV_WIN TRUE)
  if(NOT MSVC)
    message(FATAL_ERROR "On Windows build with the Visual Studio 2022 MSVC x64 toolchain.")
  endif()
else()
  message(STATUS "PS5 DirectView is Windows-only: configuring the portable unit tests only.")
endif()

# Static CRT on Windows for a single self-contained exe.
if(PS5DV_WIN)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  # Windows header configuration shared by the app and every Windows test target.
  set(PS5DV_WIN_DEFS UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00)
endif()

# Remote Play input backend (chiaki-ng core, LAN only, no A/V decoding).
add_subdirectory(third_party EXCLUDE_FROM_ALL)

# App sources.
set(PS5DV_SHARED_SRC
  src/main.cpp
  src/Capture.cpp
  src/Capture.h
  src/CaptureModes.h
  src/Renderer.cpp
  src/Renderer.h
  src/Audio.cpp
  src/Audio.h
  src/AudioSync.h
  src/Ui.cpp
  src/Ui.h
  src/ControllerState.cpp
  src/ControllerState.h
  src/InputSettings.cpp
  src/InputSettings.h
  src/MouseTranslator.cpp
  src/MouseTranslator.h
  src/InputManager.cpp
  src/InputManager.h
  src/RemotePlayClient.cpp
  src/RemotePlayClient.h
  src/SecureStore.cpp
  src/SecureStore.h
  src/Log.cpp
  src/Log.h
  src/CrashHandler.cpp
  src/CrashHandler.h
  src/Diagnostics.cpp
  src/Diagnostics.h
  src/experimental/ExperimentalStage.h
  src/experimental/nire/NireSettings.h
  src/experimental/rife/RifeSettings.h
)

# Experimental GPU stages (Windows + NVIDIA only). Both default OFF; the
# stubs keep the Experimental tab working and report "not in this build".
# A backend provides src/experimental/<name>/<name>.cmake, which appends its
# sources/libraries to PS5DV_EXPERIMENTAL_SRC / PS5DV_EXPERIMENTAL_LIBS.
option(DIRECTVIEW_ENABLE_NIRE "Build the NIRE neural upscaler (CUDA + TensorRT)" OFF)
option(DIRECTVIEW_ENABLE_RIFE "Build RIFE frame generation (CUDA + TensorRT)" OFF)
set(PS5DV_EXPERIMENTAL_SRC "")
set(PS5DV_EXPERIMENTAL_LIBS "")
if(PS5DV_WIN)
  list(APPEND PS5DV_EXPERIMENTAL_SRC
    src/experimental/nire/NireStage.h src/experimental/rife/RifeStage.h)
  if(DIRECTVIEW_ENABLE_NIRE)
    include(${CMAKE_CURRENT_SOURCE_DIR}/src/experimental/nire/nire.cmake)
  else()
    list(APPEND PS5DV_EXPERIMENTAL_SRC src/experimental/nire/NireStub.cpp)
  endif()
  if(DIRECTVIEW_ENABLE_RIFE)
    include(${CMAKE_CURRENT_SOURCE_DIR}/src/experimental/rife/rife.cmake)
  else()
    list(APPEND PS5DV_EXPERIMENTAL_SRC src/experimental/rife/RifeStub.cpp)
  endif()
endif()

if(PS5DV_WIN)
  add_executable(PS5DirectView WIN32 ${PS5DV_SHARED_SRC} ${PS5DV_EXPERIMENTAL_SRC})
  target_include_directories(PS5DirectView PRIVATE src)
  target_compile_definitions(PS5DirectView PRIVATE
    ${PS5DV_WIN_DEFS}
    PS5DV_VERSION="${PROJECT_VERSION}"
    $<$<BOOL:${DIRECTVIEW_ENABLE_NIRE}>:DIRECTVIEW_NIRE_BUILT>
    $<$<BOOL:${DIRECTVIEW_ENABLE_RIFE}>:DIRECTVIEW_RIFE_BUILT>)
  target_compile_options(PS5DirectView PRIVATE /W4 /EHsc /utf-8 /permissive-)
  # Release builds also write PS5DirectView.pdb so crash reports and dumps
  # show function names and line numbers. /OPT:REF,ICF keep the exe exactly
  # as optimised as before; the .pdb is a separate file.
  target_compile_options(PS5DirectView PRIVATE $<$<CONFIG:Release>:/Zi>)
  target_link_options(PS5DirectView PRIVATE $<$<CONFIG:Release>:/DEBUG /OPT:REF /OPT:ICF>)
  target_link_libraries(PS5DirectView PRIVATE
    chiaki_core
    mfplat mfreadwrite mf mfuuid
    d3d11 dxgi d3dcompiler d2d1 dwrite windowscodecs dwmapi
    ole32 oleaut32 user32 gdi32 comdlg32 advapi32 avrt shell32 cfgmgr32 crypt32 winmm version
    ${PS5DV_EXPERIMENTAL_LIBS}
  )
  set_target_properties(PS5DirectView PROPERTIES
    OUTPUT_NAME "PS5DirectView"
    VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:PS5DirectView>")
  target_compile_features(PS5DirectView PRIVATE cxx_std_20)
  # Default NIRE/RIFE models per GPU class (models/manifest.json, docs/MODELS.md),
  # next to the exe where the app looks for them.
  if((DIRECTVIEW_ENABLE_NIRE OR DIRECTVIEW_ENABLE_RIFE) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/manifest.json")
    add_custom_command(TARGET PS5DirectView POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/models" "$<TARGET_FILE_DIR:PS5DirectView>/models")
  endif()
endif()

# GPU self-check (PS5DirectView-SelfCheck.exe, docs/GPU-SELF-CHECK.md): builds
# and times the default NIRE and RIFE engines on the user's GPU. Needs both stages.
if(PS5DV_WIN AND DIRECTVIEW_ENABLE_NIRE AND DIRECTVIEW_ENABLE_RIFE)
  include(${CMAKE_CURRENT_SOURCE_DIR}/src/experimental/selfcheck/selfcheck.cmake)
endif()

# Offline unit tests. InputTests uses Windows virtual-key codes; the rest are
# portable C++ and also build on Linux (see the note at the top).
if(PS5DV_WIN)
  add_executable(InputTests EXCLUDE_FROM_ALL
    tests/InputTests.cpp
    src/ControllerState.cpp
    src/InputSettings.cpp
    src/MouseTranslator.cpp
  )
  target_include_directories(InputTests PRIVATE src)
  target_compile_features(InputTests PRIVATE cxx_std_20)
  target_compile_definitions(InputTests PRIVATE ${PS5DV_WIN_DEFS})
  target_compile_options(InputTests PRIVATE /W4 /EHsc /utf-8 /permissive-)
  target_link_libraries(InputTests PRIVATE advapi32 user32)
endif()

add_executable(CryptoTests EXCLUDE_FROM_ALL tests/CryptoTests.cpp)
target_compile_features(CryptoTests PRIVATE cxx_std_20)
if(PS5DV_WIN)
  target_compile_options(CryptoTests PRIVATE /EHsc /utf-8)
endif()
target_link_libraries(CryptoTests PRIVATE chiaki_core)

if(PS5DV_WIN)
  add_executable(RemotePlayProbe EXCLUDE_FROM_ALL
    tests/RemotePlayProbe.cpp
    src/RemotePlayClient.cpp
    src/Log.cpp
    src/SecureStore.cpp
    src/ControllerState.cpp
  )
  target_include_directories(RemotePlayProbe PRIVATE src)
  target_compile_features(RemotePlayProbe PRIVATE cxx_std_20)
  target_compile_definitions(RemotePlayProbe PRIVATE ${PS5DV_WIN_DEFS})
  target_compile_options(RemotePlayProbe PRIVATE /W4 /EHsc /utf-8 /permissive-)
  target_link_libraries(RemotePlayProbe PRIVATE chiaki_core crypt32 advapi32 user32 shell32 ole32)
endif()

add_executable(ExperimentalTests EXCLUDE_FROM_ALL tests/ExperimentalTests.cpp)
target_include_directories(ExperimentalTests PRIVATE src)
target_compile_features(ExperimentalTests PRIVATE cxx_std_20)
if(PS5DV_WIN)
  target_compile_definitions(ExperimentalTests PRIVATE ${PS5DV_WIN_DEFS})
  target_compile_options(ExperimentalTests PRIVATE /EHsc /utf-8)
endif()

# RIFE scheduling and model-sidecar checks (portable, no GPU or SDKs needed).
add_executable(RifePacingTests EXCLUDE_FROM_ALL tests/RifePacingTests.cpp)
target_include_directories(RifePacingTests PRIVATE src)
target_compile_features(RifePacingTests PRIVATE cxx_std_20)
find_package(Threads REQUIRED) # RifeAsync.h's worker thread
target_link_libraries(RifePacingTests PRIVATE Threads::Threads)
target_compile_definitions(RifePacingTests PRIVATE DV_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(PS5DV_WIN)
  target_compile_options(RifePacingTests PRIVATE /EHsc /utf-8)
endif()

# Audio delay line and frame-generation audio sync (portable, no audio device needed).
add_executable(AudioSyncTests EXCLUDE_FROM_ALL tests/AudioSyncTests.cpp)
target_include_directories(AudioSyncTests PRIVATE src)
target_compile_features(AudioSyncTests PRIVATE cxx_std_20)
if(PS5DV_WIN)
  target_compile_options(AudioSyncTests PRIVATE /W4 /EHsc /utf-8)
endif()

add_executable(NireTests EXCLUDE_FROM_ALL tests/NireTests.cpp)
target_include_directories(NireTests PRIVATE src)
target_compile_features(NireTests PRIVATE cxx_std_20)
if(PS5DV_WIN)
  target_compile_options(NireTests PRIVATE /EHsc /utf-8)
endif()

# Default-model catalog: GPU classes, models/manifest.json rules (portable, no GPU needed).
add_executable(ModelCatalogTests EXCLUDE_FROM_ALL tests/ModelCatalogTests.cpp)
target_include_directories(ModelCatalogTests PRIVATE src)
target_compile_features(ModelCatalogTests PRIVATE cxx_std_20)
target_compile_definitions(ModelCatalogTests PRIVATE DV_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(PS5DV_WIN)
  target_compile_options(ModelCatalogTests PRIVATE /EHsc /utf-8)
endif()

# GPU self-check planning, statistics and report text (portable, no GPU needed).
add_executable(SelfCheckTests EXCLUDE_FROM_ALL tests/SelfCheckTests.cpp)
target_include_directories(SelfCheckTests PRIVATE src)
target_compile_features(SelfCheckTests PRIVATE cxx_std_20)
target_compile_definitions(SelfCheckTests PRIVATE DV_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(PS5DV_WIN)
  target_compile_options(SelfCheckTests PRIVATE /EHsc /utf-8)
endif()

# Capture mode choice: grouping a card's modes, matching, fallback notes (portable, no card needed).
add_executable(CaptureModeTests EXCLUDE_FROM_ALL tests/CaptureModeTests.cpp)
target_include_directories(CaptureModeTests PRIVATE src)
target_compile_features(CaptureModeTests PRIVATE cxx_std_20)
if(PS5DV_WIN)
  target_compile_options(CaptureModeTests PRIVATE /W4 /EHsc /utf-8)
endif()

# CUDA graphics interop holds the D3D11 API lock: a source scan (portable) and,
# on Windows, the lock itself on a real D3D11 device (no CUDA or GPU needed).
add_executable(D3D11InteropLockTests EXCLUDE_FROM_ALL tests/D3D11InteropLockTests.cpp)
target_include_directories(D3D11InteropLockTests PRIVATE src)
target_compile_features(D3D11InteropLockTests PRIVATE cxx_std_20)
target_compile_definitions(D3D11InteropLockTests PRIVATE DV_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(PS5DV_WIN)
  target_compile_definitions(D3D11InteropLockTests PRIVATE ${PS5DV_WIN_DEFS})
  target_compile_options(D3D11InteropLockTests PRIVATE /W4 /EHsc /utf-8 /permissive-)
  target_link_libraries(D3D11InteropLockTests PRIVATE d3d11)
endif()

add_executable(FrameGenerationTests EXCLUDE_FROM_ALL tests/FrameGenerationTests.cpp)
target_include_directories(FrameGenerationTests PRIVATE src)
target_compile_features(FrameGenerationTests PRIVATE cxx_std_20)

if(PS5DV_WIN)
  add_executable(RendererFrameGenerationTests EXCLUDE_FROM_ALL
    tests/RendererFrameGenerationTests.cpp src/Renderer.cpp src/Log.cpp)
  target_include_directories(RendererFrameGenerationTests PRIVATE src)
  target_compile_features(RendererFrameGenerationTests PRIVATE cxx_std_20)
  target_compile_definitions(RendererFrameGenerationTests PRIVATE ${PS5DV_WIN_DEFS})
  target_compile_options(RendererFrameGenerationTests PRIVATE /EHsc /utf-8)
  target_link_libraries(RendererFrameGenerationTests PRIVATE
    mfplat mfreadwrite mf mfuuid d3d11 dxgi d3dcompiler d2d1 dwrite
    windowscodecs ole32 user32 gdi32 shell32)
endif()
