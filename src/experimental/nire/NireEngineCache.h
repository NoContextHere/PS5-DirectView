#pragma once
// Where NIRE keeps the TensorRT engines it builds from an .onnx file, and how
// it builds them. Shared by the NIRE stage and the GPU self-check
// (PS5DirectView-SelfCheck.exe), so the self-check builds exactly the engine
// file DirectView loads later, and DirectView's first start after a self-check
// needs no build.
//
// Built only with -DDIRECTVIEW_ENABLE_NIRE=ON (Windows + NVIDIA).

#include "../trt/TrtEngine.h"

#include <filesystem>
#include <functional>
#include <string>

namespace nire {

// %LOCALAPPDATA%\PS5DirectView\nire\engines (the model's own folder when there
// is no data folder).
std::filesystem::path EngineDirectory(const std::filesystem::path& model);

// The cached engine for this model, GPU, TensorRT version and exact input size.
std::filesystem::path CachedEnginePath(const std::filesystem::path& model, const dvtrt::GpuInfo& gpu, int inputW,
                                       int inputH);

// One timing cache per GPU and TensorRT version, shared by every NIRE engine:
// rebuilds and new sizes take seconds instead of minutes.
std::filesystem::path TimingCachePath(const std::filesystem::path& model, const dvtrt::GpuInfo& gpu);

// The engine exists and its sidecar says it was built for this GPU and TensorRT.
bool EngineUsable(const std::filesystem::path& engine, const dvtrt::GpuInfo& gpu);

// Builds an exact-shape engine (min = opt = max = 1x3xHxW). Blocks for seconds
// to minutes; throws dvtrt::TrtError.
void BuildEngine(const std::filesystem::path& onnx, const std::filesystem::path& engine,
                 const std::filesystem::path& timingCache, int device, int inputW, int inputH,
                 const std::function<void(const std::string&)>& progress = {});

} // namespace nire
