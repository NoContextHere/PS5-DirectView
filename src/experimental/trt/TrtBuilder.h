#pragma once
// ONNX -> TensorRT engine builder, used for first-run builds on the user's own
// GPU (engines are not portable between GPUs or TensorRT versions).
//
// TensorRT 11 builds strongly typed networks: FP16 vs FP32 comes from the ONNX
// file. Export an FP16 ONNX (tools/nire/export_onnx.py --precision fp16) to get
// an FP16 engine.

#include "TrtEngine.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace dvtrt {

struct ShapeProfile {
    std::string input;           // ONNX input name; empty = the model's first input
    nvinfer1::Dims min{}, opt{}, max{};
};

struct BuildOptions {
    std::filesystem::path onnx;
    std::filesystem::path engine;             // output .engine
    std::filesystem::path timingCache;        // empty = "<engine>.timing.cache"
    std::vector<ShapeProfile> profiles;       // required for dynamic inputs
    size_t workspaceBytes = size_t(1) << 30;  // 1 GiB; keep well under 8 GB
    int device = 0;
    int optimizationLevel = 3;                // TensorRT default
};

// Builds and writes the engine plus its .json sidecar. Blocks for seconds to
// minutes, so call it off the render thread. `progress` gets short status text.
// Only one build runs at a time per process; a second caller waits its turn.
// Throws TrtError on failure.
void BuildEngineFromOnnx(const BuildOptions& options,
                         const std::function<void(const std::string&)>& progress = {});

} // namespace dvtrt
