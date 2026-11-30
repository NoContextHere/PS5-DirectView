#pragma once
// Inference backends for RIFE v4.26. Both run the same exported ONNX graph
// (tools/rife/export_onnx.py): inputs img0/img1 [1,3,H,W], output mid.
//
//  * TensorRT (preferred): engine built once on the user's GPU from the ONNX,
//    cached under %LOCALAPPDATA%\PS5DirectView\rife\, FP16 or FP32 as exported.
//  * CUDA fallback: ONNX Runtime with the CUDA execution provider, for GPUs or
//    driver setups where TensorRT is not usable. Only compiled when the build
//    is pointed at an ONNX Runtime GPU package (ONNXRUNTIME_ROOT).
//
// Both use device buffers owned here; RifeStage packs into Input0/Input1 and
// unpacks from Output on Stream(), so no frame data touches the CPU.

#include "RifeModelInfo.h"

#include <cuda_runtime_api.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace rife {

class Backend {
public:
    virtual ~Backend() = default;
    virtual void* Input0() = 0;
    virtual void* Input1() = 0;
    virtual const void* Output() = 0;
    virtual bool Half() const = 0;          // FP16 tensors (else FP32)
    virtual void Enqueue() = 0;              // queue inference on Stream(), no sync
    virtual cudaStream_t Stream() const = 0;
    virtual std::string Name() const = 0;    // shown as "backend in use"
};

// Where the TensorRT engine for this ONNX + GPU + TensorRT version lives.
std::filesystem::path EngineCachePath(const std::filesystem::path& onnx, int cudaDevice);

// Loads a cached engine. Throws dvtrt::TrtError with a clear reason.
std::unique_ptr<Backend> CreateTensorRtBackend(const std::filesystem::path& engine,
                                               const ModelInfo& model, int cudaDevice);

// Builds the engine (blocking, seconds to minutes). Call off the render thread.
void BuildTensorRtEngine(const std::filesystem::path& onnx, const std::filesystem::path& engine,
                         int cudaDevice, const std::function<void(const std::string&)>& progress);

// ONNX Runtime CUDA EP. Throws std::runtime_error when unavailable.
bool OrtCudaAvailable();
std::unique_ptr<Backend> CreateOrtCudaBackend(const std::filesystem::path& onnx,
                                              const ModelInfo& model, int cudaDevice);

} // namespace rife
