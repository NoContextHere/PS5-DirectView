#pragma once
// Inference backends for RIFE 4.x. Both run the same exported ONNX graph
// (tools/rife/export_onnx.py): inputs img0/img1 [1,3,H,W] (+ an optional
// timestep [1,1,1,1]), output mid [1,3,H,W]. H and W are the capture size
// padded to the model's pad multiple; a backend is created for one size.
//
//  * TensorRT (preferred): engine built once per GPU and padded size from the
//    ONNX, cached under %LOCALAPPDATA%\PS5DirectView\rife\, FP16 or FP32 as
//    exported.
//  * CUDA fallback: ONNX Runtime with the CUDA execution provider, for GPUs or
//    driver setups where TensorRT is not usable. Only compiled when the build
//    is pointed at an ONNX Runtime GPU package (ONNXRUNTIME_ROOT).
//
// Both use device buffers owned here; RifeStage packs into Input0/Input1 and
// unpacks from Output on Stream(), so no frame data touches the CPU.

#include "RifeModelInfo.h"

#include <cuda_runtime_api.h>

#include <cstdint>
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
    // TensorRT: how runs are launched (dvtrt::TrtEngine::LaunchMode); empty otherwise.
    virtual std::string LaunchMode() const { return {}; }
};

// IEEE half bits for a float (round to nearest even). Portable; used to
// write the timestep into an FP16 input.
std::uint16_t FloatToHalfBits(float value);

// Where the TensorRT engine for this ONNX + GPU + TensorRT version + padded
// size lives.
std::filesystem::path EngineCachePath(const std::filesystem::path& onnx, int cudaDevice, int paddedW, int paddedH);

// Loads a cached engine and binds it for paddedW x paddedH. Throws
// dvtrt::TrtError with a clear reason.
std::unique_ptr<Backend> CreateTensorRtBackend(const std::filesystem::path& engine, const ModelInfo& model,
                                               int cudaDevice, int paddedW, int paddedH);

// Builds the engine for paddedW x paddedH (blocking, seconds to minutes).
// Call off the render thread.
void BuildTensorRtEngine(const std::filesystem::path& onnx, const std::filesystem::path& engine,
                         const ModelInfo& model, int cudaDevice, int paddedW, int paddedH,
                         const std::function<void(const std::string&)>& progress);

// ONNX Runtime CUDA EP. Throws std::runtime_error when unavailable.
std::unique_ptr<Backend> CreateOrtCudaBackend(const std::filesystem::path& onnx, const ModelInfo& model,
                                              int cudaDevice, int paddedW, int paddedH);

} // namespace rife
