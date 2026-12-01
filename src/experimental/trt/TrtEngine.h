#pragma once
// Shared TensorRT runtime wrapper for DirectView's experimental neural stages.
//
// Design rules (from the NIRE/RIFE latency requirements):
//  * The engine and its execution context are created once and reused.
//  * Device buffers are allocated once per shape and reused every frame.
//  * Enqueue() only queues work on the stream. It never synchronises.
//  * After one plain run per input shape, inference is captured once as a
//    CUDA graph and replayed with a single launch per run (less CPU launch
//    work, no gaps between kernels). Any capture problem falls back to plain
//    enqueueV3 for that engine, logged once; DIRECTVIEW_TRT_CUDA_GRAPH=0
//    turns graphs off.
//  * Every failure becomes a dvtrt::TrtError with a message a user can act on.
//
// TensorRT 11 networks are always strongly typed, so the precision of an
// engine (FP16 or FP32) is decided by the ONNX file it was built from. The
// wrapper reports each tensor's DataType so callers can pick their pack and
// unpack kernels.

#include "CudaUtil.h"
#include "EngineMeta.h"

#include <NvInferRuntime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace dvtrt {

// Collects TensorRT log output. Errors are kept so they can be shown to the
// user when a load/build fails.
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
    std::string LastError() const;
    void ClearErrors();
private:
    mutable std::mutex mutex_;
    std::string lastError_;
};
Logger& GlobalLogger();

struct GpuInfo {
    int device = 0;
    std::string name;
    int computeMajor = 0;
    int computeMinor = 0;
    size_t totalMemory = 0;
    size_t freeMemory = 0;
};
GpuInfo QueryGpu(int device);

// "<engine>.json" sidecar (EngineMeta.h has the format).
std::filesystem::path MetaPathFor(const std::filesystem::path& engine);
bool ReadEngineMeta(const std::filesystem::path& engine, EngineMeta& out);
void WriteEngineMeta(const std::filesystem::path& engine, const EngineMeta& meta);
// Returns an empty string when compatible, otherwise a human-readable reason.
std::string CheckEngineCompatible(const EngineMeta& meta, const GpuInfo& gpu);

struct TensorInfo {
    std::string name;
    bool isInput = false;
    nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
    nvinfer1::Dims shape{};        // may contain -1 for dynamic dims until SetInputShape
};

size_t ElementSize(nvinfer1::DataType type);
const char* DataTypeName(nvinfer1::DataType type);
// Logs TensorRT/CUDA runtime + driver versions and the GPU, once per process.
void LogRuntimeOnce(int device);
std::string DimsToString(const nvinfer1::Dims& dims);

class TrtEngine {
public:
    // Loads a serialized engine. Throws TrtError with a clear message if the
    // file is missing, was built for another TensorRT/GPU, or does not fit in
    // GPU memory. `device` must be the CUDA device that matches the D3D11
    // adapter (see dvtrt::CudaDeviceForD3D11).
    TrtEngine(const std::filesystem::path& enginePath, int device);
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    const TensorInfo* Find(const std::string& name) const;
    const TensorInfo& FirstInput() const;
    const TensorInfo& FirstOutput() const;

    // Sets a dynamic input shape. Cheap when the shape is unchanged; output
    // shapes and device buffers are refreshed when it changes.
    void SetInputShape(const std::string& name, const nvinfer1::Dims& dims);
    nvinfer1::Dims CurrentShape(const std::string& name) const;

    // Device memory for a tensor, valid after all dynamic input shapes are set.
    // Allocated by the wrapper and reused; callers may write/read it with their
    // own kernels on Stream().
    void* TensorBuffer(const std::string& name);

    // Queues inference on the stream. Does not wait. Replays a CUDA graph
    // when one is captured for the current shapes (see the top of the file).
    void Enqueue();

    // CUDA graph replay; on unless DIRECTVIEW_TRT_CUDA_GRAPH=0. Turning it off
    // drops a captured graph.
    void SetGraphsEnabled(bool enabled);
    // How runs are launched right now, for logs and the self-check report:
    // "CUDA graph", "enqueueV3 (warming up)", "enqueueV3 (CUDA graph off ...)".
    std::string LaunchMode() const;

    cudaStream_t Stream() const { return stream_.Get(); }
    int Device() const { return device_; }
    // Bytes TensorRT needs for activations (+ the I/O buffers we allocated).
    int64_t ActivationBytes() const;
    int64_t IoBytes() const;

private:
    void AllocateBuffers();
    void TryCaptureGraph();
    void DropGraph();
    void GraphFailed(const std::string& why);

    int device_ = 0;
    struct Rt;  // TensorRT objects, destroyed in the right order
    std::unique_ptr<Rt> rt_;
    CudaStream stream_;
    std::vector<TensorInfo> tensors_;
    struct Binding { dvtrt::DeviceBuffer owned; };
    std::vector<Binding> bindings_;
    bool shapesDirty_ = true;
    // CUDA graph replay (Enqueue).
    cudaGraphExec_t graph_ = nullptr; // captured for the current shapes and buffers
    bool graphsEnabled_ = true;
    bool warmedUp_ = false;           // one plain enqueueV3 since the shapes were set
    std::string graphFailure_;        // non-empty: graphs are off for this engine, and why
};

} // namespace dvtrt
