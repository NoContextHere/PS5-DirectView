#include "TrtEngine.h"

#include "experimental/ModelCatalog.h" // modelcat::PathText

#include <NvInfer.h>
#include <NvInferVersion.h>

#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
  #include <windows.h>
#endif
#include <chrono>
#include <fstream>
#include <mutex>
#include <sstream>

namespace dvtrt {

// ---------------------------------------------------------------- logging

void Logger::log(Severity severity, const char* msg) noexcept {
    // kVERBOSE is thousands of lines per engine build; it is never logged.
    // kINFO goes to the DirectView log only with verbose logging on.
    if (severity > Severity::kINFO) return;
    const dvlog::Level level = severity <= Severity::kERROR ? dvlog::Level::Error
                             : severity == Severity::kWARNING ? dvlog::Level::Warn
                             : dvlog::Level::Verbose;
    DV_LOG(level, "tensorrt", "%s", msg);
    if (severity <= Severity::kERROR) {
        std::lock_guard<std::mutex> lock(mutex_);
        lastError_ = msg;
    }
}

std::string Logger::LastError() const { std::lock_guard<std::mutex> lock(mutex_); return lastError_; }
void Logger::ClearErrors() { std::lock_guard<std::mutex> lock(mutex_); lastError_.clear(); }

Logger& GlobalLogger() { static Logger logger; return logger; }

// ---------------------------------------------------------------- versions

const char* DataTypeName(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return "FP32";
        case nvinfer1::DataType::kHALF: return "FP16";
        case nvinfer1::DataType::kBF16: return "BF16";
        case nvinfer1::DataType::kINT32: return "INT32";
        case nvinfer1::DataType::kINT64: return "INT64";
        case nvinfer1::DataType::kINT8: return "INT8";
        case nvinfer1::DataType::kUINT8: return "UINT8";
        case nvinfer1::DataType::kBOOL: return "BOOL";
        case nvinfer1::DataType::kFP8: return "FP8";
        default: return "?";
    }
}

void LogRuntimeOnce(int device) {
    static std::once_flag once;
    std::call_once(once, [device] {
        int runtime = 0, driver = 0;
        cudaRuntimeGetVersion(&runtime);
        cudaDriverGetVersion(&driver);
        const int trt = getInferLibVersion();
        // TensorRT 10+ encodes major*10000 + minor*100 + patch.
        LOG_INFO("trt", "TensorRT headers %d.%d.%d, runtime DLL %d.%d.%d%s",
                 NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
                 trt / 10000, (trt / 100) % 100, trt % 100,
                 trt / 10000 != NV_TENSORRT_MAJOR || (trt / 100) % 100 != NV_TENSORRT_MINOR
                     ? "  <-- MISMATCH: put the matching nvinfer DLLs next to the exe" : "");
        LOG_INFO("trt", "CUDA runtime %d.%d (static), driver supports CUDA %d.%d%s",
                 runtime / 1000, (runtime % 1000) / 10, driver / 1000, (driver % 1000) / 10,
                 driver < runtime ? "  <-- driver too old for this CUDA runtime: update the NVIDIA driver" : "");
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            size_t freeMem = 0, totalMem = 0;
            cudaMemGetInfo(&freeMem, &totalMem);
            LOG_INFO("trt", "CUDA device %d: %s, compute %d.%d, %d SMs, %zu MB total, %zu MB free",
                     device, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                     totalMem >> 20, freeMem >> 20);
        }
    });
}

// ---------------------------------------------------------------- GPU info

GpuInfo QueryGpu(int device) {
    GpuInfo info;
    info.device = device;
    cudaDeviceProp prop{};
    CudaCheck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    info.name = prop.name;
    info.computeMajor = prop.major;
    info.computeMinor = prop.minor;
    CudaCheck(cudaSetDevice(device), "cudaSetDevice");
    CudaCheck(cudaMemGetInfo(&info.freeMemory, &info.totalMemory), "cudaMemGetInfo");
    return info;
}

// ---------------------------------------------------------------- sidecar

std::filesystem::path MetaPathFor(const std::filesystem::path& engine) {
    auto p = engine;
    p += ".json";
    return p;
}

bool ReadEngineMeta(const std::filesystem::path& engine, EngineMeta& out) {
    std::ifstream in(MetaPathFor(engine), std::ios::binary);
    if (!in) return false;
    std::stringstream ss; ss << in.rdbuf();
    return ParseEngineMeta(ss.str(), out);
}

void WriteEngineMeta(const std::filesystem::path& engine, const EngineMeta& m) {
    std::ofstream out(MetaPathFor(engine), std::ios::binary | std::ios::trunc);
    out << FormatEngineMeta(m);
}

std::string CheckEngineCompatible(const EngineMeta& meta, const GpuInfo& gpu) {
    std::ostringstream why;
    if (meta.trtMajor != NV_TENSORRT_MAJOR || meta.trtMinor != NV_TENSORRT_MINOR) {
        why << "This engine was built with TensorRT " << meta.trtMajor << "." << meta.trtMinor
            << ", but DirectView uses TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR
            << ". Rebuild it from the .onnx file on this PC.";
        return why.str();
    }
    if (meta.computeMajor != gpu.computeMajor || meta.computeMinor != gpu.computeMinor) {
        why << "This engine was built for a GPU with compute capability " << meta.computeMajor << "."
            << meta.computeMinor << " (" << meta.gpuName << "), but this GPU is " << gpu.name << " ("
            << gpu.computeMajor << "." << gpu.computeMinor << "). Rebuild it from the .onnx file on this PC.";
        return why.str();
    }
    return {};
}

// ---------------------------------------------------------------- helpers

size_t ElementSize(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kBF16: return 2;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kINT64: return 8;
        case nvinfer1::DataType::kINT8: return 1;
        case nvinfer1::DataType::kUINT8: return 1;
        case nvinfer1::DataType::kBOOL: return 1;
        case nvinfer1::DataType::kFP8: return 1;
        default: throw TrtError("Unsupported TensorRT tensor data type in engine.");
    }
}

std::string DimsToString(const nvinfer1::Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) { if (i) s += "x"; s += std::to_string(d.d[i]); }
    return s + "]";
}

namespace {
int64_t Volume(const nvinfer1::Dims& d) {
    int64_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) { if (d.d[i] < 0) return -1; v *= d.d[i]; }
    return v;
}
// DIRECTVIEW_TRT_CUDA_GRAPH=0 (or off/false/no) disables CUDA graph replay.
bool GraphsAllowedByEnvironment() {
    const char* v = std::getenv("DIRECTVIEW_TRT_CUDA_GRAPH");
    if (!v) return true;
    const std::string s(v);
    return !(s == "0" || s == "off" || s == "OFF" || s == "false" || s == "FALSE" || s == "no" || s == "NO");
}
std::string CudaErrorText(cudaError_t e) { return std::string(cudaGetErrorName(e)) + " (" + cudaGetErrorString(e) + ")"; }
std::vector<char> ReadFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto size = static_cast<size_t>(in.tellg());
    std::vector<char> data(size);
    in.seekg(0);
    in.read(data.data(), static_cast<std::streamsize>(size));
    return data;
}
} // namespace

// ---------------------------------------------------------------- engine

struct TrtEngine::Rt {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    ~Rt() { context.reset(); engine.reset(); runtime.reset(); }
};

TrtEngine::TrtEngine(const std::filesystem::path& enginePath, int device)
    : device_(device), rt_(std::make_unique<Rt>()) {
    const auto started = std::chrono::steady_clock::now();
    LOG_INFO("trt", "Loading engine %s on CUDA device %d", modelcat::PathText(enginePath).c_str(), device);
    CudaCheck(cudaSetDevice(device), "cudaSetDevice");
    LogRuntimeOnce(device);
    const GpuInfo gpu = QueryGpu(device);
    if (gpu.computeMajor * 10 + gpu.computeMinor < 75)
        throw TrtError("GPU " + gpu.name + " is older than Turing (compute capability 7.5); TensorRT " +
                       std::to_string(NV_TENSORRT_MAJOR) + " does not support it.");

    if (!std::filesystem::exists(enginePath))
        throw TrtError("Engine file not found: " + modelcat::PathText(enginePath));

    EngineMeta meta;
    if (ReadEngineMeta(enginePath, meta)) {
        LOG_INFO("trt", "Engine sidecar: TensorRT %d.%d.%d, built for %s (compute %d.%d) from %s",
                 meta.trtMajor, meta.trtMinor, meta.trtPatch, meta.gpuName.c_str(), meta.computeMajor,
                 meta.computeMinor, meta.source.c_str());
        const std::string why = CheckEngineCompatible(meta, gpu);
        if (!why.empty()) throw TrtError(why);
    } else {
        LOG_WARN("trt", "No .json sidecar next to the engine; can't pre-check its TensorRT/GPU version");
    }

    const std::vector<char> blob = ReadFile(enginePath);
    if (blob.empty()) throw TrtError("Could not read engine file: " + modelcat::PathText(enginePath));

    GlobalLogger().ClearErrors();
    rt_->runtime.reset(nvinfer1::createInferRuntime(GlobalLogger()));
    if (!rt_->runtime) throw TrtError("Could not create the TensorRT runtime (is nvinfer installed?).");
    rt_->engine.reset(rt_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!rt_->engine) {
        std::string why = GlobalLogger().LastError();
        throw TrtError("TensorRT could not load " + modelcat::PathText(enginePath.filename()) +
                       ". It was probably built with a different TensorRT version or GPU; rebuild it on this PC." +
                       (why.empty() ? "" : " TensorRT said: " + why));
    }

    const int64_t activation = rt_->engine->getDeviceMemorySizeV2();
    size_t freeMem = 0, totalMem = 0;
    CudaCheck(cudaMemGetInfo(&freeMem, &totalMem), "cudaMemGetInfo");
    LOG_INFO("trt", "Deserialized %zu MB engine; activations need %lld MB, %zu of %zu MB VRAM free",
             blob.size() >> 20, static_cast<long long>(activation >> 20), freeMem >> 20, totalMem >> 20);
    if (activation > 0 && static_cast<size_t>(activation) > freeMem)
        throw TrtError("Engine needs " + std::to_string(activation >> 20) + " MB of GPU memory but only " +
                       std::to_string(freeMem >> 20) + " MB is free. Try tiling or a smaller model.", true);

    rt_->context.reset(rt_->engine->createExecutionContext());
    if (!rt_->context)
        throw TrtError("Could not create a TensorRT execution context (likely out of GPU memory). " +
                       GlobalLogger().LastError(), true);

    const int n = rt_->engine->getNbIOTensors();
    tensors_.reserve(n);
    for (int i = 0; i < n; ++i) {
        TensorInfo t;
        t.name = rt_->engine->getIOTensorName(i);
        t.isInput = rt_->engine->getTensorIOMode(t.name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
        t.type = rt_->engine->getTensorDataType(t.name.c_str());
        t.shape = rt_->engine->getTensorShape(t.name.c_str());
        if (rt_->engine->getTensorFormat(t.name.c_str()) != nvinfer1::TensorFormat::kLINEAR)
            throw TrtError("Tensor '" + t.name + "' is not in linear (NCHW) layout; rebuild the engine with linear I/O.");
        LOG_INFO("trt", "  %s '%s' %s %s", t.isInput ? "input " : "output", t.name.c_str(),
                 DataTypeName(t.type), DimsToString(t.shape).c_str());
        tensors_.push_back(std::move(t));
    }
    bindings_.resize(tensors_.size());
    graphsEnabled_ = GraphsAllowedByEnvironment();
    if (!graphsEnabled_) LOG_INFO("trt", "CUDA graph replay is off (DIRECTVIEW_TRT_CUDA_GRAPH)");
    LOG_INFO("trt", "Engine ready in %.0f ms",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
}

TrtEngine::~TrtEngine() {
    if (stream_.Get()) cudaStreamSynchronize(stream_.Get()); // never free memory the GPU is still using
    DropGraph();
    bindings_.clear();
    rt_.reset();
}

const TensorInfo* TrtEngine::Find(const std::string& name) const {
    for (const auto& t : tensors_) if (t.name == name) return &t;
    return nullptr;
}
const TensorInfo& TrtEngine::FirstInput() const {
    for (const auto& t : tensors_) if (t.isInput) return t;
    throw TrtError("Engine has no inputs.");
}
const TensorInfo& TrtEngine::FirstOutput() const {
    for (const auto& t : tensors_) if (!t.isInput) return t;
    throw TrtError("Engine has no outputs.");
}

void TrtEngine::SetInputShape(const std::string& name, const nvinfer1::Dims& dims) {
    const auto current = rt_->context->getTensorShape(name.c_str());
    bool same = current.nbDims == dims.nbDims;
    for (int i = 0; same && i < dims.nbDims; ++i) same = current.d[i] == dims.d[i];
    if (same && !shapesDirty_) return;
    LOG_INFO("trt", "Input '%s' shape -> %s", name.c_str(), DimsToString(dims).c_str());
    if (!rt_->context->setInputShape(name.c_str(), dims))
        throw TrtError("Input shape " + DimsToString(dims) + " is outside the engine's optimisation profile for '" +
                       name + "'. Rebuild the engine with a profile that covers this resolution. " +
                       GlobalLogger().LastError());
    shapesDirty_ = true;
}

nvinfer1::Dims TrtEngine::CurrentShape(const std::string& name) const {
    return rt_->context->getTensorShape(name.c_str());
}

void TrtEngine::AllocateBuffers() {
    DropGraph(); // a graph holds the old shapes and buffer addresses
    for (size_t i = 0; i < tensors_.size(); ++i) {
        const auto& t = tensors_[i];
        const auto shape = rt_->context->getTensorShape(t.name.c_str());
        const int64_t count = Volume(shape);
        if (count < 0)
            throw TrtError("Tensor '" + t.name + "' still has a dynamic shape " + DimsToString(shape) +
                           "; call SetInputShape for every dynamic input first.");
        bindings_[i].owned.Ensure(static_cast<size_t>(count) * ElementSize(t.type), "Allocate TensorRT I/O buffer");
        LOG_VERBOSE("trt", "Buffer '%s' %s %s = %.1f MB", t.name.c_str(), DataTypeName(t.type),
                    DimsToString(shape).c_str(),
                    static_cast<double>(count) * ElementSize(t.type) / (1 << 20));
        if (!rt_->context->setTensorAddress(t.name.c_str(), bindings_[i].owned.Get()))
            throw TrtError("setTensorAddress failed for '" + t.name + "'. " + GlobalLogger().LastError());
    }
    shapesDirty_ = false;
}

void* TrtEngine::TensorBuffer(const std::string& name) {
    if (shapesDirty_) AllocateBuffers();
    for (size_t i = 0; i < tensors_.size(); ++i)
        if (tensors_[i].name == name) return bindings_[i].owned.Get();
    throw TrtError("Engine has no tensor named '" + name + "'.");
}

void TrtEngine::Enqueue() {
    if (shapesDirty_) AllocateBuffers();
    const cudaStream_t s = stream_.Get();
    // The first run after a shape change goes through enqueueV3 on its own:
    // TensorRT does deferred per-shape setup there, which must not be captured.
    if (!graph_ && warmedUp_ && graphsEnabled_ && graphFailure_.empty()) TryCaptureGraph();
    if (graph_) {
        const cudaError_t e = cudaGraphLaunch(graph_, s);
        if (e == cudaSuccess) return;
        cudaGetLastError();
        GraphFailed("cudaGraphLaunch failed: " + CudaErrorText(e)); // this run goes through enqueueV3 below
    }
    if (!rt_->context->enqueueV3(s))
        throw TrtError("TensorRT inference failed to enqueue. " + GlobalLogger().LastError());
    warmedUp_ = true;
}

// Records one enqueueV3 into a graph (nothing runs while capturing). Thread-
// local capture mode: CUDA calls other threads make meanwhile (the other
// stage, an engine build) are not affected.
void TrtEngine::TryCaptureGraph() {
    const cudaStream_t s = stream_.Get();
    cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) {
        cudaGetLastError();
        GraphFailed("cudaStreamBeginCapture failed: " + CudaErrorText(e));
        return;
    }
    const bool enqueued = rt_->context->enqueueV3(s);
    cudaGraph_t graph = nullptr;
    e = cudaStreamEndCapture(s, &graph); // always ends the capture, even after a failed enqueue
    if (!enqueued || e != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
        GraphFailed(!enqueued ? "TensorRT could not enqueue while capturing. " + GlobalLogger().LastError()
                              : "cudaStreamEndCapture failed: " + CudaErrorText(e));
        return;
    }
    size_t nodes = 0;
    cudaGraphGetNodes(graph, nullptr, &nodes);
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess || !exec) {
        cudaGetLastError();
        GraphFailed("cudaGraphInstantiate failed: " + CudaErrorText(e));
        return;
    }
    graph_ = exec;
    LOG_INFO("trt", "Inference captured as a CUDA graph (%zu nodes): each run is now one launch", nodes);
}

void TrtEngine::DropGraph() {
    if (graph_) {
        // Replays already queued keep the executable graph alive until they finish.
        cudaGraphExecDestroy(graph_);
        graph_ = nullptr;
    }
    warmedUp_ = false;
}

void TrtEngine::GraphFailed(const std::string& why) {
    DropGraph();
    graphFailure_ = why;
    LOG_WARN("trt", "CUDA graph replay off for this engine, using plain enqueueV3: %s", why.c_str());
}

void TrtEngine::SetGraphsEnabled(bool enabled) {
    if (!enabled) DropGraph();
    graphsEnabled_ = enabled;
}

std::string TrtEngine::LaunchMode() const {
    if (graph_) return "CUDA graph";
    if (!graphFailure_.empty()) return "enqueueV3 (CUDA graph failed: " + graphFailure_ + ")";
    if (!graphsEnabled_) return "enqueueV3 (CUDA graph off)";
    return "enqueueV3 (CUDA graph after the first run)";
}

int64_t TrtEngine::ActivationBytes() const { return rt_->engine->getDeviceMemorySizeV2(); }

int64_t TrtEngine::IoBytes() const {
    int64_t total = 0;
    for (const auto& b : bindings_) total += static_cast<int64_t>(b.owned.Bytes());
    return total;
}

} // namespace dvtrt
