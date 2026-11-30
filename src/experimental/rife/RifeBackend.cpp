#include "RifeBackend.h"

#include "TrtBuilder.h"
#include "TrtEngine.h"

#include <cstdlib>
#include <stdexcept>

#ifdef DIRECTVIEW_RIFE_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace rife {
namespace {

std::string Sanitize(std::string s) {
    for (char& c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.')) c = '_';
    return s;
}

std::filesystem::path CacheDir() {
#ifdef _WIN32
    if (const char* local = std::getenv("LOCALAPPDATA"))
        return std::filesystem::path(local) / "PS5DirectView" / "rife";
#endif
    return std::filesystem::temp_directory_path() / "PS5DirectView" / "rife";
}

void CheckDims(const dvtrt::TensorInfo* t, const char* name, const ModelInfo& m, bool half) {
    if (!t) throw dvtrt::TrtError(std::string("The engine has no tensor '") + name +
                                  "'. It was not built from a DirectView RIFE export.");
    const auto& d = t->shape;
    if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3 || d.d[2] != m.paddedH || d.d[3] != m.paddedW)
        throw dvtrt::TrtError(std::string("Tensor '") + name + "' is " + dvtrt::DimsToString(d) +
                              ", expected [1,3," + std::to_string(m.paddedH) + "," +
                              std::to_string(m.paddedW) + "]. Rebuild the engine from the current ONNX.");
    const auto want = half ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT;
    if (t->type != want)
        throw dvtrt::TrtError(std::string("Tensor '") + name + "' has the wrong data type for a " +
                              (half ? "FP16" : "FP32") + " export. Rebuild the engine.");
}

class TensorRtBackend final : public Backend {
public:
    TensorRtBackend(const std::filesystem::path& engine, const ModelInfo& m, int device)
        : engine_(engine, device), half_(m.precision == "fp16") {
        CheckDims(engine_.Find("img0"), "img0", m, half_);
        CheckDims(engine_.Find("img1"), "img1", m, half_);
        CheckDims(engine_.Find("mid"), "mid", m, half_);
        in0_ = engine_.TensorBuffer("img0");
        in1_ = engine_.TensorBuffer("img1");
        out_ = engine_.TensorBuffer("mid");
        const auto gpu = dvtrt::QueryGpu(device);
        name_ = "TensorRT " + std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) +
                (half_ ? " FP16" : " FP32") + " on " + gpu.name;
    }
    void* Input0() override { return in0_; }
    void* Input1() override { return in1_; }
    const void* Output() override { return out_; }
    bool Half() const override { return half_; }
    void Enqueue() override { engine_.Enqueue(); }
    cudaStream_t Stream() const override { return engine_.Stream(); }
    std::string Name() const override { return name_; }

private:
    dvtrt::TrtEngine engine_;
    bool half_;
    void *in0_ = nullptr, *in1_ = nullptr, *out_ = nullptr;
    std::string name_;
};

} // namespace

std::filesystem::path EngineCachePath(const std::filesystem::path& onnx, int device) {
    const auto gpu = dvtrt::QueryGpu(device);
    std::error_code ec;
    const auto size = std::filesystem::file_size(onnx, ec);
    // Size + timestamp: re-exporting the ONNX gives a new engine automatically.
    const auto stamp = std::filesystem::last_write_time(onnx, ec).time_since_epoch().count();
    const std::string name = Sanitize(onnx.stem().string()) + "_" + Sanitize(gpu.name) + "_sm" +
                             std::to_string(gpu.computeMajor) + std::to_string(gpu.computeMinor) + "_trt" +
                             std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "_" +
                             std::to_string(size) + "_" + std::to_string(static_cast<long long>(stamp % 1000000007LL)) +
                             ".engine";
    return CacheDir() / name;
}

void BuildTensorRtEngine(const std::filesystem::path& onnx, const std::filesystem::path& engine, int device,
                         const std::function<void(const std::string&)>& progress) {
    std::filesystem::create_directories(engine.parent_path());
    dvtrt::BuildOptions o;
    o.onnx = onnx;
    o.engine = engine;
    o.device = device;
    // RIFE at 2560x1472 needs a few hundred MB of activations; 1 GiB of
    // workspace leaves the 8 GB 2070 Super plenty for capture and display.
    o.workspaceBytes = size_t(1) << 30;
    dvtrt::BuildEngineFromOnnx(o, progress);
}

std::unique_ptr<Backend> CreateTensorRtBackend(const std::filesystem::path& engine, const ModelInfo& m,
                                               int device) {
    return std::make_unique<TensorRtBackend>(engine, m, device);
}

#ifdef DIRECTVIEW_RIFE_ORT

namespace {
class OrtCudaBackend final : public Backend {
public:
    OrtCudaBackend(const std::filesystem::path& onnx, const ModelInfo& m, int device)
        : half_(m.precision == "fp16"), env_(ORT_LOGGING_LEVEL_WARNING, "DirectView-RIFE"),
          mem_("Cuda", OrtDeviceAllocator, device, OrtMemTypeDefault) {
        dvtrt::CudaCheck(cudaSetDevice(device), "cudaSetDevice");
        const size_t elems = size_t(3) * m.paddedW * m.paddedH;
        const size_t bytes = elems * (half_ ? 2 : 4);
        in0_.Ensure(bytes, "RIFE input buffer");
        in1_.Ensure(bytes, "RIFE input buffer");
        out_.Ensure(bytes, "RIFE output buffer");

        const OrtApi& api = Ort::GetApi();
        OrtCUDAProviderOptionsV2* cuda = nullptr;
        Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
        const std::string dev = std::to_string(device);
        const char* keys[] = {"device_id", "cudnn_conv_algo_search", "do_copy_in_default_stream"};
        const char* vals[] = {dev.c_str(), "HEURISTIC", "1"};
        Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, keys, vals, 3));
        // Run on our stream so pack -> infer -> unpack stays ordered without syncs.
        Ort::ThrowOnError(api.UpdateCUDAProviderOptionsWithValue(cuda, "user_compute_stream", stream_.Get()));
        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AppendExecutionProvider_CUDA_V2(*cuda);
        api.ReleaseCUDAProviderOptions(cuda);
#ifdef _WIN32
        session_ = Ort::Session(env_, onnx.wstring().c_str(), so);
#else
        session_ = Ort::Session(env_, onnx.string().c_str(), so);
#endif
        const int64_t shape[] = {1, 3, m.paddedH, m.paddedW};
        const auto type = half_ ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        auto wrap = [&](dvtrt::DeviceBuffer& b) {
            return Ort::Value::CreateTensor(mem_, b.Get(), bytes, shape, 4, type);
        };
        binding_ = Ort::IoBinding(session_);
        binding_.BindInput("img0", wrap(in0_));
        binding_.BindInput("img1", wrap(in1_));
        binding_.BindOutput("mid", wrap(out_));
        name_ = std::string("ONNX Runtime ") + Ort::GetVersionString() + " CUDA EP" + (half_ ? " FP16" : " FP32");
    }
    void* Input0() override { return in0_.Get(); }
    void* Input1() override { return in1_.Get(); }
    const void* Output() override { return out_.Get(); }
    bool Half() const override { return half_; }
    void Enqueue() override { session_.Run(Ort::RunOptions{nullptr}, binding_); }
    cudaStream_t Stream() const override { return stream_.Get(); }
    std::string Name() const override { return name_; }

private:
    bool half_;
    dvtrt::CudaStream stream_;
    dvtrt::DeviceBuffer in0_, in1_, out_;
    Ort::Env env_;
    Ort::MemoryInfo mem_;
    Ort::Session session_{nullptr};
    Ort::IoBinding binding_{nullptr};
    std::string name_;
};
} // namespace

bool OrtCudaAvailable() { return true; }
std::unique_ptr<Backend> CreateOrtCudaBackend(const std::filesystem::path& onnx, const ModelInfo& m, int device) {
    try {
        return std::make_unique<OrtCudaBackend>(onnx, m, device);
    } catch (const Ort::Exception& e) {
        throw std::runtime_error(std::string("ONNX Runtime CUDA could not load the model: ") + e.what());
    }
}

#else

bool OrtCudaAvailable() { return false; }
std::unique_ptr<Backend> CreateOrtCudaBackend(const std::filesystem::path&, const ModelInfo&, int) {
    throw std::runtime_error("This build has no ONNX Runtime CUDA backend. Rebuild with "
                             "-DONNXRUNTIME_ROOT=<onnxruntime-win-x64-gpu folder>, or use TensorRT.");
}

#endif

} // namespace rife
