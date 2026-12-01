#include "RifeBackend.h"

#include "TrtBuilder.h"
#include "TrtEngine.h"

#include "Log.h"
#include "experimental/ModelCatalog.h" // modelcat::PathText

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef DIRECTVIEW_RIFE_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace rife {

std::uint16_t FloatToHalfBits(float value) {
    std::uint32_t f;
    std::memcpy(&f, &value, sizeof f);
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((f >> 23) & 0xFF) - 127 + 15;
    std::uint32_t mant = f & 0x7FFFFFu;
    if (((f >> 23) & 0xFF) == 0xFF) return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u); // overflow -> inf
    if (exp <= 0) {                                                   // subnormal or zero
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        std::uint32_t half = mant >> shift;
        const std::uint32_t rem = mant & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return static_cast<std::uint16_t>(sign | half);
    }
    std::uint32_t half = sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half; // may carry into the exponent: correct
    return static_cast<std::uint16_t>(half);
}

namespace {

std::string Sanitize(std::string s) {
    for (char& c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.')) c = '_';
    return s;
}

// %LOCALAPPDATA%\PS5DirectView\rife, from the wide-character folder the log
// already resolved (getenv's narrow copy loses names outside the ANSI code page).
std::filesystem::path CacheDir() {
    const std::filesystem::path data = dvlog::DataDirectory();
    if (!data.empty()) return data / "rife";
    return std::filesystem::temp_directory_path() / "PS5DirectView" / "rife";
}

nvinfer1::Dims ImageDims(int w, int h) {
    nvinfer1::Dims d{};
    d.nbDims = 4;
    d.d[0] = 1; d.d[1] = 3; d.d[2] = h; d.d[3] = w;
    return d;
}

// Writes t into a 1-element device tensor of the model's dtype.
void WriteTimestep(void* device, bool half, float t, cudaStream_t stream) {
    if (half) {
        const std::uint16_t bits = FloatToHalfBits(t);
        dvtrt::CudaCheck(cudaMemcpyAsync(device, &bits, sizeof bits, cudaMemcpyHostToDevice, stream), "RIFE timestep");
    } else {
        dvtrt::CudaCheck(cudaMemcpyAsync(device, &t, sizeof t, cudaMemcpyHostToDevice, stream), "RIFE timestep");
    }
    dvtrt::CudaCheck(cudaStreamSynchronize(stream), "RIFE timestep"); // host values are on the stack
}

class TensorRtBackend final : public Backend {
public:
    TensorRtBackend(const std::filesystem::path& engine, const ModelInfo& m, int device, int pw, int ph)
        : engine_(engine, device), half_(m.Half()) {
        const auto want = half_ ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT;
        for (const char* name : {"img0", "img1"}) {
            const auto* t = engine_.Find(name);
            if (!t || !t->isInput)
                throw dvtrt::TrtError(std::string("The engine has no input '") + name +
                                      "'. It was not built from a DirectView RIFE export.");
            bool dynamic = false;
            for (int i = 0; i < t->shape.nbDims; ++i) dynamic |= t->shape.d[i] < 0;
            if (dynamic) engine_.SetInputShape(name, ImageDims(pw, ph));
        }
        for (const char* name : {"img0", "img1", "mid"}) {
            const auto* t = engine_.Find(name);
            if (!t) throw dvtrt::TrtError(std::string("The engine has no tensor '") + name +
                                          "'. It was not built from a DirectView RIFE export.");
            const auto d = engine_.CurrentShape(name);
            if (d.nbDims != 4 || d.d[0] != 1 || d.d[1] != 3 || d.d[2] != ph || d.d[3] != pw)
                throw dvtrt::TrtError(std::string("Tensor '") + name + "' is " + dvtrt::DimsToString(d) +
                                      ", expected [1,3," + std::to_string(ph) + "," + std::to_string(pw) +
                                      "]. Rebuild the engine from the current ONNX.");
            if (t->type != want)
                throw dvtrt::TrtError(std::string("Tensor '") + name + "' is " + dvtrt::DataTypeName(t->type) +
                                      " but the model is " + (half_ ? "FP16" : "FP32") + ". Rebuild the engine.");
        }
        if (!m.timestepInput.empty()) {
            const auto* t = engine_.Find(m.timestepInput);
            if (!t || !t->isInput || t->type != want)
                throw dvtrt::TrtError("The engine has no " + std::string(half_ ? "FP16" : "FP32") + " input '" +
                                      m.timestepInput + "' although the model description lists one. "
                                      "Rebuild the engine from the current ONNX.");
            const auto d = engine_.CurrentShape(m.timestepInput);
            std::int64_t volume = 1;
            for (int i = 0; i < d.nbDims; ++i) volume *= d.d[i];
            if (volume != 1)
                throw dvtrt::TrtError("Timestep input '" + m.timestepInput + "' is " + dvtrt::DimsToString(d) +
                                      ", expected one value.");
            WriteTimestep(engine_.TensorBuffer(m.timestepInput), half_, 0.5f, engine_.Stream());
        }
        in0_ = engine_.TensorBuffer("img0");
        in1_ = engine_.TensorBuffer("img1");
        out_ = engine_.TensorBuffer("mid");
        const auto gpu = dvtrt::QueryGpu(device);
        name_ = "TensorRT " + std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) +
                (half_ ? " FP16" : " FP32") + " on " + gpu.name;
        LOG_INFO("rife", "TensorRT backend bound at %dx%d: activations %lld MB, I/O %lld MB", pw, ph,
                 static_cast<long long>(engine_.ActivationBytes() >> 20), static_cast<long long>(engine_.IoBytes() >> 20));
    }
    void* Input0() override { return in0_; }
    void* Input1() override { return in1_; }
    const void* Output() override { return out_; }
    bool Half() const override { return half_; }
    void Enqueue() override { engine_.Enqueue(); }
    cudaStream_t Stream() const override { return engine_.Stream(); }
    std::string Name() const override { return name_; }
    std::string LaunchMode() const override { return engine_.LaunchMode(); }

private:
    dvtrt::TrtEngine engine_;
    bool half_;
    void *in0_ = nullptr, *in1_ = nullptr, *out_ = nullptr;
    std::string name_;
};

} // namespace

std::filesystem::path EngineCachePath(const std::filesystem::path& onnx, int device, int pw, int ph) {
    const auto gpu = dvtrt::QueryGpu(device);
    std::error_code ec;
    const auto size = std::filesystem::file_size(onnx, ec);
    // Size + timestamp: re-exporting the ONNX gives a new engine automatically.
    const auto stamp = std::filesystem::last_write_time(onnx, ec).time_since_epoch().count();
    const std::string name = Sanitize(modelcat::PathText(onnx.stem())) + "_" + Sanitize(gpu.name) + "_sm" +
                             std::to_string(gpu.computeMajor) + std::to_string(gpu.computeMinor) + "_trt" +
                             std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "_" +
                             std::to_string(size) + "_" + std::to_string(static_cast<long long>(stamp % 1000000007LL)) +
                             "_" + std::to_string(pw) + "x" + std::to_string(ph) + ".engine";
    return CacheDir() / name;
}

void BuildTensorRtEngine(const std::filesystem::path& onnx, const std::filesystem::path& engine, const ModelInfo& m,
                         int device, int pw, int ph, const std::function<void(const std::string&)>& progress) {
    std::filesystem::create_directories(engine.parent_path());
    dvtrt::BuildOptions o;
    o.onnx = onnx;
    o.engine = engine;
    o.device = device;
    // RIFE at 2560x1472 needs a few hundred MB of activations (heavy models
    // more); 1 GiB of workspace leaves an 8 GB card room for capture and display.
    o.workspaceBytes = size_t(1) << 30;
    // One timing cache per GPU + TensorRT version, shared by every RIFE model
    // and size: layers already timed for another model or size aren't timed
    // again, so later builds are quicker.
    const auto gpu = dvtrt::QueryGpu(device);
    o.timingCache = engine.parent_path() / (Sanitize(gpu.name) + "_sm" + std::to_string(gpu.computeMajor) +
                                            std::to_string(gpu.computeMinor) + "_trt" + std::to_string(NV_TENSORRT_MAJOR) +
                                            "." + std::to_string(NV_TENSORRT_MINOR) + ".timing.cache");
    if (m.dynamic) {
        // One exact size per engine: the fastest tactics for the live capture.
        const auto d = ImageDims(pw, ph);
        o.profiles.push_back({"img0", d, d, d});
        o.profiles.push_back({"img1", d, d, d});
    }
    dvtrt::BuildEngineFromOnnx(o, progress);
}

std::unique_ptr<Backend> CreateTensorRtBackend(const std::filesystem::path& engine, const ModelInfo& m, int device,
                                               int pw, int ph) {
    return std::make_unique<TensorRtBackend>(engine, m, device, pw, ph);
}

#ifdef DIRECTVIEW_RIFE_ORT

namespace {
class OrtCudaBackend final : public Backend {
public:
    OrtCudaBackend(const std::filesystem::path& onnx, const ModelInfo& m, int device, int pw, int ph)
        : half_(m.Half()), env_(ORT_LOGGING_LEVEL_WARNING, "DirectView-RIFE"),
          mem_("Cuda", OrtDeviceAllocator, device, OrtMemTypeDefault) {
        dvtrt::CudaCheck(cudaSetDevice(device), "cudaSetDevice");
        const size_t elems = size_t(3) * pw * ph;
        const size_t elemBytes = half_ ? 2 : 4;
        const size_t bytes = elems * elemBytes;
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
        const int64_t shape[] = {1, 3, ph, pw};
        const auto type = half_ ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        auto wrap = [&](dvtrt::DeviceBuffer& b) {
            return Ort::Value::CreateTensor(mem_, b.Get(), bytes, shape, 4, type);
        };
        binding_ = Ort::IoBinding(session_);
        binding_.BindInput("img0", wrap(in0_));
        binding_.BindInput("img1", wrap(in1_));
        binding_.BindOutput("mid", wrap(out_));
        if (!m.timestepInput.empty()) {
            ts_.Ensure(elemBytes, "RIFE timestep buffer");
            WriteTimestep(ts_.Get(), half_, 0.5f, stream_.Get());
            const int64_t one[] = {1, 1, 1, 1};
            binding_.BindInput(m.timestepInput.c_str(), Ort::Value::CreateTensor(mem_, ts_.Get(), elemBytes, one, 4, type));
        }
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
    dvtrt::DeviceBuffer in0_, in1_, out_, ts_;
    Ort::Env env_;
    Ort::MemoryInfo mem_;
    Ort::Session session_{nullptr};
    Ort::IoBinding binding_{nullptr};
    std::string name_;
};
} // namespace

std::unique_ptr<Backend> CreateOrtCudaBackend(const std::filesystem::path& onnx, const ModelInfo& m, int device,
                                              int pw, int ph) {
    try {
        return std::make_unique<OrtCudaBackend>(onnx, m, device, pw, ph);
    } catch (const Ort::Exception& e) {
        throw std::runtime_error(std::string("ONNX Runtime CUDA could not load the model: ") + e.what());
    }
}

#else

std::unique_ptr<Backend> CreateOrtCudaBackend(const std::filesystem::path&, const ModelInfo&, int, int, int) {
    throw std::runtime_error("This build has no ONNX Runtime CUDA backend. Rebuild with "
                             "-DONNXRUNTIME_ROOT=<onnxruntime-win-x64-gpu folder>, or use TensorRT.");
}

#endif

} // namespace rife
