// NIRE-SR1 upscaling stage: CUDA + TensorRT, sharing textures with D3D11.
//
// Per frame, on the render thread, with no CPU waits:
//   map input + output textures for CUDA (orders after the D3D11 YUV->RGB pass)
//   for each tile (one tile = the whole frame unless tiling is on):
//     pack BGRA8 region -> NCHW input buffer
//     enqueueV3
//     unpack the kept part of the output -> BGRA8 output texture
//   unmap (orders the CUDA work before the D3D11 present pass)
//
// Nothing is queued: the renderer calls Process() only for the newest captured
// frame, so if NIRE is slower than the capture rate older frames are dropped
// (and counted) instead of building a backlog.
//
// Built only with -DDIRECTVIEW_ENABLE_NIRE=ON (Windows + NVIDIA).

#include "NireStage.h"
#include "NireTiling.h"

#include "../trt/D3D11CudaInterop.h"
#include "../trt/ImageKernels.h"
#include "../trt/TrtBuilder.h"
#include "../trt/TrtEngine.h"

#include <NvInferVersion.h>

#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

namespace {

std::wstring Widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::wstring Lower(std::wstring s) {
    for (auto& c : s) c = static_cast<wchar_t>(std::towlower(c));
    return s;
}

std::wstring Fmt(double v, int decimals = 1) {
    std::wostringstream o;
    o.setf(std::ios::fixed);
    o.precision(decimals);
    o << v;
    return o.str();
}

// Reads one integer from the small flat JSON files our tools write.
std::optional<int> JsonInt(const fs::path& path, const std::string& key) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str();
    const auto k = text.find("\"" + key + "\"");
    if (k == std::string::npos) return std::nullopt;
    const auto colon = text.find(':', k);
    if (colon == std::string::npos) return std::nullopt;
    try { return std::stoi(text.substr(colon + 1)); } catch (...) { return std::nullopt; }
}

std::string SafeName(std::string s) {
    for (auto& c : s) if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
    return s;
}

constexpr int kDefaultReceptiveRadius = 32; // when no sidecar says otherwise; safe for all NIRE presets

// An engine load or build that runs off the render thread.
struct LoadJob {
    std::mutex mutex;
    std::atomic<bool> done{false};
    std::unique_ptr<dvtrt::TrtEngine> engine;
    std::wstring error;
    bool outOfMemory = false;
    std::wstring progress;
};

class NireStage final : public INireStage {
public:
    NireStage(ID3D11Device* device, const NireSettings& settings)
        : device_(device), settings_(settings) {
        cudaDevice_ = dvtrt::CudaDeviceForD3D11(device);
        gpu_ = dvtrt::QueryGpu(cudaDevice_);
        if (gpu_.computeMajor * 10 + gpu_.computeMinor < 75)
            throw dvtrt::TrtError("NIRE needs an NVIDIA Turing (RTX 20xx) or newer GPU; found " + gpu_.name + ".");
        const fs::path path(settings.enginePath);
        if (settings.enginePath.empty())
            throw dvtrt::TrtError("Choose a NIRE engine (.engine) or ONNX model (.onnx) first.");
        if (!fs::exists(path)) throw dvtrt::TrtError("File not found: " + path.string());
        const std::wstring ext = Lower(path.extension().wstring());
        source_ = path;
        if (ext == L".onnx") {
            onnx_ = true;
            enginePath_ = CachedEnginePath(path);
        } else if (ext == L".engine" || ext == L".plan" || ext == L".trt") {
            enginePath_ = path;
        } else {
            throw dvtrt::TrtError("Unsupported NIRE file type; pick a .engine/.plan or .onnx file.");
        }
        radius_ = ReadReceptiveRadius();
        // A ready engine loads right away (on a worker, so the UI never stalls).
        // An ONNX model without a cached engine is built once the first frame
        // shows the capture size, because that size is the optimisation target.
        if (!onnx_ || EngineUsable(enginePath_)) StartLoad(std::nullopt);
    }

    ~NireStage() override {
        // Unregister before the device goes away; the renderer destroys stages first.
        if (engine_) cudaStreamSynchronize(engine_->Stream());
        input_ = {};
        output_ = {};
        inputRef_.Reset();
    }

    bool Configure(const NireSettings& s) override {
        if (s.enginePath != settings_.enginePath) return false; // new engine -> new stage
        const bool tilingChanged = s.tileMode != settings_.tileMode || s.tileSize != settings_.tileSize ||
                                   s.tileOverlap != settings_.tileOverlap;
        settings_ = s;
        if (tilingChanged) { planKey_ = {}; forceTiling_ = false; timer_.Reset(); inferTimer_.Reset(); }
        return true;
    }

    void Reset() override {
        // The renderer has just released rgbTexture_. We hold our own reference
        // (inputRef_) so the registered texture stays alive until unregistered here.
        if (engine_) cudaStreamSynchronize(engine_->Stream());
        input_ = {};
        inputRef_.Reset();
        lastSequence_ = 0;
        planKey_ = {};
    }

    bool Process(ID3D11DeviceContext* context, const StageFrame& in, StageFrame& out) override {
        PollJob();
        if (!engine_) {
            if (onnx_ && !job_ && !failed_ && in.width && in.height) StartLoad(std::make_pair(in.width, in.height));
            return false;
        }
        if (failed_) return false;

        if (lastSequence_ && in.sequence > lastSequence_ + 1) dropped_ += in.sequence - lastSequence_ - 1;
        lastSequence_ = in.sequence;

        try {
            CollectTimings();
            Prepare(in);
            RunFrame(context);
            ++processed_;
            out = StageFrame{outputTexture_.Get(), outputView_.Get(), outW_, outH_, in.sequence, in.receiveTime};
            return true;
        } catch (const dvtrt::TrtError& e) {
            if (e.OutOfMemory() && settings_.tileMode == 1 && !forceTiling_) {
                // Auto tiling: fall back to tiles only when the full frame does not fit.
                forceTiling_ = true;
                planKey_ = {};
                note_ = L"Full frame did not fit in GPU memory; switched to tiles.";
                return false;
            }
            Fail(Widen(e.what()));
            return false;
        }
    }

    StageStatus Status() const override {
        StageStatus s;
        s.available = true;
        s.inWidth = inW_; s.inHeight = inH_; s.outWidth = outW_; s.outHeight = outH_;
        s.processed = processed_;
        s.dropped = dropped_;
        timer_.Percentiles(s.medianMs, s.p95Ms, s.p99Ms);
        if (engine_) {
            const double texture = static_cast<double>(outW_) * outH_ * 4;
            s.vramMB = (static_cast<double>(engine_->ActivationBytes()) + engine_->IoBytes() + texture) / (1 << 20);
        }
        if (failed_) {
            s.state = StageState::Error;
            s.detail = error_;
        } else if (!engine_) {
            s.state = StageState::Loading;
            std::lock_guard<std::mutex> lock(jobProgressMutex_);
            s.engineState = jobProgress_.empty()
                ? (onnx_ ? L"Waiting for the first frame to build the TensorRT engine" : L"Loading engine")
                : jobProgress_;
            s.detail = L"Frames pass through unchanged until the engine is ready.";
        } else {
            s.state = StageState::Running;
            double med = 0, p95 = 0, p99 = 0;
            inferTimer_.Percentiles(med, p95, p99);
            // Inference alone is only separable in full-frame mode; with tiles the stage time covers it.
            std::wstring d = tiles_.size() == 1
                ? L"Inference p50 " + Fmt(med) + L" / p99 " + Fmt(p99) + L" ms (GPU). "
                : L"Tiled: stage time includes all tiles. ";
            if (settings_.temporal) d += L"NIRE-T1 is not built yet; running single-frame SR1. ";
            if (settings_.precision == 2) d += L"INT8 is not supported yet. ";
            else if ((settings_.precision == 0) != (precisionName_ == L"FP16"))
                d += L"Precision comes from the model file (this one is " + precisionName_ + L"). ";
            if (!note_.empty()) d += note_;
            s.detail = d;
            s.engineState = Widen(fs::path(enginePath_).filename().string());
        }
        s.backend = L"TensorRT " + std::to_wstring(NV_TENSORRT_MAJOR) + L"." + std::to_wstring(NV_TENSORRT_MINOR) +
                    L" " + precisionName_ + L" on " + Widen(gpu_.name) +
                    (tiles_.size() > 1 ? L", " + std::to_wstring(tiles_.size()) + L" tiles of " +
                                             std::to_wstring(tileSize_) + L" px (overlap " +
                                             std::to_wstring(overlap_) + L")"
                                       : std::wstring(engine_ ? L", full frame" : L""));
        return s;
    }

private:
    // ------------------------------------------------------------ engine

    fs::path CachedEnginePath(const fs::path& onnx) const {
        std::string name = onnx.stem().string() + "." + SafeName(gpu_.name) + ".trt" +
                           std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + ".engine";
        return onnx.parent_path() / name;
    }

    bool EngineUsable(const fs::path& engine) const {
        if (!fs::exists(engine)) return false;
        dvtrt::EngineMeta meta;
        return dvtrt::ReadEngineMeta(engine, meta) && dvtrt::CheckEngineCompatible(meta, gpu_).empty();
    }

    int ReadReceptiveRadius() const {
        if (auto r = JsonInt(dvtrt::MetaPathFor(enginePath_), "receptive_radius")) return *r;
        fs::path meta = source_;
        meta.replace_extension(".nire.json");
        if (auto r = JsonInt(meta, "receptive_radius")) return *r;
        return kDefaultReceptiveRadius;
    }

    // size: capture size to build for (ONNX without a cached engine), or nullopt to just load.
    void StartLoad(std::optional<std::pair<unsigned, unsigned>> size) {
        auto job = std::make_shared<LoadJob>();
        job_ = job;
        const fs::path onnx = source_, engine = enginePath_;
        const int device = cudaDevice_;
        const bool build = size.has_value() && onnx_;
        const int tile = settings_.tileSize;
        std::thread([job, onnx, engine, device, build, size, tile] {
            try {
                cudaSetDevice(device);
                if (build) {
                    dvtrt::BuildOptions o;
                    o.onnx = onnx;
                    o.engine = engine;
                    o.device = device;
                    const int w = static_cast<int>(size->first), h = static_cast<int>(size->second);
                    const int lo = std::min({128, tile, w, h});
                    o.profiles.push_back({"input", nvinfer1::Dims4{1, 3, lo, lo}, nvinfer1::Dims4{1, 3, h, w},
                                          nvinfer1::Dims4{1, 3, std::max(h, tile), std::max(w, tile)}});
                    dvtrt::BuildEngineFromOnnx(o, [&](const std::string& p) {
                        std::lock_guard<std::mutex> lock(job->mutex);
                        job->progress = Widen(p);
                    });
                }
                {
                    std::lock_guard<std::mutex> lock(job->mutex);
                    job->progress = L"Loading engine";
                }
                auto loaded = std::make_unique<dvtrt::TrtEngine>(engine, device);
                std::lock_guard<std::mutex> lock(job->mutex);
                job->engine = std::move(loaded);
            } catch (const dvtrt::TrtError& e) {
                std::lock_guard<std::mutex> lock(job->mutex);
                job->error = Widen(e.what());
                job->outOfMemory = e.OutOfMemory();
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(job->mutex);
                job->error = Widen(e.what());
            }
            job->done = true;
        }).detach(); // a stage destroyed mid-build abandons the job; the engine file is written atomically
    }

    void PollJob() {
        if (!job_) return;
        {
            std::lock_guard<std::mutex> lock(job_->mutex);
            std::lock_guard<std::mutex> plock(jobProgressMutex_);
            jobProgress_ = job_->progress;
        }
        if (!job_->done) return;
        std::lock_guard<std::mutex> lock(job_->mutex);
        if (!job_->error.empty()) {
            Fail(job_->error);
        } else {
            engine_ = std::move(job_->engine);
            const auto& i = engine_->FirstInput();
            const auto& o = engine_->FirstOutput();
            if (i.shape.nbDims != 4 || o.shape.nbDims != 4 || (i.shape.d[1] != 3 && i.shape.d[1] != -1))
                Fail(L"This engine is not a NIRE model (expected 1x3xHxW RGB input and output).");
            else if (i.type != nvinfer1::DataType::kHALF && i.type != nvinfer1::DataType::kFLOAT)
                Fail(L"NIRE engines must use FP16 or FP32 input/output tensors.");
            precisionName_ = i.type == nvinfer1::DataType::kHALF ? L"FP16" : L"FP32";
        }
        job_.reset();
    }

    void Fail(const std::wstring& why) {
        LOG_ERROR("nire", "Stage failed: %s", dvlog::Utf8(why).c_str());
        failed_ = true;
        error_ = why;
    }

    // ------------------------------------------------------------ per frame

    struct PlanKey {
        unsigned w = 0, h = 0; int tileMode = -1, tileSize = 0, overlap = 0; bool force = false;
        bool operator==(const PlanKey&) const = default;
    };

    void Prepare(const StageFrame& in) {
        if (!input_.Valid() || input_.Texture() != in.texture) {
            input_ = {};
            inputRef_ = in.texture;
            input_ = dvtrt::RegisteredTexture(in.texture, dvtrt::RegisteredTexture::Access::ReadOnly);
        }
        const PlanKey key{in.width, in.height, settings_.tileMode, settings_.tileSize, settings_.tileOverlap, forceTiling_};
        if (key == planKey_) return;
        planKey_ = {};
        inW_ = in.width; inH_ = in.height;
        const auto& inputInfo = engine_->FirstInput();
        const auto& outputInfo = engine_->FirstOutput();
        const bool fixed = inputInfo.shape.d[2] > 0 && inputInfo.shape.d[3] > 0;
        auto dim = [](const nvinfer1::Dims& d, int i) { return static_cast<int>(d.d[i]); };
        const int W = static_cast<int>(in.width), H = static_cast<int>(in.height);

        bool tiled = settings_.tileMode == 2 || forceTiling_;
        int tile = settings_.tileSize;
        if (fixed) {
            // A fixed-shape engine decides for us: full frame if it matches, tiles if it is square and smaller.
            const int ew = dim(inputInfo.shape, 3), eh = dim(inputInfo.shape, 2);
            if (ew == W && eh == H) tiled = false;
            else if (ew == eh && ew < W && ew < H) { tiled = true; tile = ew; }
            else throw dvtrt::TrtError("Engine input is fixed at " + std::to_string(ew) + "x" + std::to_string(eh) +
                                       " but the capture is " + std::to_string(W) + "x" + std::to_string(H) +
                                       ". Use the .onnx file so DirectView can build a matching engine.");
        }
        if (!tiled) {
            try {
                engine_->SetInputShape(inputInfo.name, nvinfer1::Dims4{1, 3, H, W});
            } catch (const dvtrt::TrtError&) {
                if (settings_.tileMode != 1) throw; // auto: try tiles when the profile does not cover the frame
                tiled = true;
            }
        }
        if (tiled && !fixed) engine_->SetInputShape(inputInfo.name, nvinfer1::Dims4{1, 3, std::min(tile, H), std::min(tile, W)});

        const auto probeIn = engine_->CurrentShape(inputInfo.name);
        const auto probeOut = engine_->CurrentShape(outputInfo.name);
        const int g = std::gcd(dim(probeOut, 3), dim(probeIn, 3));
        scale_ = nire::Scale{dim(probeOut, 3) / g, dim(probeIn, 3) / g};
        if (dim(probeOut, 1) < 3 || scale_.Out(dim(probeIn, 2)) != dim(probeOut, 2))
            throw dvtrt::TrtError("Engine output shape " + dvtrt::DimsToString(probeOut) +
                                  " is not a uniform upscale of its input " + dvtrt::DimsToString(probeIn) + ".");
        const int align = scale_.den; // = the model's unshuffle factor
        if (W % align || H % align)
            throw dvtrt::TrtError("Capture size " + std::to_string(W) + "x" + std::to_string(H) +
                                  " is not a multiple of " + std::to_string(align) + ", which this model needs.");

        overlap_ = std::max(settings_.tileOverlap, radius_);
        overlap_ += (align - overlap_ % align) % align;
        tileSize_ = tiled ? tile - tile % align : 0;
        note_.clear();
        if (tiled && settings_.tileOverlap < radius_)
            note_ = L"Tile overlap raised to " + std::to_wstring(overlap_) + L" px (model receptive field) to avoid seams.";
        tiles_ = tiled ? nire::PlanTiles(W, H, tileSize_, overlap_, align)
                       : std::vector<nire::Tile>{{0, 0, W, H, 0, 0, W, H}};
        LOG_INFO("nire", "Plan for %dx%d: %s, scale %d/%d -> %dx%d, %zu tile(s) of %d px, overlap %d px",
                 W, H, tiled ? "tiled" : "full frame", scale_.num, scale_.den, scale_.Out(W), scale_.Out(H),
                 tiles_.size(), tiled ? tileSize_ : 0, overlap_);

        EnsureOutput(static_cast<unsigned>(scale_.Out(W)), static_cast<unsigned>(scale_.Out(H)));
        inputType_ = inputInfo.type == nvinfer1::DataType::kHALF ? dvtrt::TensorType::Float16 : dvtrt::TensorType::Float32;
        outputType_ = outputInfo.type == nvinfer1::DataType::kHALF ? dvtrt::TensorType::Float16 : dvtrt::TensorType::Float32;
        inBuf_ = engine_->TensorBuffer(inputInfo.name);   // allocates once per shape
        outBuf_ = engine_->TensorBuffer(outputInfo.name);
        tensorOutW_ = dim(probeOut, 3);
        tensorOutH_ = dim(probeOut, 2);
        planKey_ = key;
    }

    void EnsureOutput(unsigned w, unsigned h) {
        if (outputTexture_ && outW_ == w && outH_ == h) return;
        output_ = {};
        outputView_.Reset();
        outputTexture_.Reset();
        D3D11_TEXTURE2D_DESC d{};
        d.Width = w; d.Height = h; d.MipLevels = 1; d.ArraySize = 1;
        d.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
        HRESULT hr = device_->CreateTexture2D(&d, nullptr, &outputTexture_);
        if (hr == E_OUTOFMEMORY) throw dvtrt::TrtError("Out of GPU memory creating the NIRE output texture.", true);
        if (FAILED(hr)) throw dvtrt::TrtError("Could not create the NIRE output texture.");
        if (FAILED(device_->CreateShaderResourceView(outputTexture_.Get(), nullptr, &outputView_)))
            throw dvtrt::TrtError("Could not create the NIRE output view.");
        output_ = dvtrt::RegisteredTexture(outputTexture_.Get(), dvtrt::RegisteredTexture::Access::WriteDiscard);
        outW_ = w; outH_ = h;
    }

    void RunFrame(ID3D11DeviceContext* context) {
        (void)context; // ordering against D3D11 comes from map/unmap, see D3D11CudaInterop.h
        cudaStream_t stream = engine_->Stream();
        const bool timed = timer_.Begin(stream);
        {
            dvtrt::MappedTextures mapped({&input_, &output_}, stream);
            for (const auto& t : tiles_) {
                dvtrt::CudaCheck(dvtrt::PackBgra8ToNchw(mapped.Surface(0), {t.srcX, t.srcY, t.srcW, t.srcH},
                                                        inBuf_, inputType_, 0, 3, stream), "NIRE pack");
                const bool inferTimed = tiles_.size() == 1 && inferTimer_.Begin(stream);
                engine_->Enqueue();
                if (inferTimed) inferTimer_.End(stream);
                const dvtrt::Rect crop{scale_.Out(t.keepX), scale_.Out(t.keepY), scale_.Out(t.keepW), scale_.Out(t.keepH)};
                dvtrt::CudaCheck(dvtrt::UnpackNchwToBgra8(outBuf_, outputType_, tensorOutW_, tensorOutH_, crop,
                                                          mapped.Surface(1), scale_.Out(t.srcX + t.keepX),
                                                          scale_.Out(t.srcY + t.keepY), stream), "NIRE unpack");
            }
            if (timed) timer_.End(stream);
        } // unmap
    }

    void CollectTimings() {
        timerRing_.Poll([&](double ms) { timer_.Add(ms); });
        inferRing_.Poll([&](double ms) { inferTimer_.Add(ms); });
    }

    // ------------------------------------------------------------ state

    ComPtr<ID3D11Device> device_;
    NireSettings settings_;
    int cudaDevice_ = 0;
    dvtrt::GpuInfo gpu_;
    fs::path source_, enginePath_;
    bool onnx_ = false;
    int radius_ = kDefaultReceptiveRadius;

    std::shared_ptr<LoadJob> job_;
    mutable std::mutex jobProgressMutex_;
    std::wstring jobProgress_;
    std::unique_ptr<dvtrt::TrtEngine> engine_;
    std::wstring precisionName_;
    bool failed_ = false;
    std::wstring error_, note_;

    ComPtr<ID3D11Texture2D> inputRef_;
    dvtrt::RegisteredTexture input_;
    ComPtr<ID3D11Texture2D> outputTexture_;
    ComPtr<ID3D11ShaderResourceView> outputView_;
    dvtrt::RegisteredTexture output_;

    PlanKey planKey_;
    bool forceTiling_ = false;
    std::vector<nire::Tile> tiles_;
    int tileSize_ = 0, overlap_ = 0;
    nire::Scale scale_;
    unsigned inW_ = 0, inH_ = 0, outW_ = 0, outH_ = 0;
    int tensorOutW_ = 0, tensorOutH_ = 0;
    void* inBuf_ = nullptr;
    void* outBuf_ = nullptr;
    dvtrt::TensorType inputType_ = dvtrt::TensorType::Float16, outputType_ = dvtrt::TensorType::Float16;

    // GPU timings: rings record CUDA events without waiting; timers hold the window for percentiles.
    dvtrt::GpuTimerRing timerRing_, inferRing_;
    StageTimer<256> timerWindow_, inferWindow_;
    struct Timer {
        dvtrt::GpuTimerRing& ring;
        StageTimer<256>& window;
        bool Begin(cudaStream_t s) { return ring.Begin(s); }
        void End(cudaStream_t s) { ring.End(s); }
        void Add(double ms) { window.Add(ms); }
        void Reset() { window.Reset(); }
        void Percentiles(double& a, double& b, double& c) const { window.Percentiles(a, b, c); }
    };
    Timer timer_{timerRing_, timerWindow_};
    Timer inferTimer_{inferRing_, inferWindow_};

    std::uint64_t lastSequence_ = 0, processed_ = 0, dropped_ = 0;
};

} // namespace

bool NireBackendAvailable() { return true; }

std::unique_ptr<INireStage> CreateNireStage(ID3D11Device* device, const NireSettings& settings, std::wstring& error) {
    try {
        return std::make_unique<NireStage>(device, settings);
    } catch (const dvtrt::TrtError& e) {
        error = Widen(e.what());
    } catch (const std::exception& e) {
        error = L"NIRE failed to start: " + Widen(e.what());
    }
    return nullptr;
}
