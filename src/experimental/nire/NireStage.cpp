// NIRE upscaling stage: CUDA + TensorRT, sharing textures with D3D11.
//
// Per frame, on the render thread, with no CPU waits:
//   map input + output textures for CUDA (orders after the D3D11 YUV->RGB pass)
//   for each tile (one tile = the whole frame unless tiling is on):
//     pack the BGRA8 region (edge-padded to the model's input multiple) -> NCHW tensor
//     enqueueV3
//     unpack the kept part of the output -> BGRA8 output texture, resampled when
//       the model's native size is not the output size (e.g. x2 on 1440p -> 4K)
//   unmap (orders the CUDA work before the D3D11 present pass)
//
// Any upscaler that follows the sidecar rules in docs/NIRE.md loads the same
// way: NIRE's own exports, third-party ONNX models, the user's own models and
// the default model the catalog picks for this GPU (NireDefaultModel.h).
//
// Engines built from an .onnx are cached per model file, GPU, TensorRT version
// and input size in %LOCALAPPDATA%\PS5DirectView\nire\engines. A new capture
// size gets its own engine (built in the background; frames pass through
// meanwhile) instead of failing.
//
// Nothing is queued: the renderer calls Process() only for the newest captured
// frame, and at most one NIRE frame is in flight on the GPU. If the previous
// one is still running, the last output is shown again and the frame is
// counted as dropped, so a slow model costs frame rate, never latency.
//
// Built only with -DDIRECTVIEW_ENABLE_NIRE=ON (Windows + NVIDIA).

#include "NireStage.h"
#include "NireDefaultModel.h"
#include "NireKernels.h"
#include "NireModelInfo.h"
#include "NireTiling.h"

#include "../trt/D3D11CudaInterop.h"
#include "../trt/TrtBuilder.h"
#include "../trt/TrtEngine.h"

#include <NvInferVersion.h>

#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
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

std::string PathUtf8(const fs::path& p) { return dvlog::Utf8(p.wstring()); }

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

std::wstring SizeText(int w, int h) { return std::to_wstring(w) + L"x" + std::to_wstring(h); }

std::optional<std::string> ReadText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

constexpr int kDefaultReceptiveRadius = 32; // when no sidecar says otherwise; safe for all NIRE presets

struct Shape {
    int w = 0, h = 0;
    bool operator==(const Shape&) const = default;
    bool Empty() const { return w <= 0 || h <= 0; }
};

// An engine load or build that runs off the render thread. Kept alive by
// shared_ptr so destroying the stage mid-build never blocks (TensorRT builds
// can't be cancelled); the thread finishes into a state nobody reads.
struct LoadJob {
    std::mutex mutex;
    std::atomic<bool> done{false};
    std::unique_ptr<dvtrt::TrtEngine> engine;
    std::wstring error;
    bool outOfMemory = false;
    std::wstring progress;
    Shape shape; // input shape the engine is built for (ONNX sources)
};

class NireStage final : public INireStage {
public:
    NireStage(ID3D11Device* device, const NireSettings& settings)
        : device_(device), settings_(settings) {
        cudaDevice_ = dvtrt::CudaDeviceForD3D11(device);
        gpu_ = dvtrt::QueryGpu(cudaDevice_);
        if (gpu_.computeMajor * 10 + gpu_.computeMinor < 75)
            throw dvtrt::TrtError("NIRE needs an NVIDIA Turing (RTX 20xx) or newer GPU; found " + gpu_.name + ".");
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cudaDevice_) == cudaSuccess) smCount_ = prop.multiProcessorCount;
        dvtrt::CudaCheck(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "cudaEventCreate");
        // An empty path means "default model for this GPU", picked on the first
        // frame when the capture size is known (see NireDefaultModel.h).
        if (!settings.enginePath.empty()) SelectSource(fs::path(settings.enginePath), false);
        // A ready .engine loads right away (on a worker, so the UI never stalls).
        // An .onnx waits for the first frame: the capture size picks the engine.
        if (resolved_ && !onnx_) StartLoad({});
    }

    ~NireStage() override {
        // Unregister before the device goes away; the renderer destroys stages first.
        if (engine_) cudaStreamSynchronize(engine_->Stream());
        input_ = {};
        output_ = {};
        inputRef_.Reset();
        if (done_) cudaEventDestroy(done_);
    }

    bool Configure(const NireSettings& s) override {
        if (s.enginePath != settings_.enginePath) return false; // new model -> new stage
        const bool planChanged = s.tileMode != settings_.tileMode || s.tileSize != settings_.tileSize ||
                                 s.tileOverlap != settings_.tileOverlap || s.outputSize != settings_.outputSize;
        if (s.tileMode != settings_.tileMode) oomTiles_ = false; // the user changed tiling: try what they asked for
        settings_ = s;
        if (planChanged) { planKey_ = {}; timer_.Reset(); inferTimer_.Reset(); }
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
        lastOut_ = {};
        inFlight_ = false;
    }

    bool Process(ID3D11DeviceContext* context, const StageFrame& in, StageFrame& out) override {
        PollJob();
        if (failed_ || !in.texture || !in.width || !in.height) return false;
        if (!resolved_ && !ResolveDefault(in)) return false;

        // The engine this capture needs (ONNX sources: one exact-shape engine per input size).
        if (onnx_ && !staticEngine_ && !job_) {
            const Shape want = WantedShape(static_cast<int>(in.width), static_cast<int>(in.height));
            if (!engine_ || !(want == engineShape_)) StartLoad(want);
        }
        if (!engine_) return false; // loading or building; frames pass through unchanged

        if (lastSequence_ && in.sequence > lastSequence_ + 1) dropped_ += in.sequence - lastSequence_ - 1;
        lastSequence_ = in.sequence;

        // At most one frame in flight: when the GPU hasn't finished the previous
        // NIRE frame, show that output again rather than queueing more work.
        if (inFlight_ && lastOut_.view) {
            const cudaError_t q = cudaEventQuery(done_);
            if (q == cudaErrorNotReady) {
                ++busy_;
                out = lastOut_;
                out.sequence = in.sequence;
                out.receiveTime = in.receiveTime;
                return true;
            }
            if (q != cudaSuccess) cudaGetLastError(); // a real error resurfaces on the next CUDA call
        }

        try {
            CollectTimings();
            if (!Prepare(in)) return false; // waiting for an engine that fits this capture
            RunFrame(context);
            ++processed_;
            out = StageFrame{outputTexture_.Get(), outputView_.Get(), static_cast<unsigned>(dest_.w),
                             static_cast<unsigned>(dest_.h), in.sequence, in.receiveTime};
            lastOut_ = out;
            return true;
        } catch (const dvtrt::TrtError& e) {
            if (e.OutOfMemory() && settings_.tileMode == 1 && !oomTiles_) {
                // Auto tiling: fall back to tiles only when the full frame does not fit.
                SwitchToTilesAfterOom();
                return false;
            }
            Fail(Widen(e.what()));
            return false;
        }
    }

    StageStatus Status() const override {
        StageStatus s;
        s.available = true;
        s.inWidth = inW_; s.inHeight = inH_;
        s.outWidth = static_cast<unsigned>(dest_.w); s.outHeight = static_cast<unsigned>(dest_.h);
        s.processed = processed_;
        s.dropped = dropped_ + busy_;
        timer_.Percentiles(s.medianMs, s.p95Ms, s.p99Ms);
        if (engine_) {
            const double texture = static_cast<double>(dest_.w) * dest_.h * 4;
            s.vramMB = (static_cast<double>(engine_->ActivationBytes()) + engine_->IoBytes() + texture) / (1 << 20);
        }
        std::wstring progress;
        {
            std::lock_guard<std::mutex> lock(jobProgressMutex_);
            progress = jobProgress_;
        }
        if (failed_) {
            s.state = StageState::Error;
            s.detail = error_;
        } else if (!resolved_) {
            s.state = StageState::Loading;
            s.engineState = L"Waiting for the first frame to pick the default model for " + Widen(gpu_.name);
            s.detail = L"Frames pass through unchanged until the model is ready.";
        } else if (!engine_ || planWaiting_) {
            s.state = StageState::Loading;
            s.engineState = !progress.empty() ? progress
                          : onnx_ ? L"Waiting for the first frame to build the TensorRT engine"
                                  : L"Loading engine";
            s.detail = ModelLine() + L"Frames pass through unchanged until the engine is ready.";
        } else {
            s.state = StageState::Running;
            double med = 0, p95 = 0, p99 = 0;
            inferTimer_.Percentiles(med, p95, p99);
            // Inference alone is only separable in full-frame mode; with tiles the stage time covers it.
            std::wstring d = tiles_.size() == 1
                ? L"Inference p50 " + Fmt(med) + L" / p99 " + Fmt(p99) + L" ms (GPU). "
                : L"Tiled: stage time includes all tiles. ";
            d += ModelLine();
            if (busy_) d += std::to_wstring(busy_) + L" frame(s) repeated while the GPU was still busy. ";
            if (settings_.temporal) d += L"NIRE-T1 is not built yet; running single-frame. ";
            for (const auto& w : info_.warnings) d += Widen(w) + L". ";
            if (!note_.empty()) d += note_;
            s.detail = d;
            s.engineState = job_ && !progress.empty() ? progress : modelName_ + (autoModel_ ? L" (default for this GPU)" : L"");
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
    // ------------------------------------------------------------ model

    // "x2 model, 5120x2880 resampled to 3840x2160. "
    std::wstring ModelLine() const {
        if (!scale_.num || native_.Empty()) return {};
        const double x = static_cast<double>(scale_.num) / scale_.den;
        const int decimals = x == std::floor(x) ? 0 : x * 2 == std::floor(x * 2) ? 1 : 2;
        std::wstring line = modelName_ + L": x" + Fmt(x, decimals);
        if (!(native_ == dest_)) line += L", " + SizeText(native_.w, native_.h) + L" resampled to " + SizeText(dest_.w, dest_.h);
        else line += L" to " + SizeText(dest_.w, dest_.h);
        if (padded_.w != static_cast<int>(inW_) || padded_.h != static_cast<int>(inH_))
            line += L" (input padded to " + SizeText(padded_.w, padded_.h) + L")";
        return line + L". ";
    }

    // Picks the file and reads its sidecar. Throws TrtError with a user-facing reason.
    void SelectSource(const fs::path& path, bool isDefault) {
        if (!fs::exists(path)) throw dvtrt::TrtError("File not found: " + PathUtf8(path));
        const std::wstring ext = Lower(path.extension().wstring());
        if (ext == L".onnx") onnx_ = true;
        else if (ext == L".engine" || ext == L".plan" || ext == L".trt") onnx_ = false;
        else throw dvtrt::TrtError("Unsupported NIRE file type; pick a .onnx model or a .engine/.plan file.");
        source_ = path;
        LoadModelInfo();
        modelName_ = info_.name.empty() ? path.stem().wstring() : Widen(info_.name);
        radius_ = info_.receptiveRadius >= 0 ? info_.receptiveRadius : kDefaultReceptiveRadius;
        align_ = std::max(1, info_.inputMultiple);
        packConv_ = nire::Conventions{info_.InScale(), info_.InBias(), info_.bgr};
        unpackConv_ = nire::Conventions{info_.OutScale(), info_.OutBias(), info_.bgr};
        autoModel_ = isDefault;
        resolved_ = true;
        LOG_INFO("nire", "Model %s%s: sidecar %s, scale %.3g, input multiple %d, receptive radius %d%s, %s, "
                 "input range [%g, %g], output range [%g, %g]%s",
                 PathUtf8(path).c_str(), isDefault ? " (default for this GPU)" : "",
                 info_.fromSidecar ? "found" : "none (NIRE conventions assumed)", info_.scale, align_, radius_,
                 info_.receptiveRadius < 0 ? " (default)" : "", info_.bgr ? "BGR" : "RGB", info_.inBlack,
                 info_.inWhite, info_.outBlack, info_.outWhite, info_.license.empty() ? "" : (", licence " + info_.license).c_str());
    }

    void LoadModelInfo() {
        fs::path sidecar = source_;
        sidecar.replace_extension(".nire.json");
        std::optional<std::string> text = ReadText(sidecar);
        if (!text && !onnx_) { sidecar = dvtrt::MetaPathFor(source_); text = ReadText(sidecar); } // build_engine.py's sidecar
        info_ = {};
        if (!text) return;
        const std::string why = nire::ParseModelInfo(*text, info_);
        if (!why.empty()) throw dvtrt::TrtError(PathUtf8(sidecar.filename()) + ": " + why);
    }

    bool ResolveDefault(const StageFrame& in) {
        NireDefaultQuery q;
        q.computeMajor = gpu_.computeMajor;
        q.computeMinor = gpu_.computeMinor;
        q.smCount = smCount_;
        q.totalVramBytes = gpu_.totalMemory;
        q.gpuName = gpu_.name;
        q.captureWidth = static_cast<int>(in.width);
        q.captureHeight = static_cast<int>(in.height);
        std::string why;
        const fs::path path = NireDefaultModelPath(q, why);
        if (path.empty()) {
            Fail(Widen(why.empty() ? std::string("No default upscaler model for this GPU. Choose a model file.") : why));
            return false;
        }
        try {
            SelectSource(path, true);
        } catch (const dvtrt::TrtError& e) {
            Fail(L"Default model " + path.filename().wstring() + L": " + Widen(e.what()));
            return false;
        }
        if (!onnx_) StartLoad({});
        return true;
    }

    // ------------------------------------------------------------ engine

    // Input shape of the engine to build for this capture: the padded frame, or
    // one tile when tiling is on (or Auto ran out of memory on the full frame).
    Shape WantedShape(int w, int h) const {
        const Shape padded{nire::RoundUp(w, align_), nire::RoundUp(h, align_)};
        if (settings_.tileMode != 2 && !oomTiles_) return padded;
        const int tile = TileSide();
        return {std::min(tile, padded.w), std::min(tile, padded.h)};
    }

    int TileSide() const { return std::max(align_, settings_.tileSize - settings_.tileSize % align_); }

    fs::path EngineDirectory() const {
        const fs::path data = dvlog::DataDirectory();
        return data.empty() ? source_.parent_path() : data / L"nire" / L"engines";
    }

    fs::path CachedEnginePath(Shape shape) const {
        nire::EngineCacheKey k;
        k.modelStem = PathUtf8(source_.stem());
        k.modelPath = PathUtf8(source_);
        std::error_code ec;
        k.modelBytes = static_cast<std::uint64_t>(fs::file_size(source_, ec));
        const auto written = fs::last_write_time(source_, ec);
        if (!ec) k.modelWriteTime = static_cast<std::int64_t>(written.time_since_epoch().count());
        k.gpuName = gpu_.name;
        k.computeMajor = gpu_.computeMajor;
        k.computeMinor = gpu_.computeMinor;
        k.trtMajor = NV_TENSORRT_MAJOR;
        k.trtMinor = NV_TENSORRT_MINOR;
        k.minW = k.optW = k.maxW = shape.w;
        k.minH = k.optH = k.maxH = shape.h;
        return EngineDirectory() / Widen(nire::EngineCacheName(k));
    }

    bool EngineUsable(const fs::path& engine) const {
        if (!fs::exists(engine)) return false;
        dvtrt::EngineMeta meta;
        return dvtrt::ReadEngineMeta(engine, meta) && dvtrt::CheckEngineCompatible(meta, gpu_).empty();
    }

    // shape: input size to build for (ONNX sources); ignored for .engine files.
    void StartLoad(Shape shape) {
        auto job = std::make_shared<LoadJob>();
        job->shape = shape;
        job_ = job;
        const fs::path onnx = source_;
        const fs::path engine = onnx_ ? CachedEnginePath(shape) : source_;
        const fs::path timingCache = EngineDirectory() /
            Widen(nire::SafeFilePart(gpu_.name, 32) + ".sm" + std::to_string(gpu_.computeMajor) +
                  std::to_string(gpu_.computeMinor) + ".trt" + std::to_string(NV_TENSORRT_MAJOR) + "." +
                  std::to_string(NV_TENSORRT_MINOR) + ".timing.cache");
        const bool build = onnx_ && !EngineUsable(engine);
        const int device = cudaDevice_;
        LOG_INFO("nire", "%s %s for input %dx%d", build ? "Building" : "Loading", PathUtf8(engine).c_str(), shape.w, shape.h);
        std::thread([job, onnx, engine, timingCache, device, build, shape] {
            try {
                cudaSetDevice(device);
                if (build) {
                    dvtrt::BuildOptions o;
                    o.onnx = onnx;
                    o.engine = engine;
                    o.timingCache = timingCache; // shared by all NIRE engines on this GPU: rebuilds take seconds
                    o.device = device;
                    // Exact shape (min = opt = max): the fastest kernels for this size and the
                    // least activation memory. Another capture size simply gets its own engine.
                    const nvinfer1::Dims4 dims{1, 3, shape.h, shape.w};
                    o.profiles.push_back({"", dims, dims, dims}); // "" = the model's first input, whatever its name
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
        std::shared_ptr<LoadJob> job = std::move(job_);
        {
            std::lock_guard<std::mutex> plock(jobProgressMutex_);
            jobProgress_.clear();
        }
        std::lock_guard<std::mutex> lock(job->mutex);
        if (!job->error.empty()) {
            if (job->outOfMemory && settings_.tileMode == 1 && !oomTiles_) { SwitchToTilesAfterOom(); return; }
            Fail(job->error);
            return;
        }
        std::unique_ptr<dvtrt::TrtEngine> engine = std::move(job->engine);
        const auto& i = engine->FirstInput();
        const auto& o = engine->FirstOutput();
        if (i.shape.nbDims != 4 || o.shape.nbDims != 4 || (i.shape.d[1] != 3 && i.shape.d[1] != -1)) {
            Fail(L"This engine is not an image upscaler (expected a 1x3xHxW input and output).");
            return;
        }
        if (i.type != nvinfer1::DataType::kHALF && i.type != nvinfer1::DataType::kFLOAT) {
            Fail(L"NIRE engines must use FP16 or FP32 input/output tensors.");
            return;
        }
        if (o.type != nvinfer1::DataType::kHALF && o.type != nvinfer1::DataType::kFLOAT) {
            Fail(L"NIRE engines must use FP16 or FP32 input/output tensors.");
            return;
        }
        // Swap engines (a new capture size or tile setting): the old one finishes its work first.
        if (engine_) cudaStreamSynchronize(engine_->Stream());
        engine_ = std::move(engine);
        inFlight_ = false;
        precisionName_ = i.type == nvinfer1::DataType::kHALF ? L"FP16" : L"FP32";
        // A model exported with a fixed input size can only ever run that size.
        staticEngine_ = i.shape.d[2] > 0 && i.shape.d[3] > 0;
        engineShape_ = staticEngine_ ? Shape{static_cast<int>(i.shape.d[3]), static_cast<int>(i.shape.d[2])} : job->shape;
        planKey_ = {};
    }

    void SwitchToTilesAfterOom() {
        LOG_WARN("nire", "Full frame does not fit in GPU memory; switching to %d px tiles", TileSide());
        if (engine_) cudaStreamSynchronize(engine_->Stream());
        engine_.reset(); // free its memory before the tile engine loads
        inFlight_ = false;
        oomTiles_ = true;
        planKey_ = {};
        lastOut_ = {};
        if (!onnx_) {
            // A ready-made .engine can't be rebuilt for tiles; reload it and run it tiled if its shapes allow.
            StartLoad({});
        }
        tileNote_ = L"Full frame did not fit in GPU memory; switched to tiles. ";
    }

    void Fail(const std::wstring& why) {
        LOG_ERROR("nire", "Stage failed: %s", dvlog::Utf8(why).c_str());
        failed_ = true;
        error_ = why;
    }

    // ------------------------------------------------------------ per frame

    struct PlanKey {
        unsigned w = 0, h = 0; int tileMode = -1, tileSize = 0, overlap = 0, outputSize = -1;
        bool oomTiles = false; const void* engine = nullptr;
        bool operator==(const PlanKey&) const = default;
    };

    // Returns false when the loaded engine can't run this capture yet (a matching
    // engine is being built). Throws TrtError when it never will.
    bool Prepare(const StageFrame& in) {
        if (!input_.Valid() || input_.Texture() != in.texture) {
            input_ = {};
            inputRef_ = in.texture;
            input_ = dvtrt::RegisteredTexture(in.texture, dvtrt::RegisteredTexture::Access::ReadOnly);
        }
        const PlanKey key{in.width, in.height, settings_.tileMode, settings_.tileSize, settings_.tileOverlap,
                          settings_.outputSize, oomTiles_, engine_.get()};
        if (key == planKey_) return !planWaiting_;
        planKey_ = {};
        planWaiting_ = false;
        inW_ = in.width; inH_ = in.height;
        const int W = static_cast<int>(in.width), H = static_cast<int>(in.height);
        const auto& inputInfo = engine_->FirstInput();
        const auto& outputInfo = engine_->FirstOutput();
        auto dim = [](const nvinfer1::Dims& d, int i) { return static_cast<int>(d.d[i]); };

        padded_ = {nire::RoundUp(W, align_), nire::RoundUp(H, align_)};
        bool tiled = false;
        int tile = 0;
        if (staticEngine_ || onnx_) {
            // The engine runs exactly one input shape: the padded frame, or a tile of it.
            const Shape s = engineShape_;
            if (s == padded_) {
                tiled = false;
            } else if (s.w <= padded_.w && s.h <= padded_.h &&
                       (s.w == s.h || s.w == padded_.w || s.h == padded_.h) && s.w % align_ == 0 && s.h % align_ == 0) {
                tiled = true;
                tile = std::max(s.w, s.h);
            } else if (!staticEngine_) {
                planWaiting_ = true; // StartLoad for the right shape is already running or queued
                planKey_ = key;
                return false;
            } else {
                throw dvtrt::TrtError("This model only accepts " + std::to_string(s.w) + "x" + std::to_string(s.h) +
                                      " inputs, which can't cover a " + std::to_string(W) + "x" + std::to_string(H) +
                                      " capture. Export it with dynamic input sizes (export_onnx.py does by default).");
            }
            engine_->SetInputShape(inputInfo.name, nvinfer1::Dims4{1, 3, tiled ? s.h : padded_.h, tiled ? s.w : padded_.w});
        } else {
            // A ready-made .engine with its own shape range.
            tiled = settings_.tileMode == 2 || oomTiles_;
            tile = TileSide();
            if (!tiled) {
                try {
                    engine_->SetInputShape(inputInfo.name, nvinfer1::Dims4{1, 3, padded_.h, padded_.w});
                } catch (const dvtrt::TrtError&) {
                    if (settings_.tileMode != 1)
                        throw dvtrt::TrtError("This engine's input size range does not cover " + std::to_string(padded_.w) +
                                              "x" + std::to_string(padded_.h) + ". Pick the .onnx file instead so "
                                              "DirectView can build a matching engine, or set Tiled inference to Auto.");
                    tiled = true;
                }
            }
            if (tiled)
                engine_->SetInputShape(inputInfo.name,
                                       nvinfer1::Dims4{1, 3, std::min(tile, padded_.h), std::min(tile, padded_.w)});
        }

        const auto probeIn = engine_->CurrentShape(inputInfo.name);
        const auto probeOut = engine_->CurrentShape(outputInfo.name);
        const int inTW = dim(probeIn, 3), inTH = dim(probeIn, 2), outTW = dim(probeOut, 3), outTH = dim(probeOut, 2);
        if (inTW <= 0 || inTH <= 0 || outTW <= 0 || outTH <= 0)
            throw dvtrt::TrtError("Engine shapes " + dvtrt::DimsToString(probeIn) + " -> " + dvtrt::DimsToString(probeOut) +
                                  " are not usable.");
        const int g = nire::Gcd(outTW, inTW);
        scale_ = nire::Scale{outTW / g, inTW / g};
        if (dim(probeOut, 1) < 3 || static_cast<long long>(outTH) * scale_.den != static_cast<long long>(inTH) * scale_.num)
            throw dvtrt::TrtError("Model output " + dvtrt::DimsToString(probeOut) + " is not a uniform upscale of its input " +
                                  dvtrt::DimsToString(probeIn) + ". If the model needs input sizes in multiples of 4 "
                                  "or 8, set \"input_multiple\" in its .nire.json (tools/nire/import_model.py finds it).");
        if (scale_.num < scale_.den)
            throw dvtrt::TrtError("This model makes the image smaller (x" + std::to_string(scale_.num) + "/" +
                                  std::to_string(scale_.den) + "); NIRE needs an upscaler.");
        if (info_.scale > 0 && std::abs(info_.scale - static_cast<double>(scale_.num) / scale_.den) > 1e-3)
            LOG_WARN("nire", "Sidecar says scale %.3g but the engine upscales %d/%d; using the engine's",
                     info_.scale, scale_.num, scale_.den);
        // Tile origins must land on whole native pixels.
        const int align = nire::Lcm(align_, scale_.den);
        if (padded_.w % align || padded_.h % align || (tiled && tile % align))
            throw dvtrt::TrtError("This model upscales by " + std::to_string(scale_.num) + "/" + std::to_string(scale_.den) +
                                  ", so its input size must be a multiple of " + std::to_string(align) +
                                  ". Set \"input_multiple\": " + std::to_string(align) + " in its .nire.json.");

        // Output: the model's native size (padding cropped), or that fitted into 4K.
        native_ = {static_cast<int>(static_cast<long long>(W) * scale_.num / scale_.den),
                   static_cast<int>(static_cast<long long>(H) * scale_.num / scale_.den)};
        dest_ = settings_.outputSize == 1 ? [&] {
            const nire::Size f = nire::FitWithin(native_.w, native_.h, kNireFitWidth, kNireFitHeight);
            return Shape{f.w, f.h};
        }() : native_;

        note_ = tileNote_;
        if (tiled) {
            overlap_ = nire::RoundUp(std::max(settings_.tileOverlap, radius_), align);
            const int maxOverlap = (tile - align) / 2 / align * align; // keeps the tile step positive
            if (overlap_ > maxOverlap) {
                overlap_ = std::max(0, maxOverlap);
                note_ += L"Tiles are too small for this model's receptive field (" + std::to_wstring(radius_) +
                         L" px); seams are possible. ";
            } else if (settings_.tileOverlap < radius_) {
                note_ += L"Tile overlap raised to " + std::to_wstring(overlap_) + L" px (model receptive field) to avoid seams. ";
            }
            tileSize_ = tile;
            tiles_ = nire::PlanTiles(padded_.w, padded_.h, tile, overlap_, align);
        } else {
            overlap_ = 0;
            tileSize_ = 0;
            tiles_ = {{0, 0, padded_.w, padded_.h, 0, 0, padded_.w, padded_.h}};
        }

        // Where each tile's kept output goes in the destination texture.
        maps_ = nire::PlanUnpack(tiles_, scale_, {native_.w, native_.h}, {dest_.w, dest_.h});
        for (const auto& m : maps_)
            if (m.tensorW != outTW || m.tensorH != outTH)
                throw dvtrt::TrtError("Engine output " + dvtrt::DimsToString(probeOut) + " does not match the tile plan.");
        LOG_INFO("nire", "Plan for %dx%d (padded %dx%d): %s, scale %d/%d -> native %dx%d, output %dx%d%s, "
                 "%zu tile(s) of %d px, overlap %d px",
                 W, H, padded_.w, padded_.h, tiled ? "tiled" : "full frame", scale_.num, scale_.den, native_.w, native_.h,
                 dest_.w, dest_.h, native_ == dest_ ? "" : " (resampled)", tiles_.size(), tiled ? tileSize_ : 0, overlap_);

        EnsureOutput(static_cast<unsigned>(dest_.w), static_cast<unsigned>(dest_.h));
        inputType_ = inputInfo.type == nvinfer1::DataType::kHALF ? dvtrt::TensorType::Float16 : dvtrt::TensorType::Float32;
        outputType_ = outputInfo.type == nvinfer1::DataType::kHALF ? dvtrt::TensorType::Float16 : dvtrt::TensorType::Float32;
        inBuf_ = engine_->TensorBuffer(inputInfo.name); // allocates once per shape
        outBuf_ = engine_->TensorBuffer(outputInfo.name);
        lastOut_ = {};
        planKey_ = key;
        return true;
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
            for (size_t i = 0; i < tiles_.size(); ++i) {
                const auto& t = tiles_[i];
                dvtrt::CudaCheck(nire::PackInput(mapped.Surface(0), static_cast<int>(inW_), static_cast<int>(inH_),
                                                 t.srcX, t.srcY, t.srcW, t.srcH, inBuf_, inputType_, packConv_, stream),
                                 "NIRE pack");
                const bool inferTimed = tiles_.size() == 1 && inferTimer_.Begin(stream);
                engine_->Enqueue();
                if (inferTimed) inferTimer_.End(stream);
                dvtrt::CudaCheck(nire::UnpackOutput(outBuf_, outputType_, maps_[i], unpackConv_, mapped.Surface(1), stream),
                                 "NIRE unpack");
            }
            if (timed) timer_.End(stream);
        } // unmap
        dvtrt::CudaCheck(cudaEventRecord(done_, stream), "cudaEventRecord");
        inFlight_ = true;
    }

    void CollectTimings() {
        timerRing_.Poll([&](double ms) { timer_.Add(ms); });
        inferRing_.Poll([&](double ms) { inferTimer_.Add(ms); });
    }

    // ------------------------------------------------------------ state

    ComPtr<ID3D11Device> device_;
    NireSettings settings_;
    int cudaDevice_ = 0;
    int smCount_ = 0;
    dvtrt::GpuInfo gpu_;

    // Model
    bool resolved_ = false, autoModel_ = false, onnx_ = false;
    fs::path source_;
    nire::ModelInfo info_;
    std::wstring modelName_;
    int radius_ = kDefaultReceptiveRadius;
    int align_ = 1;
    nire::Conventions packConv_, unpackConv_;

    // Engine
    std::shared_ptr<LoadJob> job_;
    mutable std::mutex jobProgressMutex_;
    std::wstring jobProgress_;
    std::unique_ptr<dvtrt::TrtEngine> engine_;
    Shape engineShape_;           // the one input shape the engine runs (ONNX-built or fixed-size engines)
    bool staticEngine_ = false;   // input size fixed inside the model itself
    std::wstring precisionName_;
    bool failed_ = false;
    bool oomTiles_ = false;       // Auto tiling switched to tiles after running out of memory
    std::wstring error_, note_, tileNote_;

    // Textures
    ComPtr<ID3D11Texture2D> inputRef_;
    dvtrt::RegisteredTexture input_;
    ComPtr<ID3D11Texture2D> outputTexture_;
    ComPtr<ID3D11ShaderResourceView> outputView_;
    dvtrt::RegisteredTexture output_;
    unsigned outW_ = 0, outH_ = 0;

    // Plan
    PlanKey planKey_;
    bool planWaiting_ = false;
    std::vector<nire::Tile> tiles_;
    std::vector<nire::UnpackMap> maps_;
    int tileSize_ = 0, overlap_ = 0;
    nire::Scale scale_{0, 1};
    unsigned inW_ = 0, inH_ = 0;
    Shape padded_, native_, dest_;
    void* inBuf_ = nullptr;
    void* outBuf_ = nullptr;
    dvtrt::TensorType inputType_ = dvtrt::TensorType::Float16, outputType_ = dvtrt::TensorType::Float16;

    // One frame in flight
    cudaEvent_t done_ = nullptr;
    bool inFlight_ = false;
    StageFrame lastOut_;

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

    std::uint64_t lastSequence_ = 0, processed_ = 0, dropped_ = 0, busy_ = 0;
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
