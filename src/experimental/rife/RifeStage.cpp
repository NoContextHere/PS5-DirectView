// RIFE 4.x frame generation stage (DIRECTVIEW_ENABLE_RIFE=ON).
//
// Per new picture, on the render thread (cheap, never waits for the GPU):
//   1. Copy the picture into a stage-owned input texture (GPU copy) and hand
//      the pair (previous picture, this one) to the inference worker.
//   2. Return straight away; the main loop keeps running (UI, timer presents,
//      the next capture frame) while the GPU works.
// On the worker thread (RifeAsync.h), one job at a time, in order:
//   3. Map the two inputs and the output texture into CUDA (D3D11 interop, no
//      CPU copies), pack both frames into padded NCHW tensors, run RIFE
//      (TensorRT or ONNX Runtime CUDA), unpack the t = 0.5 frame into the
//      output texture keeping still pixels (HUD, text) from the real frames,
//      wait for the GPU, unmap, and signal the work event.
// Back on the render thread (the main loop waits on that event):
//   4. Present the generated frame and the real frame on the schedule in
//      RifePacer.h (waitable timer), smooth or low latency. If the result is
//      not ready by the pacer's deadline, the real frame goes out without it.
// The renderer's own present path (letterbox, sharpen/FSR, UI) is reused for
// both, so nothing here draws.
//
// Texture ownership: the worker only touches stage-owned textures, and the
// render thread only writes or presents one after every job that uses it has
// finished (rife::SlotTracker). The real frame is presented from its own
// D3D11-only copy, so it can go out while the worker still reads the input.
// Teardown (Reset, size change, new backend, destruction) waits for the worker
// first; if the GPU stops responding for kWorkerTimeoutMs the stage fails
// visibly and leaks what the worker may still touch instead of freeing it.
//
// Models: any RIFE 4.x export with a sidecar (RifeModelInfo.h). Dynamic-size
// exports get one TensorRT engine per padded capture size, built on this GPU
// in the background the first time and cached; frames pass through meanwhile.
#include "RifeStage.h"

#include "D3D11CudaInterop.h"
#include "RifeAsync.h"
#include "RifeBackend.h"
#include "RifeDefaultModel.h"
#include "RifeKernels.h"
#include "RifeModelInfo.h"
#include "RifePacer.h"
#include "TrtEngine.h"

#include <mfapi.h>
#include <mfidl.h> // MFGetSystemTime
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace {

double NowMs() { return static_cast<double>(MFGetSystemTime()) / 10000.0; } // same clock as receiveTime

bool EndsWith(const std::wstring& s, const wchar_t* suffix) {
    const size_t n = wcslen(suffix);
    if (s.size() < n) return false;
    return _wcsicmp(s.c_str() + s.size() - n, suffix) == 0;
}

std::string ReadText(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string Fixed1(double v) {
    std::ostringstream o;
    o.precision(1);
    o << std::fixed << v;
    return o.str();
}

// Mean luma difference (0..255) above which two frames count as a scene cut.
// Fast pans in 30 fps games measured in typical footage stay well below this;
// tune with real captures (docs/RIFE-FRAME-GENERATION.md).
constexpr double kSceneCutMeanDiff = 38.0;
// Still-pixel protection ramp on the largest channel difference (0..255):
// capture noise stays under ~3 on uncompressed HDMI captures.
constexpr float kStillLo = 4.0f, kStillHi = 12.0f;
constexpr double kStatsLogIntervalMs = 30000.0;

// Shared with the background engine-build thread. Kept alive by shared_ptr so
// destroying the stage mid-build never blocks the UI (TensorRT builds can't
// be cancelled); the thread just finishes into a state nobody reads.
struct BuildState {
    std::mutex mutex;
    std::string progress;
    std::string error;
    bool outOfMemory = false;
    std::atomic<bool> done{false};
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
};

// One build per engine file at a time, process-wide: switching RIFE off and
// on (or changing a setting that recreates the stage) during a build joins
// the running build instead of starting a second one into the same file.
std::shared_ptr<BuildState> JoinOrStartBuild(const std::filesystem::path& engine,
                                             const std::function<void(std::shared_ptr<BuildState>)>& start) {
    static std::mutex registryMutex;
    static std::map<std::filesystem::path, std::weak_ptr<BuildState>> registry;
    std::lock_guard<std::mutex> lock(registryMutex);
    if (auto running = registry[engine].lock(); running && !running->done) {
        LOG_INFO("rife", "Joining the engine build already running for %s", engine.filename().string().c_str());
        return running;
    }
    auto state = std::make_shared<BuildState>();
    registry[engine] = state;
    start(state);
    return state;
}

const char* CadenceText(const rife::CadenceDecision& d) {
    if (d.kind == rife::CadenceKind::Alternate) return "game frames in a doubled capture signal";
    if (d.kind == rife::CadenceKind::EveryFrame) return "every capture frame is a new picture";
    return "pass-through";
}


// How long teardown waits for the worker's current job. A RIFE job takes tens
// of milliseconds; longer means the GPU hung or was removed (TDR is 2 s).
constexpr int kWorkerTimeoutMs = 5000;

// ------------------------------------------------------------ worker

// GPU state only the inference worker touches. Shared with the worker thread,
// so a job still running after a timed-out teardown never writes into freed
// memory (see rife::AsyncWorker::Shutdown).
struct WorkerGpu {
    unsigned long long* diffSum = nullptr;  // device
    unsigned long long* diffHost = nullptr; // pinned host
    cudaEvent_t begin = nullptr, end = nullptr;

    void Init() {
        dvtrt::CudaCheck(cudaMalloc(reinterpret_cast<void**>(&diffSum), sizeof(unsigned long long)), "cudaMalloc");
        dvtrt::CudaCheck(cudaMallocHost(reinterpret_cast<void**>(&diffHost), sizeof(unsigned long long)), "cudaMallocHost");
        dvtrt::CudaCheck(cudaEventCreate(&begin), "cudaEventCreate");
        dvtrt::CudaCheck(cudaEventCreate(&end), "cudaEventCreate");
    }
    ~WorkerGpu() {
        if (diffSum) cudaFree(diffSum);
        if (diffHost) cudaFreeHost(diffHost);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};

struct GpuJob {
    enum class Kind { PhaseDiff, Interpolate };
    Kind kind = Kind::PhaseDiff;
    std::uint64_t epoch = 0;    // RifeStageImpl::epoch_ when submitted
    std::uint64_t sequence = 0; // capture sequence of the newer frame
    rife::Backend* backend = nullptr;
    dvtrt::RegisteredTexture *a = nullptr, *b = nullptr, *out = nullptr; // out: Interpolate only
    int w = 0, h = 0, pw = 0, ph = 0;
    bool sceneDiff = false, protect = false;
};

struct GpuResult {
    GpuJob::Kind kind = GpuJob::Kind::PhaseDiff;
    std::uint64_t epoch = 0, sequence = 0;
    double meanDiff = -1.0; // PhaseDiff: change from the previous capture frame; Interpolate: scene diff (-1 = none)
    float gpuMs = -1.0f;    // Interpolate: pack + inference + unpack on the GPU
    std::string error;      // non-empty: the job failed
};

using GpuWorker = rife::AsyncWorker<GpuJob, GpuResult>;

// Runs on the worker thread. Keeps the textures mapped until the GPU is done,
// so D3D11 work the render thread submits meanwhile is never ordered behind
// RIFE (the render thread doesn't touch these textures until the job ends).
GpuResult RunGpuJob(WorkerGpu& g, const GpuJob& j) {
    GpuResult r;
    r.kind = j.kind;
    r.epoch = j.epoch;
    r.sequence = j.sequence;
    try {
        if (!j.backend || !j.a || !j.b || (j.kind == GpuJob::Kind::Interpolate && !j.out))
            throw dvtrt::TrtError("Internal error: incomplete RIFE GPU job.");
        const cudaStream_t s = j.backend->Stream();
        const double samples = static_cast<double>((j.w + 7) / 8) * ((j.h + 7) / 8);
        if (j.kind == GpuJob::Kind::PhaseDiff) {
            // Mean luma change for 30-in-60 phase detection: one tiny kernel
            // plus an 8-byte readback.
            dvtrt::MappedTextures m({j.a, j.b}, s);
            dvtrt::CudaCheck(RifeSceneDiff(m.Surface(0), m.Surface(1), j.w, j.h, g.diffSum, s), "RIFE phase diff");
            dvtrt::CudaCheck(cudaMemcpyAsync(g.diffHost, g.diffSum, sizeof(*g.diffHost), cudaMemcpyDeviceToHost, s),
                             "RIFE phase diff readback");
            dvtrt::CudaCheck(cudaStreamSynchronize(s), "RIFE phase diff");
            r.meanDiff = static_cast<double>(*g.diffHost) / samples;
            return r;
        }
        {
            dvtrt::MappedTextures m({j.a, j.b, j.out}, s);
            dvtrt::CudaCheck(cudaEventRecord(g.begin, s), "cudaEventRecord");
            dvtrt::CudaCheck(RifePackPair(m.Surface(0), m.Surface(1), j.w, j.h, j.backend->Input0(),
                                          j.backend->Input1(), j.backend->Half() ? 1 : 0, j.pw, j.ph, s),
                             "RIFE pack");
            if (j.sceneDiff) {
                dvtrt::CudaCheck(RifeSceneDiff(m.Surface(0), m.Surface(1), j.w, j.h, g.diffSum, s), "RIFE scene diff");
                dvtrt::CudaCheck(cudaMemcpyAsync(g.diffHost, g.diffSum, sizeof(*g.diffHost), cudaMemcpyDeviceToHost, s),
                                 "RIFE scene diff readback");
            }
            j.backend->Enqueue(); // ONNX Runtime's Run() may block here: fine, this is the worker
            dvtrt::CudaCheck(RifeUnpackMid(j.backend->Output(), j.backend->Half() ? 1 : 0, j.pw, j.ph, m.Surface(0),
                                           m.Surface(1), m.Surface(2), j.w, j.h, j.protect ? 1 : 0, kStillLo,
                                           kStillHi, s),
                             "RIFE unpack");
            dvtrt::CudaCheck(cudaEventRecord(g.end, s), "cudaEventRecord");
            dvtrt::CudaCheck(cudaStreamSynchronize(s), "RIFE inference");
        } // unmap after the GPU is done
        float ms = 0;
        if (cudaEventElapsedTime(&ms, g.begin, g.end) == cudaSuccess) r.gpuMs = ms;
        if (j.sceneDiff) r.meanDiff = static_cast<double>(*g.diffHost) / samples;
    } catch (const std::exception& e) {
        r.error = e.what();
        if (r.error.empty()) r.error = "RIFE GPU work failed.";
    } catch (...) {
        r.error = "RIFE GPU work failed with an unknown error.";
    }
    return r;
}

// ------------------------------------------------------------ stage

class RifeStageImpl final : public IRifeStage {
public:
    RifeStageImpl(ID3D11Device* device, const RifeSettings& s) : device_(device), settings_(s) {
        cudaDevice_ = dvtrt::CudaDeviceForD3D11(device);
        dvtrt::CudaCheck(cudaSetDevice(cudaDevice_), "cudaSetDevice");
        dvtrt::LogRuntimeOnce(cudaDevice_);
        const auto gpu = dvtrt::QueryGpu(cudaDevice_);
        if (gpu.computeMajor * 10 + gpu.computeMinor < 75)
            throw dvtrt::TrtError("RIFE needs an NVIDIA Turing (RTX 20 / GTX 16) or newer GPU; " + gpu.name +
                                  " is compute capability " + std::to_string(gpu.computeMajor) + "." +
                                  std::to_string(gpu.computeMinor) + ".");
        gpuName_ = gpu.name;
        query_.computeMajor = gpu.computeMajor;
        query_.computeMinor = gpu.computeMinor;
        query_.totalVramBytes = gpu.totalMemory;
        query_.gpuName = gpu.name;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, cudaDevice_) == cudaSuccess) query_.smCount = prop.multiProcessorCount;

        if (!s.enginePath.empty()) {
            LoadModel(s.enginePath, false);
        } else {
            // No file picked: ask for the default now (capture size unknown)
            // so a missing default switches the toggle off with a reason, and
            // again on the first frame with the real capture size.
            std::string why;
            const auto path = RifeDefaultModelPath(query_, why);
            if (path.empty()) throw dvtrt::TrtError(why.empty() ? "No RIFE model chosen." : why);
            LoadModel(path.wstring(), true);
            defaultPending_ = true;
        }

        size_t freeBefore = 0, total = 0;
        cudaMemGetInfo(&freeBefore, &total);
        freeBefore_ = freeBefore;

        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (!timer_) timer_ = CreateWaitableTimerW(nullptr, FALSE, nullptr); // pre-1803 fallback
        if (!timer_) throw dvtrt::TrtError("Could not create the RIFE pacing timer.");
        workEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr); // auto-reset
        if (!workEvent_) throw dvtrt::TrtError("Could not create the RIFE work event.");
        gpu_ = std::make_shared<WorkerGpu>();
        gpu_->Init();
        StartWorker();
        pacer_.SetConfig(PacerFromSettings());
        LOG_INFO("rife", "Stage ready on %s (%d SMs, %zu MB): pacing %s, still-pixel protection %s, scene-cut fallback %s, "
                 "inference on a worker thread",
                 gpuName_.c_str(), query_.smCount, query_.totalVramBytes >> 20, PacingName(),
                 settings_.protectStatic ? "on" : "off", settings_.sceneChangeFallback ? "on" : "off");
    }

    ~RifeStageImpl() override {
        if (timer_) { CancelWaitableTimer(timer_); CloseHandle(timer_); timer_ = nullptr; }
        const bool stopped = !worker_ || worker_->Shutdown(std::chrono::milliseconds(abandoned_ ? 0 : kWorkerTimeoutMs));
        worker_.reset();
        if (!stopped || abandoned_) {
            // The worker may still be inside a job: leave it everything it
            // can touch (textures, backend, work event). Leaked on purpose.
            if (!abandoned_)
                LOG_ERROR("rife", "The RIFE worker did not stop within %d ms (GPU hung?); leaking its GPU objects",
                          kWorkerTimeoutMs);
            AbandonGpuObjects();
            return;
        }
        DropBackend();
        ReleaseInterop();
        if (workEvent_) CloseHandle(workEvent_);
    }

    bool Configure(const RifeSettings& s) override {
        if (s.enginePath != settings_.enginePath || s.backend != settings_.backend)
            return false; // new model / backend needed
        const bool pacingChanged = s.pacing != settings_.pacing;
        settings_ = s;
        pacer_.SetConfig(PacerFromSettings());
        if (pacingChanged) LOG_INFO("rife", "Pacing set to %s", PacingName());
        return true;
    }

    bool OnFrame(ID3D11DeviceContext* ctx, const StageFrame& current, const StagePresentFn& present) override {
        if (!error_.empty() || !current.texture) return false;
        try {
            Drain(&present); // results that finished since the last wake
            if (!error_.empty()) return false;
            if (!EnsureModelFor(current) || !EnsureBackend(current)) {
                StopPacing();
                return false;
            }
            return Process(ctx, current, present);
        } catch (const std::exception& e) {
            // A failure mid-stream turns the stage into a visible pass-through,
            // never a crash and never a silent switch to another method.
            Fail(e.what());
            return false;
        }
    }

    HANDLE PacingTimer() const override { return timer_; }
    HANDLE WorkEvent() const override { return abandoned_ ? nullptr : workEvent_; }

    void OnWorkDone(ID3D11DeviceContext*, const StagePresentFn& present) override {
        if (!error_.empty()) return;
        Drain(&present);
    }

    void OnPacingTimer(ID3D11DeviceContext*, const StagePresentFn& present) override {
        if (!error_.empty()) return;
        Drain(&present);
        if (!error_.empty()) return;
        if (wantedJob_) {
            // Waiting for a midpoint: the timer is its deadline.
            if (pacer_.MidpointDeadlineMs() <= NowMs() + 0.3) AbandonInFlight(present, "by its deadline");
            else ArmTimer(pacer_.MidpointDeadlineMs(), present); // woke early
            return;
        }
        switch (pacer_.DueAt(NowMs())) {
        case rife::FramePacer::Due::Mid: PresentMidpoint(present); break;
        case rife::FramePacer::Due::Real: PresentReal(present); break;
        case rife::FramePacer::Due::None:
            if (pacer_.NextDueMs() >= 0) ArmTimer(pacer_.NextDueMs(), present); // woke early
            break;
        }
    }

    void SetDisplayRefreshHz(double hz) override {
        displayHz_ = hz; // logged by the renderer; DecideCadence reads it every frame
    }

    void Reset() override {
        // Capture restarted or the renderer's textures were recreated: drop
        // the copies and history once the worker is done with them.
        StopPacing();
        WaitForWorker();
        ReleaseInterop();
        ++epoch_; // phase results still in flight belong to the old signal
        pacer_.Reset();
        phase_.Reset();
        captureFps_ = 0;
        lastReceive_ = 0;
        cadence_ = {};
    }

    double VideoDelayMs() const override {
        // Only while frames are really being generated: in pass-through (still
        // picture, unsupported rate, engine building, error) nothing waits.
        if (!error_.empty() || !backend_ || !fallback_.empty() ||
            cadence_.kind == rife::CadenceKind::PassThrough) return 0.0;
        return pacer_.RealDelayMs();
    }

    StageStatus Status() const override {
        StageStatus st;
        st.available = true;
        st.backend = backend_ ? dvlog::Wide(backend_->Name()) : L"";
        std::string engine = modelLoaded_ ? rife::Describe(model_) + (isDefault_ ? " (default for this GPU)" : "") : "";
        if (!engineNote_.empty()) engine += (engine.empty() ? "" : ". ") + engineNote_;
        if (!error_.empty()) {
            st.state = StageState::Error;
            st.detail = dvlog::Wide(error_);
        } else if (build_ && !backend_) {
            st.state = StageState::Loading;
            std::string progress;
            {
                std::lock_guard<std::mutex> lock(build_->mutex);
                progress = build_->progress;
            }
            const auto secs = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - build_->started).count();
            st.detail = dvlog::Wide("First run at " + std::to_string(buildW_) + "x" + std::to_string(buildH_) +
                              " on this GPU: building the TensorRT engine (" + std::to_string(secs) +
                              " s so far, usually a few minutes). Frames pass through until it is ready.");
            engine = (progress.empty() ? std::string("Building TensorRT engine") : progress) +
                     (modelLoaded_ ? ". " + rife::Describe(model_) : "");
        } else if (!fallback_.empty()) {
            st.state = StageState::Fallback;
            st.detail = dvlog::Wide(fallback_);
        } else if (!backend_) {
            st.state = StageState::Loading;
            st.detail = L"Waiting for the first captured frame.";
        } else {
            st.state = StageState::Running;
            std::ostringstream d;
            d.precision(0);
            d << std::fixed << captureFps_ << " fps capture";
            if (cadence_.kind == rife::CadenceKind::Alternate) d << " (" << captureFps_ / 2 << " fps game)";
            d << " \xE2\x86\x92 " << cadence_.outputFps << " fps, "
              << (settings_.pacing == 1 ? "low latency" : "smooth") << ". Real frames wait ~";
            d.precision(1);
            d << pacer_.RealDelayMs() << " ms. Late " << pacer_.LateMidpoints() << ", skipped "
              << pacer_.DroppedMidpoints() << ", cuts " << sceneCuts_;
            st.detail = dvlog::Wide(d.str());
        }
        st.engineState = dvlog::Wide(engine);
        gpuTimes_.Percentiles(st.medianMs, st.p95Ms, st.p99Ms);
        st.processed = generated_;
        st.dropped = pacer_.LateMidpoints() + pacer_.DroppedMidpoints();
        st.vramMB = vramMB_;
        st.inWidth = st.outWidth = texW_;
        st.inHeight = st.outHeight = texH_;
        return st;
    }

private:
    // One stage-owned texture, optionally registered with CUDA.
    struct Slot {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        std::unique_ptr<dvtrt::RegisteredTexture> reg;
    };
    // Inputs: the newest picture (next pair's first input) + the one being
    // written + one that a still-running job may read.
    static constexpr int kInputSlots = 3;
    static constexpr int kPhaseSlots = 3;

    rife::PacerConfig PacerFromSettings() const {
        rife::PacerConfig c;
        c.mode = settings_.pacing == 1 ? rife::PacingMode::LowLatency : rife::PacingMode::Smooth;
        return c;
    }
    const char* PacingName() const { return settings_.pacing == 1 ? "low latency" : "smooth"; }

    // ------------------------------------------------------------ model

    void LoadModel(const std::wstring& path, bool isDefault) {
        if (!EndsWith(path, L".onnx"))
            throw dvtrt::TrtError("Select the .onnx export, not a prebuilt engine. DirectView builds the "
                                  "TensorRT engine for this GPU and caches it.");
        const std::filesystem::path onnx(path);
        if (!std::filesystem::exists(onnx)) throw dvtrt::TrtError("Model file not found: " + onnx.string());
        const auto sidecar = std::filesystem::path(onnx).concat(".json");
        if (!std::filesystem::exists(sidecar))
            throw dvtrt::TrtError("Missing " + sidecar.filename().string() +
                                  " next to the model. Re-export it with tools/rife/export_onnx.py.");
        rife::ModelInfo info;
        const std::string why = rife::ParseModelInfo(ReadText(sidecar), info);
        if (!why.empty()) throw dvtrt::TrtError("Can't use " + onnx.filename().string() + ": " + why + ".");
        model_ = info;
        modelPath_ = path;
        isDefault_ = isDefault;
        modelLoaded_ = true;
        LOG_INFO("rife", "Model %s%s: %s (id %s, format %d, %s, timestep %s, pad multiple %d)",
                 onnx.string().c_str(), isDefault ? " (default)" : "", rife::Describe(model_).c_str(),
                 model_.model.c_str(), model_.format, model_.dynamic ? "any capture size" : "fixed size",
                 model_.timestepInput.empty() ? "baked 0.5" : model_.timestepInput.c_str(), model_.padMultiple);
    }

    // On the first frame of a default-model stage, pick again now that the
    // capture size is known.
    bool EnsureModelFor(const StageFrame& c) {
        if (!defaultPending_) return true;
        defaultPending_ = false;
        query_.captureWidth = static_cast<int>(c.width);
        query_.captureHeight = static_cast<int>(c.height);
        std::string why;
        const auto path = RifeDefaultModelPath(query_, why);
        if (path.empty()) throw dvtrt::TrtError(why.empty() ? "No RIFE model chosen." : why);
        if (path.wstring() != modelPath_) LoadModel(path.wstring(), true);
        return true;
    }

    // ------------------------------------------------------------ backend

    // Makes sure a backend for this capture size exists. False while an
    // engine is building or when the model can't run at this size (the
    // reason is in fallback_).
    bool EnsureBackend(const StageFrame& c) {
        const int w = static_cast<int>(c.width), h = static_cast<int>(c.height);
        const std::string fit = rife::CheckModelFits(model_, w, h);
        if (!fit.empty()) {
            if (fallback_ != fit) LOG_WARN("rife", "Passing frames through: %s", fit.c_str());
            fallback_ = fit;
            return false;
        }
        int pw = 0, ph = 0;
        rife::PaddedSize(model_, w, h, pw, ph);
        if (backend_ && pw == backendW_ && ph == backendH_) return true;
        if (build_) {
            if (pw == buildW_ && ph == buildH_) return PollBuild();
            build_.reset(); // the capture size changed during a build; it finishes in the background
        }
        DropBackend();
        if (abandoned_) return false;
        if (settings_.backend == 1) {
            LOG_INFO("rife", "Creating the ONNX Runtime CUDA backend for %dx%d (capture %dx%d)", pw, ph, w, h);
            backend_ = rife::CreateOrtCudaBackend(modelPath_, model_, cudaDevice_, pw, ph);
            engineNote_.clear();
            OnBackendReady(pw, ph);
            return true;
        }
        enginePath_ = rife::EngineCachePath(modelPath_, cudaDevice_, pw, ph);
        if (std::filesystem::exists(enginePath_)) {
            try {
                LoadEngine(pw, ph);
                return true;
            } catch (const dvtrt::TrtError& e) {
                if (e.OutOfMemory() || rebuiltOnce_) throw;
                // A cached engine that no longer loads (driver/TensorRT
                // update, damaged file): set it aside and build a fresh one.
                rebuiltOnce_ = true;
                std::error_code ec;
                auto bad = enginePath_;
                bad += ".bad";
                std::filesystem::rename(enginePath_, bad, ec);
                LOG_WARN("rife", "Cached engine %s did not load (%s); rebuilding it", enginePath_.filename().string().c_str(),
                         e.what());
            }
        }
        StartBuild(pw, ph);
        return false;
    }

    void LoadEngine(int pw, int ph) {
        backend_ = rife::CreateTensorRtBackend(enginePath_, model_, cudaDevice_, pw, ph);
        engineNote_ = "Engine " + std::to_string(pw) + "x" + std::to_string(ph) + " cached";
        OnBackendReady(pw, ph);
    }

    void StartBuild(int pw, int ph) {
        const auto onnx = std::filesystem::path(modelPath_);
        const auto engine = enginePath_;
        const int device = cudaDevice_;
        const rife::ModelInfo model = model_;
        LOG_INFO("rife", "No cached engine for %dx%d: building %s", pw, ph, engine.filename().string().c_str());
        build_ = JoinOrStartBuild(engine, [onnx, engine, device, model, pw, ph](std::shared_ptr<BuildState> state) {
            std::thread([state, onnx, engine, device, model, pw, ph] {
                try {
                    rife::BuildTensorRtEngine(onnx, engine, model, device, pw, ph, [&](const std::string& p) {
                        std::lock_guard<std::mutex> lock(state->mutex);
                        state->progress = p;
                    });
                } catch (const dvtrt::TrtError& e) {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    state->error = e.what();
                    state->outOfMemory = e.OutOfMemory();
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    state->error = e.what();
                }
                state->done = true;
            }).detach();
        });
        buildW_ = pw;
        buildH_ = ph;
    }

    // True once the build finished and the engine loaded; throws on failure.
    bool PollBuild() {
        if (!build_->done) return false;
        std::string err;
        bool oom = false;
        {
            std::lock_guard<std::mutex> lock(build_->mutex);
            err = build_->error;
            oom = build_->outOfMemory;
        }
        const auto secs = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - build_->started).count();
        const int pw = buildW_, ph = buildH_;
        build_.reset();
        if (!err.empty()) {
            LOG_ERROR("rife", "Engine build for %dx%d failed after %lld s", pw, ph, static_cast<long long>(secs));
            throw dvtrt::TrtError(oom ? err + " Try a lighter model (Lite) or a flow-scale 0.5 export."
                                      : err, oom);
        }
        LOG_INFO("rife", "Engine for %dx%d ready after %lld s", pw, ph, static_cast<long long>(secs));
        dvtrt::CudaCheck(cudaSetDevice(cudaDevice_), "cudaSetDevice");
        LoadEngine(pw, ph);
        return true;
    }

    void OnBackendReady(int pw, int ph) {
        backendW_ = pw;
        backendH_ = ph;
        size_t freeNow = 0, total = 0;
        cudaMemGetInfo(&freeNow, &total);
        if (freeBefore_ > freeNow) vramMB_ = static_cast<double>(freeBefore_ - freeNow) / (1024.0 * 1024.0);
        LOG_INFO("rife", "Backend ready: %s at %dx%d, stage VRAM ~%.0f MB, %zu MB free", backend_->Name().c_str(), pw,
                 ph, vramMB_, freeNow >> 20);
        gpuTimes_.Reset();
    }

    // The worker may be using the backend: wait for it before freeing.
    void DropBackend() {
        if (!backend_) return;
        if (!WaitForWorker()) return; // abandoned: the backend was leaked
        cudaStreamSynchronize(backend_->Stream());
        backend_.reset();
        backendW_ = backendH_ = 0;
    }

    void Fail(const std::string& why) {
        if (error_.empty()) LOG_ERROR("rife", "Stage failed: %s", why.c_str());
        if (error_.empty()) error_ = why;
        StopPacing();
    }

    // ------------------------------------------------------------ worker

    void StartWorker() {
        const auto gpu = gpu_;
        const HANDLE event = workEvent_;
        const int device = cudaDevice_;
        worker_ = std::make_unique<GpuWorker>(
            [device] {
                const cudaError_t e = cudaSetDevice(device);
                if (e != cudaSuccess) LOG_ERROR("rife", "Worker thread: cudaSetDevice(%d) failed: %s", device,
                                                cudaGetErrorString(e));
            },
            [gpu](const GpuJob& j) { return RunGpuJob(*gpu, j); },
            [event] { SetEvent(event); });
    }

    std::uint64_t CompletedJob() const { return worker_ ? worker_->Completed() : 0; }

    // Queues GPU work. The D3D11 copies into the job's textures were issued on
    // this thread just before; flushing hands them to the GPU so the worker's
    // CUDA map orders after them.
    std::uint64_t Submit(ID3D11DeviceContext* ctx, const GpuJob& job) {
        ctx->Flush();
        return worker_->Submit(job);
    }

    // Waits (bounded) until the worker has finished every job, then takes the
    // results without presenting anything. False when the GPU stopped
    // responding: the stage has then failed and leaked the worker's objects.
    bool WaitForWorker() {
        if (abandoned_) return false;
        if (!worker_) return true;
        if (worker_->WaitIdle(std::chrono::milliseconds(kWorkerTimeoutMs))) {
            Drain(nullptr);
            return true;
        }
        LOG_ERROR("rife", "RIFE GPU work did not finish within %d ms (GPU hung or removed?)", kWorkerTimeoutMs);
        AbandonGpuObjects();
        Fail("The GPU stopped responding to RIFE frame generation. Restart DirectView; if it happens again, "
             "update the NVIDIA driver or try a lighter model.");
        return false;
    }

    // Leaks everything a hung job may still touch, so nothing is freed under
    // it. Only after a GPU hang; the stage stays failed afterwards.
    void AbandonGpuObjects() {
        abandoned_ = true;
        auto leak = [](Slot& s) {
            (void)s.reg.release();
            (void)s.srv.Detach();
            (void)s.tex.Detach();
        };
        for (auto& s : input_) leak(s);
        for (auto& s : phaseTex_) leak(s);
        leak(out_);
        leak(display_);
        (void)backend_.release();
        backendW_ = backendH_ = 0;
        texW_ = texH_ = 0;
        havePrev_ = false;
        prevInput_ = lastPhase_ = -1;
        interpJob_ = wantedJob_ = 0;
    }

    // Applies finished results in order. With `present` null (teardown) the
    // results are only taken, nothing is shown.
    void Drain(const StagePresentFn* present) {
        if (!worker_) return;
        GpuWorker::Done done;
        while (worker_->Poll(done)) {
            const GpuResult& r = done.result;
            const bool interp = r.kind == GpuJob::Kind::Interpolate;
            if (interp && done.id == interpJob_) interpJob_ = 0;
            const bool wanted = interp && done.id == wantedJob_;
            if (wanted) wantedJob_ = 0;
            if (!r.error.empty()) {
                Fail(r.error);
                continue;
            }
            if (!interp) {
                if (r.epoch == epoch_ && r.meanDiff >= 0) phase_.Add(r.sequence, r.meanDiff);
                continue;
            }
            if (r.gpuMs >= 0) {
                gpuTimes_.Add(r.gpuMs);
                if (!firstInferenceLogged_) {
                    firstInferenceLogged_ = true;
                    LOG_INFO("rife", "First generated frame: %.2f ms GPU at %ux%u (padded %dx%d), off the render thread",
                             r.gpuMs, texW_, texH_, backendW_, backendH_);
                }
            }
            if (!wanted || !present || r.epoch != epoch_ || !error_.empty()) continue; // abandoned
            OnMidpointReady(r, *present);
        }
    }

    // The worker finished the pair for the newest picture in time.
    void OnMidpointReady(const GpuResult& r, const StagePresentFn& present) {
        if (r.meanDiff > kSceneCutMeanDiff) {
            ++sceneCuts_;
            LOG_VERBOSE("rife", "Scene cut (mean luma change %.1f): real frame shown, no in-between", r.meanDiff);
            PresentRealNow(present);
            return;
        }
        const double now = NowMs();
        const double due = pacer_.PlanMidpoint(now);
        if (due < 0) {
            PresentRealNow(present); // too late to be useful
            return;
        }
        if (due <= now + 0.3) PresentMidpoint(present);
        else ArmTimer(due, present);
    }

    // The midpoint for the newest picture isn't ready and is no longer
    // useful: show the real frame without it. The job keeps running; its
    // result is dropped.
    void AbandonInFlight(const StagePresentFn& present, const char* when) {
        if (!wantedJob_) return;
        wantedJob_ = 0;
        pacer_.MidpointAbandoned(NowMs());
        LOG_VERBOSE("rife", "Midpoint not ready %s: real frame shown without it", when);
        PresentRealNow(present);
    }

    // ------------------------------------------------------------ textures

    // Creates the stage's textures for this capture size. False when the
    // worker could not be stopped (the stage failed).
    bool EnsureTextures(const StageFrame& f) {
        if (out_.reg && texW_ == f.width && texH_ == f.height) return true;
        if (!WaitForWorker()) return false;
        ReleaseInterop();
        auto make = [&](Slot& s, bool cuda, dvtrt::RegisteredTexture::Access access) {
            D3D11_TEXTURE2D_DESC d{};
            d.Width = f.width; d.Height = f.height; d.MipLevels = 1; d.ArraySize = 1;
            d.Format = DXGI_FORMAT_B8G8R8A8_UNORM; d.SampleDesc.Count = 1;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            if (FAILED(device_->CreateTexture2D(&d, nullptr, &s.tex)) ||
                FAILED(device_->CreateShaderResourceView(s.tex.Get(), nullptr, &s.srv)))
                throw dvtrt::TrtError("Could not create the RIFE frame textures (out of GPU memory?).", true);
            if (cuda) s.reg = std::make_unique<dvtrt::RegisteredTexture>(s.tex.Get(), access);
        };
        for (auto& s : input_) make(s, true, dvtrt::RegisteredTexture::Access::ReadOnly);
        for (auto& s : phaseTex_) make(s, true, dvtrt::RegisteredTexture::Access::ReadOnly);
        make(out_, true, dvtrt::RegisteredTexture::Access::WriteDiscard);
        make(display_, false, dvtrt::RegisteredTexture::Access::ReadOnly); // D3D11 only: never mapped
        texW_ = f.width; texH_ = f.height;
        // Every job has finished: all slots are free.
        inputUse_.Resize(kInputSlots);
        phaseUse_.Resize(kPhaseSlots);
        outUse_.Resize(1);
        return true;
    }

    // Call only with the worker idle (or abandoned, when the slots are empty).
    void ReleaseInterop() {
        auto release = [](Slot& s) {
            s.reg.reset(); // unregister before the texture goes
            s.srv.Reset();
            s.tex.Reset();
        };
        for (auto& s : input_) release(s);
        for (auto& s : phaseTex_) release(s);
        release(out_);
        release(display_);
        texW_ = texH_ = 0;
        havePrev_ = false;
        prevInput_ = lastPhase_ = -1;
    }

    StageFrame DisplayFrame() const { return {display_.tex.Get(), display_.srv.Get(), texW_, texH_, displaySequence_, 0}; }
    StageFrame OutFrame() const { return {out_.tex.Get(), out_.srv.Get(), texW_, texH_, displaySequence_, 0}; }

    // Copies this capture frame for 30-in-60 phase detection and queues the
    // comparison with the previous one. The result arrives a little later
    // (Drain); the detector averages over many frames, so that is fine.
    void QueuePhaseDiff(ID3D11DeviceContext* ctx, const StageFrame& c) {
        const int slot = phaseUse_.Pick(CompletedJob(), lastPhase_);
        if (slot < 0) { // the GPU is behind: skip one measurement
            lastPhase_ = -1;
            return;
        }
        ctx->CopyResource(phaseTex_[slot].tex.Get(), c.texture);
        if (lastPhase_ >= 0 && c.sequence == lastPhaseSequence_ + 1) {
            GpuJob j;
            j.kind = GpuJob::Kind::PhaseDiff;
            j.epoch = epoch_;
            j.sequence = c.sequence;
            j.backend = backend_.get();
            j.a = phaseTex_[lastPhase_].reg.get();
            j.b = phaseTex_[slot].reg.get();
            j.w = static_cast<int>(texW_);
            j.h = static_cast<int>(texH_);
            const auto id = Submit(ctx, j);
            phaseUse_.Use(lastPhase_, id);
            phaseUse_.Use(slot, id);
        }
        lastPhase_ = slot;
        lastPhaseSequence_ = c.sequence;
    }

    // ------------------------------------------------------------ pacing

    void UpdateCaptureRate(const StageFrame& c) {
        if (lastReceive_ && c.receiveTime > lastReceive_) {
            const double d = static_cast<double>(c.receiveTime - lastReceive_) / 10000.0;
            if (d > 4.0 && d < 100.0) {
                const double fps = 1000.0 / d;
                captureFps_ = captureFps_ ? captureFps_ + 0.05 * (fps - captureFps_) : fps;
            }
        }
        lastReceive_ = c.receiveTime;
    }

    // Cancels every scheduled present, and forgets a midpoint still being
    // computed (its job finishes in the background; the result is dropped).
    void StopPacing() {
        if (timer_) CancelWaitableTimer(timer_);
        pacer_.CancelPending();
        wantedJob_ = 0;
    }

    // Wakes the main loop at dueMs (same clock as NowMs). If the timer can't
    // be set, whatever is due is shown now rather than never.
    void ArmTimer(double dueMs, const StagePresentFn& present) {
        LARGE_INTEGER rel;
        rel.QuadPart = -static_cast<LONGLONG>(std::max(0.0, dueMs - NowMs()) * 10000.0); // relative, 100 ns
        if (rel.QuadPart == 0) rel.QuadPart = -1;
        if (SetWaitableTimer(timer_, &rel, 0, nullptr, nullptr, FALSE)) return;
        LOG_WARN("rife", "SetWaitableTimer failed (%lu): presenting immediately", GetLastError());
        if (wantedJob_) AbandonInFlight(present, "(no timer for its deadline)");
        else if (pacer_.PendingMid()) PresentMidpoint(present);
        else if (pacer_.PendingReal()) PresentReal(present);
    }

    void PresentMidpoint(const StagePresentFn& present) {
        if (!outUse_.IsFree(0, CompletedJob())) { // never expected: the pacer only plans finished midpoints
            LOG_WARN("rife", "Midpoint texture still in use by the GPU: midpoint skipped");
            pacer_.CancelPending();
            PresentRealNow(present);
            return;
        }
        present(OutFrame());
        ++generated_;
        const double due = pacer_.MidPresented(NowMs());
        ArmTimer(due, present);
    }

    // The real frame the pacer scheduled after the midpoint.
    void PresentReal(const StagePresentFn& present) {
        if (timer_) CancelWaitableTimer(timer_);
        present(DisplayFrame());
        pacer_.RealPresented(NowMs());
    }

    // The newest real frame, now, without a midpoint before it.
    void PresentRealNow(const StagePresentFn& present) {
        if (timer_) CancelWaitableTimer(timer_);
        present(DisplayFrame());
        pacer_.OtherPresented(NowMs());
    }

    void OnCadence(const rife::CadenceDecision& d) {
        const bool changed = d.kind != cadence_.kind || std::fabs(d.outputFps - cadence_.outputFps) > 1.0 ||
                             (d.kind == rife::CadenceKind::PassThrough && std::string(d.why) != cadence_.why);
        if (changed) {
            if (d.kind == rife::CadenceKind::PassThrough)
                LOG_INFO("rife", "Capture %.1f fps, display %.0f Hz: passing through. %s", captureFps_, displayHz_, d.why);
            else
                LOG_INFO("rife", "Capture %.1f fps, display %.0f Hz: %s, generating %.0f fps output (%s pacing)",
                         captureFps_, displayHz_, CadenceText(d), d.outputFps, PacingName());
            if (d.kind != cadence_.kind) {
                StopPacing();
                havePrev_ = false; // pairs restart: the last kept frame may be a repeat
            }
        }
        cadence_ = d;
    }

    void MaybeLogStats() {
        const double now = NowMs();
        if (lastStatsLog_ == 0) { lastStatsLog_ = now; return; }
        if (now - lastStatsLog_ < kStatsLogIntervalMs) return;
        lastStatsLog_ = now;
        double p50 = 0, p95 = 0, p99 = 0;
        gpuTimes_.Percentiles(p50, p95, p99);
        LOG_INFO("rife", "Stats: %llu generated, %llu late, %llu skipped, %llu cuts | GPU %.1f / %.1f / %.1f ms "
                 "(p50/p95/p99) | midpoint +%.1f ms, real +%.1f ms | capture %.1f fps, display %.0f Hz",
                 static_cast<unsigned long long>(generated_), static_cast<unsigned long long>(pacer_.LateMidpoints()),
                 static_cast<unsigned long long>(pacer_.DroppedMidpoints()), static_cast<unsigned long long>(sceneCuts_),
                 p50, p95, p99, pacer_.MidpointDelayMs(), pacer_.RealDelayMs(), captureFps_, displayHz_);
    }

    // A repeat of the picture we already hold (the duplicate half of a
    // 30-in-60 signal). Returns true when it is swallowed because the paced
    // presents already show this picture.
    bool OnRepeat(const StagePresentFn& present) {
        if (wantedJob_) {
            // Still computing the midpoint: the real frame goes out when the
            // result arrives, or now if the deadline has passed.
            if (pacer_.MidpointDeadlineMs() <= NowMs() + 0.3) AbandonInFlight(present, "by the repeated frame");
            return true;
        }
        if (!pacer_.PendingMid() && !pacer_.PendingReal()) return false; // nothing pending: show it as usual
        if (settings_.pacing == 1 && pacer_.PendingReal()) {
            PresentReal(present); // low latency: the repeat's arrival is the real frame's natural time
        } else {
            switch (pacer_.DueAt(NowMs())) {
            case rife::FramePacer::Due::Mid: PresentMidpoint(present); break;
            case rife::FramePacer::Due::Real: PresentReal(present); break;
            case rife::FramePacer::Due::None: break; // the timer shows it on schedule
            }
        }
        return true;
    }

    bool Process(ID3D11DeviceContext* ctx, const StageFrame& c, const StagePresentFn& present) {
        if (!EnsureTextures(c)) return false;
        UpdateCaptureRate(c);
        if (rife::NeedsPhaseDetection(captureFps_)) {
            QueuePhaseDiff(ctx, c);
        } else {
            phase_.Reset();
            lastPhase_ = -1;
        }
        OnCadence(rife::DecideCadence(captureFps_, phase_.State(), displayHz_));
        MaybeLogStats();
        if (cadence_.kind == rife::CadenceKind::PassThrough) {
            fallback_ = cadence_.why;
            return false;
        }
        fallback_.clear();
        const bool alternate = cadence_.kind == rife::CadenceKind::Alternate;
        if (alternate && static_cast<int>(c.sequence & 1) != phase_.NewContentParity()) return OnRepeat(present);

        // A new picture. If the previous one's midpoint is still being made,
        // it is too late now: show that real frame first (latest-frame policy).
        AbandonInFlight(present, "before the next picture");
        const double arrival = static_cast<double>(c.receiveTime) / 10000.0;
        const auto a = pacer_.OnPicture(arrival, cadence_.pictureIntervalMs);
        if (a.presentRealNow) PresentReal(present); // never hold a real frame back twice

        const std::uint64_t completed = CompletedJob();
        const int slot = inputUse_.Pick(completed, prevInput_);
        if (slot < 0) { // every input copy is still being read by the GPU
            havePrev_ = false;
            prevInput_ = -1;
            pacer_.OtherPresented(NowMs());
            return false;
        }
        ctx->CopyResource(input_[slot].tex.Get(), c.texture);
        const int prev = prevInput_;
        const bool pair = havePrev_ && prev >= 0 && c.sequence == prevSequence_ + (alternate ? 2u : 1u);
        prevInput_ = slot;
        prevSequence_ = c.sequence;
        havePrev_ = true;
        if (!pair || interpJob_ != 0 || !outUse_.IsFree(0, completed)) {
            // No pair yet, or the GPU is still on an earlier pair: the
            // renderer shows this real frame now.
            pacer_.OtherPresented(NowMs());
            return false;
        }

        // The real frame goes out later, from a copy the worker never maps.
        ctx->CopyResource(display_.tex.Get(), c.texture);
        displaySequence_ = c.sequence;
        GpuJob j;
        j.kind = GpuJob::Kind::Interpolate;
        j.epoch = epoch_;
        j.sequence = c.sequence;
        j.backend = backend_.get();
        j.a = input_[prev].reg.get();
        j.b = input_[slot].reg.get();
        j.out = out_.reg.get();
        j.w = static_cast<int>(texW_);
        j.h = static_cast<int>(texH_);
        j.pw = backendW_;
        j.ph = backendH_;
        j.sceneDiff = settings_.sceneChangeFallback;
        j.protect = settings_.protectStatic;
        const auto id = Submit(ctx, j);
        inputUse_.Use(prev, id);
        inputUse_.Use(slot, id);
        outUse_.Use(0, id);
        interpJob_ = wantedJob_ = id;
        ArmTimer(pacer_.MidpointDeadlineMs(), present); // the real frame never waits past this
        return true;
    }

    ID3D11Device* device_;
    RifeSettings settings_;
    int cudaDevice_ = 0;
    std::string gpuName_;
    RifeDefaultQuery query_;
    bool defaultPending_ = false;

    std::wstring modelPath_;
    rife::ModelInfo model_;
    bool modelLoaded_ = false, isDefault_ = false;

    std::filesystem::path enginePath_;
    std::unique_ptr<rife::Backend> backend_;
    int backendW_ = 0, backendH_ = 0;
    std::shared_ptr<BuildState> build_;
    int buildW_ = 0, buildH_ = 0;
    bool rebuiltOnce_ = false;
    std::string error_, fallback_, engineNote_;
    size_t freeBefore_ = 0;
    double vramMB_ = 0;

    // Stage-owned textures (see the comment at the top of the file).
    std::array<Slot, kInputSlots> input_;  // RIFE inputs (CUDA read)
    std::array<Slot, kPhaseSlots> phaseTex_; // phase detection (CUDA read)
    Slot out_;                              // generated frame (CUDA write, then presented)
    Slot display_;                          // real frame waiting to be presented (D3D11 only)
    rife::SlotTracker inputUse_, phaseUse_, outUse_;
    unsigned texW_ = 0, texH_ = 0;
    bool havePrev_ = false;
    int prevInput_ = -1;               // input slot of the newest picture
    std::uint64_t prevSequence_ = 0;   // its capture sequence
    std::uint64_t displaySequence_ = 0;
    int lastPhase_ = -1;               // phase slot of the previous capture frame
    std::uint64_t lastPhaseSequence_ = 0;

    HANDLE timer_ = nullptr;
    HANDLE workEvent_ = nullptr;
    std::shared_ptr<WorkerGpu> gpu_;
    std::uint64_t interpJob_ = 0; // interpolation job not finished yet (0 = none)
    std::uint64_t wantedJob_ = 0; // ...and its midpoint is still wanted (0 = none)
    std::uint64_t epoch_ = 0;     // bumped by Reset(): older results are dropped
    bool abandoned_ = false;      // GPU hung: worker objects leaked, stage failed

    rife::FramePacer pacer_;
    rife::PhaseDetector phase_;
    rife::CadenceDecision cadence_;
    double captureFps_ = 0, displayHz_ = 0, lastStatsLog_ = 0;
    LONGLONG lastReceive_ = 0;
    StageTimer<256> gpuTimes_;
    std::uint64_t generated_ = 0, sceneCuts_ = 0;
    bool firstInferenceLogged_ = false;

    // Last member: destroyed first if the constructor throws after creating it.
    std::unique_ptr<GpuWorker> worker_;
};

} // namespace

bool RifeBackendAvailable() { return true; }

bool RifeOrtBackendAvailable() {
#ifdef DIRECTVIEW_RIFE_ORT
    return true;
#else
    return false;
#endif
}

std::unique_ptr<IRifeStage> CreateRifeStage(ID3D11Device* device, const RifeSettings& settings,
                                            std::wstring& error) {
    try {
        return std::make_unique<RifeStageImpl>(device, settings);
    } catch (const std::exception& e) {
        error = dvlog::Wide(e.what());
        return nullptr;
    }
}
