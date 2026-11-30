// RIFE v4.26 frame generation stage (DIRECTVIEW_ENABLE_RIFE=ON).
//
// Per real frame, on the render thread:
//   1. Map the current RGB texture, the previous real frame and the output
//      texture into CUDA (D3D11 interop, no CPU copies).
//   2. Pack both frames into padded NCHW tensors, run RIFE (TensorRT or ONNX
//      Runtime CUDA), unpack the t = 0.5 midpoint into the output texture.
//   3. Present the midpoint now and the real frame half an input interval
//      later (waitable timer), see RifePacer.h for the rules.
// The renderer's own present path (letterbox, sharpen/FSR, UI) is reused for
// both, so nothing here draws.

#include "RifeStage.h"

#include "D3D11CudaInterop.h"
#include "ImageKernels.h"
#include "RifeBackend.h"
#include "RifeKernels.h"
#include "RifeModelInfo.h"
#include "RifePacer.h"
#include "TrtEngine.h"

#include <mfapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace {

std::wstring Widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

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

// Mean luma difference (0..255) above which two frames count as a scene cut.
// Fast pans in 30 fps games measured in typical footage stay well below this;
// tune with real captures (docs/RIFE-FRAME-GENERATION.md).
constexpr double kSceneCutMeanDiff = 38.0;

// Shared with the background engine-build thread. Kept alive by shared_ptr so
// destroying the stage mid-build never blocks the UI (TensorRT builds can't
// be cancelled); the thread just finishes into a state nobody reads.
struct BuildState {
    std::mutex mutex;
    std::string progress;
    std::string error;
    std::atomic<bool> done{false};
};

class RifeStageImpl final : public IRifeStage {
public:
    RifeStageImpl(ID3D11Device* device, const RifeSettings& s) : device_(device), settings_(s) {
        cudaDevice_ = dvtrt::CudaDeviceForD3D11(device);
        dvtrt::CudaCheck(cudaSetDevice(cudaDevice_), "cudaSetDevice");
        const auto gpu = dvtrt::QueryGpu(cudaDevice_);
        if (gpu.computeMajor * 10 + gpu.computeMinor < 75)
            throw dvtrt::TrtError("RIFE needs an NVIDIA Turing (RTX 20 / GTX 16) or newer GPU; " + gpu.name +
                                  " is compute capability " + std::to_string(gpu.computeMajor) + "." +
                                  std::to_string(gpu.computeMinor) + ".");
        gpuName_ = gpu.name;

        if (s.enginePath.empty())
            throw dvtrt::TrtError("Choose the RIFE v4.26 .onnx file made by tools/rife/export_onnx.py "
                                  "(docs/RIFE-FRAME-GENERATION.md).");
        modelPath_ = s.enginePath;
        if (!EndsWith(s.enginePath, L".onnx"))
            throw dvtrt::TrtError("Select the .onnx export, not a prebuilt engine. DirectView builds the "
                                  "TensorRT engine for this GPU and caches it.");
        const auto sidecar = std::filesystem::path(modelPath_).concat(".json");
        if (!std::filesystem::exists(sidecar))
            throw dvtrt::TrtError("Missing " + sidecar.filename().string() +
                                  " next to the model. Re-export with tools/rife/export_onnx.py.");
        const std::string why = rife::ParseModelInfo(ReadText(sidecar), model_);
        if (!why.empty()) throw dvtrt::TrtError("Can't use this model: " + why + ".");
        const std::string fit = rife::CheckModelFits(model_, model_.captureW, model_.captureH,
                                                     s.precision == 0, s.flowScale < 0.75f ? 0.5 : 1.0);
        if (!fit.empty()) throw dvtrt::TrtError("Can't use this model: " + fit + ".");

        size_t freeBefore = 0, total = 0;
        cudaMemGetInfo(&freeBefore, &total);
        freeBefore_ = freeBefore;

        if (s.backend == 1) {
            backend_ = rife::CreateOrtCudaBackend(modelPath_, model_, cudaDevice_);
            OnBackendReady();
        } else {
            enginePath_ = rife::EngineCachePath(modelPath_, cudaDevice_);
            if (std::filesystem::exists(enginePath_)) {
                LoadEngine(); // throws if incompatible -> app shows why
            } else {
                StartBuild();
            }
        }
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                        TIMER_ALL_ACCESS);
        if (!timer_) timer_ = CreateWaitableTimerW(nullptr, FALSE, nullptr); // pre-1803 fallback
        dvtrt::CudaCheck(cudaMalloc(reinterpret_cast<void**>(&diffSum_), sizeof(unsigned long long)), "cudaMalloc");
        dvtrt::CudaCheck(cudaMallocHost(reinterpret_cast<void**>(&diffHost_), sizeof(unsigned long long)), "cudaMallocHost");
        dvtrt::CudaCheck(cudaEventCreate(&evBegin_), "cudaEventCreate");
        dvtrt::CudaCheck(cudaEventCreate(&evEnd_), "cudaEventCreate");
        pacer_.SetConfig(PacerFromSettings());
    }

    ~RifeStageImpl() override {
        if (timer_) { CancelWaitableTimer(timer_); CloseHandle(timer_); }
        ReleaseInterop();
        if (diffSum_) cudaFree(diffSum_);
        if (diffHost_) cudaFreeHost(diffHost_);
        if (evBegin_) cudaEventDestroy(evBegin_);
        if (evEnd_) cudaEventDestroy(evEnd_);
    }

    bool Configure(const RifeSettings& s) override {
        if (s.enginePath != settings_.enginePath || s.backend != settings_.backend ||
            s.precision != settings_.precision || s.flowScale != settings_.flowScale)
            return false; // new model / engine needed
        settings_ = s;
        pacer_.SetConfig(PacerFromSettings());
        return true;
    }

    bool OnFrame(ID3D11DeviceContext* ctx, const StageFrame& current, const StagePresentFn& present) override {
        if (!PollBuild()) return false;
        if (!backend_ || !current.texture) return false;
        try {
            return Process(ctx, current, present);
        } catch (const std::exception& e) {
            // A failure mid-stream turns the stage into a visible pass-through,
            // never a crash and never a silent switch to another method.
            Fail(e.what());
            return false;
        }
    }

    HANDLE PacingTimer() const override { return timer_; }

    void OnPacingTimer(ID3D11DeviceContext*, const StagePresentFn& present) override {
        if (!pacer_.PendingReal()) return;
        present(PrevFrame());
        pacer_.RealPresented(NowMs());
    }

    void Reset() override {
        // rgbTexture_ is recreated by the renderer: drop interop and history.
        if (timer_) CancelWaitableTimer(timer_);
        ReleaseInterop();
        pacer_.Reset();
        phase_.Reset();
        havePrev_ = false;
        fpsEstimate_ = 0;
        lastReceive_ = 0;
    }

    StageStatus Status() const override {
        StageStatus st;
        st.available = true;
        st.backend = backend_ ? Widen(backend_->Name()) : L"";
        if (!error_.empty()) {
            st.state = StageState::Error;
            st.detail = Widen(error_);
        } else if (build_ && !backend_) {
            st.state = StageState::Loading;
            std::lock_guard<std::mutex> lock(build_->mutex);
            st.engineState = Widen(build_->progress.empty() ? "Building TensorRT engine" : build_->progress);
            st.detail = L"First run on this GPU: building the TensorRT engine. Frames pass through until it is ready.";
        } else if (!fallback_.empty()) {
            st.state = StageState::Fallback;
            st.detail = Widen(fallback_);
        } else {
            st.state = StageState::Running;
            const double pair = pacer_.IntervalMs() * 0.5;
            std::wstringstream d;
            d.precision(1);
            d << std::fixed << (cadenceMode_ == rife::InputCadence::Doubled60 ? L"30 fps in 60 Hz" : L"30 fps capture")
              << L", 2x. Frame-pairing delay ~" << pair << L" ms. Late " << pacer_.LateMidpoints()
              << L", cuts " << sceneCuts_;
            st.detail = d.str();
        }
        st.engineState = st.engineState.empty() ? Widen(engineNote_) : st.engineState;
        gpuTimes_.Percentiles(st.medianMs, st.p95Ms, st.p99Ms);
        st.processed = generated_;
        st.dropped = droppedMidpoints_;
        st.vramMB = vramMB_;
        st.inWidth = st.outWidth = static_cast<unsigned>(model_.captureW);
        st.inHeight = st.outHeight = static_cast<unsigned>(model_.captureH);
        return st;
    }

private:
    rife::PacerConfig PacerFromSettings() const {
        rife::PacerConfig c;
        c.lowLatency = false; // even pacing; low-latency mode is an option in RifePacer for a later UI row
        return c;
    }

    void LoadEngine() {
        backend_ = rife::CreateTensorRtBackend(enginePath_, model_, cudaDevice_);
        engineNote_ = "Engine cached: " + enginePath_.filename().string();
        OnBackendReady();
    }

    void StartBuild() {
        build_ = std::make_shared<BuildState>();
        auto state = build_;
        const auto onnx = std::filesystem::path(modelPath_);
        const auto engine = enginePath_;
        const int device = cudaDevice_;
        std::thread([state, onnx, engine, device] {
            try {
                rife::BuildTensorRtEngine(onnx, engine, device, [&](const std::string& p) {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    state->progress = p;
                });
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(state->mutex);
                state->error = e.what();
            }
            state->done = true;
        }).detach();
    }

    // Returns true when the backend is ready (or failed: then error_ is set).
    bool PollBuild() {
        if (!build_ || backend_) return error_.empty();
        if (!build_->done) return false;
        std::string err;
        { std::lock_guard<std::mutex> lock(build_->mutex); err = build_->error; }
        if (!err.empty()) { Fail(err); return false; }
        try {
            dvtrt::CudaCheck(cudaSetDevice(cudaDevice_), "cudaSetDevice");
            LoadEngine();
        } catch (const std::exception& e) {
            Fail(e.what());
            return false;
        }
        return true;
    }

    void OnBackendReady() {
        size_t freeNow = 0, total = 0;
        cudaMemGetInfo(&freeNow, &total);
        if (freeBefore_ > freeNow) vramMB_ = static_cast<double>(freeBefore_ - freeNow) / (1024.0 * 1024.0);
    }

    void Fail(const std::string& why) {
        LOG_ERROR("rife", "Stage failed: %s", why.c_str());
        error_ = why;
        if (timer_) CancelWaitableTimer(timer_);
    }

    void EnsureTextures(const StageFrame& f) {
        if (prev_ && texW_ == f.width && texH_ == f.height) {
            if (!cur_ || cur_->Texture() != f.texture) RegisterCurrent(f.texture);
            return;
        }
        ReleaseInterop();
        auto make = [&](ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11ShaderResourceView>& srv) {
            D3D11_TEXTURE2D_DESC d{};
            d.Width = f.width; d.Height = f.height; d.MipLevels = 1; d.ArraySize = 1;
            d.Format = DXGI_FORMAT_B8G8R8A8_UNORM; d.SampleDesc.Count = 1;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            if (FAILED(device_->CreateTexture2D(&d, nullptr, &tex)) ||
                FAILED(device_->CreateShaderResourceView(tex.Get(), nullptr, &srv)))
                throw dvtrt::TrtError("Could not create the RIFE frame textures (out of GPU memory?).", true);
        };
        make(prevTex_, prevSrv_);
        make(outTex_, outSrv_);
        make(lastTex_, lastSrv_);
        texW_ = f.width; texH_ = f.height;
        prev_ = std::make_unique<dvtrt::RegisteredTexture>(prevTex_.Get(), dvtrt::RegisteredTexture::Access::ReadOnly);
        out_ = std::make_unique<dvtrt::RegisteredTexture>(outTex_.Get(), dvtrt::RegisteredTexture::Access::WriteDiscard);
        last_ = std::make_unique<dvtrt::RegisteredTexture>(lastTex_.Get(), dvtrt::RegisteredTexture::Access::ReadOnly);
        haveLast_ = false;
        RegisterCurrent(f.texture);
        havePrev_ = false;
    }

    // The renderer releases rgbTexture_ before it calls Reset(), so hold our
    // own reference for as long as the CUDA registration exists.
    void RegisterCurrent(ID3D11Texture2D* texture) {
        cur_.reset();
        curRef_ = texture;
        cur_ = std::make_unique<dvtrt::RegisteredTexture>(texture, dvtrt::RegisteredTexture::Access::ReadOnly);
    }

    void ReleaseInterop() {
        cur_.reset(); prev_.reset(); out_.reset(); last_.reset(); // unregister before the textures go
        curRef_.Reset();
        prevSrv_.Reset(); prevTex_.Reset(); outSrv_.Reset(); outTex_.Reset();
        lastSrv_.Reset(); lastTex_.Reset();
        haveLast_ = false;
        texW_ = texH_ = 0;
        havePrev_ = false;
    }

    StageFrame PrevFrame() const { return {prevTex_.Get(), prevSrv_.Get(), texW_, texH_, prevSequence_, 0}; }
    StageFrame OutFrame(const StageFrame& c) const { return {outTex_.Get(), outSrv_.Get(), texW_, texH_, c.sequence, c.receiveTime}; }

    void KeepAsPrevious(ID3D11DeviceContext* ctx, const StageFrame& c) {
        ctx->CopyResource(prevTex_.Get(), c.texture);
        prevSequence_ = c.sequence;
        havePrev_ = true;
    }

    // Mean luma change (0..255) from the previous capture frame, for 30-in-60
    // phase detection. One tiny kernel plus an 8-byte readback per frame.
    double DiffToLastCapture(ID3D11DeviceContext* ctx, const StageFrame& c) {
        double mean = -1.0;
        if (haveLast_ && c.sequence == lastSequence_ + 1) {
            const cudaStream_t s = backend_->Stream();
            const int w = static_cast<int>(texW_), h = static_cast<int>(texH_);
            {
                dvtrt::MappedTextures m({last_.get(), cur_.get()}, s);
                dvtrt::CudaCheck(RifeSceneDiff(m.Surface(0), m.Surface(1), w, h, diffSum_, s), "RIFE phase diff");
                dvtrt::CudaCheck(cudaMemcpyAsync(diffHost_, diffSum_, sizeof(*diffHost_), cudaMemcpyDeviceToHost, s),
                                 "RIFE phase diff readback");
            }
            dvtrt::CudaCheck(cudaStreamSynchronize(s), "RIFE phase diff");
            mean = static_cast<double>(*diffHost_) / (static_cast<double>((w + 7) / 8) * ((h + 7) / 8));
        }
        ctx->CopyResource(lastTex_.Get(), c.texture);
        lastSequence_ = c.sequence;
        haveLast_ = true;
        return mean;
    }

    // RIFE(prev, current) -> out. Blocks until the GPU is done (the result
    // decides what to present). Returns false on a detected scene cut.
    bool Interpolate(double& gpuMs) {
        const cudaStream_t s = backend_->Stream();
        const int w = static_cast<int>(texW_), h = static_cast<int>(texH_);
        {
            dvtrt::MappedTextures m({prev_.get(), cur_.get(), out_.get()}, s);
            dvtrt::CudaCheck(cudaEventRecord(evBegin_, s), "cudaEventRecord");
            dvtrt::CudaCheck(RifePackPair(m.Surface(0), m.Surface(1), w, h, backend_->Input0(), backend_->Input1(),
                                          backend_->Half() ? 1 : 0, model_.paddedW, model_.paddedH, s),
                             "RIFE pack");
            if (settings_.sceneChangeFallback) {
                dvtrt::CudaCheck(RifeSceneDiff(m.Surface(0), m.Surface(1), w, h, diffSum_, s), "RIFE scene diff");
                dvtrt::CudaCheck(cudaMemcpyAsync(diffHost_, diffSum_, sizeof(*diffHost_), cudaMemcpyDeviceToHost, s),
                                 "RIFE scene diff readback");
            }
            backend_->Enqueue();
            dvtrt::CudaCheck(dvtrt::UnpackNchwToBgra8(backend_->Output(),
                                                      backend_->Half() ? dvtrt::TensorType::Float16
                                                                       : dvtrt::TensorType::Float32,
                                                      model_.paddedW, model_.paddedH, dvtrt::Rect{0, 0, w, h},
                                                      m.Surface(2), 0, 0, s),
                             "RIFE unpack");
            dvtrt::CudaCheck(cudaEventRecord(evEnd_, s), "cudaEventRecord");
        } // unmap: D3D11 work submitted after this waits for the CUDA work above
        dvtrt::CudaCheck(cudaStreamSynchronize(s), "RIFE inference");
        float ms = 0;
        cudaEventElapsedTime(&ms, evBegin_, evEnd_);
        gpuMs = ms;
        gpuTimes_.Add(ms);
        if (settings_.sceneChangeFallback) {
            const double samples = static_cast<double>((w + 7) / 8) * ((h + 7) / 8);
            if (static_cast<double>(*diffHost_) / samples > kSceneCutMeanDiff) { ++sceneCuts_; return false; }
        }
        return true;
    }

    void UpdateCadence(const StageFrame& c) {
        if (lastReceive_ && c.receiveTime > lastReceive_) {
            const double d = static_cast<double>(c.receiveTime - lastReceive_) / 10000.0;
            if (d > 5.0 && d < 100.0) {
                const double fps = 1000.0 / d;
                fpsEstimate_ = fpsEstimate_ ? fpsEstimate_ + 0.05 * (fps - fpsEstimate_) : fps;
            }
        }
        lastReceive_ = c.receiveTime;
        cadenceMode_ = rife::ClassifyCadence(fpsEstimate_);
    }

    bool Process(ID3D11DeviceContext* ctx, const StageFrame& c, const StagePresentFn& present) {
        if (static_cast<int>(c.width) != model_.captureW || static_cast<int>(c.height) != model_.captureH) {
            fallback_ = rife::CheckModelFits(model_, static_cast<int>(c.width), static_cast<int>(c.height),
                                             model_.precision == "fp16", model_.scale);
            return false;
        }
        EnsureTextures(c);
        UpdateCadence(c);
        if (cadenceMode_ == rife::InputCadence::Unsupported) {
            std::ostringstream o;
            o.precision(1);
            o << std::fixed << "Passing frames through: capture is ~" << fpsEstimate_
              << " fps. RIFE needs a 30 fps capture, or 30 fps content in a 60 Hz capture.";
            fallback_ = o.str();
            pacer_.Reset(); phase_.Reset();
            KeepAsPrevious(ctx, c);
            return false;
        }
        fallback_.clear();
        double gpuMs = 0;

        if (cadenceMode_ == rife::InputCadence::Doubled60) {
            // 30 fps content in a 60 Hz capture: every game frame arrives
            // twice. Measure which capture parity brings new content, show
            // mid(previous, new) on the new frame and the real image on its
            // duplicate one tick later. Unlike a fixed cadence this cannot
            // lock onto the wrong phase (midpoint after the real frame).
            const double d = DiffToLastCapture(ctx, c);
            if (d < 0) { phase_.Reset(); havePrev_ = false; return false; } // gap: relock
            phase_.Add(c.sequence, d);
            const int parity = phase_.NewContentParity();
            if (parity < 0) {
                fallback_ = "60 Hz capture without a steady 30 fps game cadence (static image or a 60 fps game): "
                            "passing frames through.";
                havePrev_ = false;
                return false;
            }
            if (static_cast<int>(c.sequence & 1) != parity) return false; // duplicate: shows the real frame
            const bool pair = havePrev_ && c.sequence == prevSequence_ + 2;
            if (!pair || !Interpolate(gpuMs)) { KeepAsPrevious(ctx, c); return false; }
            present(OutFrame(c));
            ++generated_;
            KeepAsPrevious(ctx, c);
            return true;
        }

        // Native 30 fps capture: timed presents.
        const double arrival = static_cast<double>(c.receiveTime) / 10000.0;
        const auto r = pacer_.OnFrame(arrival, c.sequence, false);
        if (r.flushPendingReal) {
            CancelWaitableTimer(timer_);
            present(PrevFrame()); // latest-frame policy: never hold a real frame back twice
            pacer_.RealPresented(NowMs());
        }
        if (r.presentRealNow || !havePrev_) { KeepAsPrevious(ctx, c); return false; }
        if (!Interpolate(gpuMs)) { KeepAsPrevious(ctx, c); return false; }
        if (!pacer_.MidpointReady(arrival, NowMs())) {
            ++droppedMidpoints_;
            KeepAsPrevious(ctx, c);
            return false;
        }
        present(OutFrame(c));
        ++generated_;
        const double now = NowMs();
        const double due = pacer_.ScheduleReal(arrival, now);
        KeepAsPrevious(ctx, c); // prev now holds the real frame the timer will show
        LARGE_INTEGER rel;
        rel.QuadPart = -static_cast<LONGLONG>(std::max(0.0, due - now) * 10000.0); // relative, 100 ns
        if (!SetWaitableTimer(timer_, &rel, 0, nullptr, nullptr, FALSE)) {
            present(PrevFrame()); // timer unavailable: show it now rather than never
            pacer_.RealPresented(NowMs());
        }
        return true;
    }

    ID3D11Device* device_;
    RifeSettings settings_;
    int cudaDevice_ = 0;
    std::string gpuName_;
    std::wstring modelPath_;
    std::filesystem::path enginePath_;
    rife::ModelInfo model_;
    std::unique_ptr<rife::Backend> backend_;
    std::shared_ptr<BuildState> build_;
    std::string error_, fallback_, engineNote_;
    size_t freeBefore_ = 0;
    double vramMB_ = 0;

    ComPtr<ID3D11Texture2D> prevTex_, outTex_, curRef_;
    ComPtr<ID3D11ShaderResourceView> prevSrv_, outSrv_;
    std::unique_ptr<dvtrt::RegisteredTexture> cur_, prev_, out_;
    unsigned texW_ = 0, texH_ = 0;
    bool havePrev_ = false;
    std::uint64_t prevSequence_ = 0;

    unsigned long long* diffSum_ = nullptr;
    unsigned long long* diffHost_ = nullptr;
    cudaEvent_t evBegin_ = nullptr, evEnd_ = nullptr;
    HANDLE timer_ = nullptr;

    rife::RifePacer pacer_;
    rife::PhaseDetector phase_;
    ComPtr<ID3D11Texture2D> lastTex_;
    ComPtr<ID3D11ShaderResourceView> lastSrv_;
    std::unique_ptr<dvtrt::RegisteredTexture> last_;
    bool haveLast_ = false;
    std::uint64_t lastSequence_ = 0;
    rife::InputCadence cadenceMode_ = rife::InputCadence::Unsupported;
    double fpsEstimate_ = 0;
    LONGLONG lastReceive_ = 0;
    StageTimer<256> gpuTimes_;
    std::uint64_t generated_ = 0, droppedMidpoints_ = 0, sceneCuts_ = 0;
};

} // namespace

bool RifeBackendAvailable() { return true; }

std::unique_ptr<IRifeStage> CreateRifeStage(ID3D11Device* device, const RifeSettings& settings,
                                            std::wstring& error) {
    try {
        return std::make_unique<RifeStageImpl>(device, settings);
    } catch (const std::exception& e) {
        error = Widen(e.what());
        return nullptr;
    }
}
