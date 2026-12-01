#pragma once

// Shared plumbing for the experimental GPU stages (NIRE upscaling, RIFE frame
// generation). The renderer only ever sees the abstract interfaces below; a
// null stage means "feature off" and leaves the classic pipeline untouched.
// See docs/ARCHITECTURE.md for where these hooks sit in the frame path.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#ifdef _WIN32
  #include <windows.h>
  #include <d3d11.h>
#endif

#ifdef _WIN32
using StageStringT = std::wstring;
#else
using StageStringT = std::string;
#endif

enum class StageState {
    Unavailable, // backend not compiled into this build
    Off,         // compiled in, switched off
    Loading,     // loading or building an engine
    Running,     // processing frames
    Fallback,    // enabled but passing frames through (e.g. engine missing, too slow)
    Error,       // failed; see StageStatus::detail
};

// What the Experimental tab and the performance overlay show for one stage.
// Filled by the stage's Status(); every field is optional.
struct StageStatus {
    bool available = false;
    StageState state = StageState::Unavailable;
    StageStringT detail;      // one line: why it is in this state
    StageStringT backend;     // what is actually running, e.g. "TensorRT 10.x FP16"
    StageStringT engineState; // e.g. "Building TensorRT engine (first run, ~1-3 min)"
    double medianMs = 0, p95Ms = 0, p99Ms = 0; // per-frame stage time
    std::uint64_t processed = 0, dropped = 0;
    double vramMB = 0;
    unsigned inWidth = 0, inHeight = 0, outWidth = 0, outHeight = 0;
};

// Fixed-size rolling window of timings with median / P95 / P99. No heap use
// after construction, cheap enough to call Percentiles() once a second.
template <std::size_t N = 256>
class StageTimer {
public:
    void Add(double ms) {
        samples_[next_] = ms;
        next_ = (next_ + 1) % N;
        if (count_ < N) ++count_;
    }
    void Reset() { next_ = 0; count_ = 0; }
    std::size_t Count() const { return count_; }
    void Percentiles(double& median, double& p95, double& p99) const {
        median = p95 = p99 = 0;
        if (!count_) return;
        std::array<double, N> sorted{};
        std::copy_n(samples_.begin(), count_, sorted.begin());
        std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(count_));
        auto at = [&](double q) {
            const auto i = static_cast<std::size_t>(q * static_cast<double>(count_ - 1) + 0.5);
            return sorted[(std::min)(i, count_ - 1)]; // parenthesised: windows.h may define min
        };
        median = at(0.50);
        p95 = at(0.95);
        p99 = at(0.99);
    }

private:
    std::array<double, N> samples_{};
    std::size_t next_ = 0, count_ = 0;
};

#ifdef _WIN32

// One RGB image on the GPU. Textures are owned by whoever produced them and
// must stay valid until that producer is called again (or Reset()).
struct StageFrame {
    ID3D11Texture2D* texture = nullptr;
    ID3D11ShaderResourceView* view = nullptr;
    unsigned width = 0, height = 0;
    std::uint64_t sequence = 0;  // capture sequence number (gaps = dropped frames)
    LONGLONG receiveTime = 0;    // MFGetSystemTime() when the app received it (100 ns)
};

// Presents an image through the normal letterbox / sharpen / FSR / UI path.
using StagePresentFn = std::function<void(const StageFrame&)>;

// Spatial upscaler, called on the render thread once per new captured frame,
// right after YUV -> RGB conversion (input is BGRA8, capture resolution).
class IUpscaleStage {
public:
    virtual ~IUpscaleStage() = default;
    // Return true and fill `output` to replace the frame, false to pass the
    // input through unchanged (engine not ready, over budget, ...).
    virtual bool Process(ID3D11DeviceContext* context, const StageFrame& input,
                         StageFrame& output) = 0;
    // Capture restarted, resolution changed or device switched: drop history.
    virtual void Reset() {}
    virtual StageStatus Status() const = 0;
};

// Frame generator, called once per real frame after upscaling. It may present
// generated frames itself (through `present`) and decides when the real frame
// goes out. Return false to let the renderer present `current` as usual.
class IFrameGenStage {
public:
    virtual ~IFrameGenStage() = default;
    virtual bool OnFrame(ID3D11DeviceContext* context, const StageFrame& current,
                         const StagePresentFn& present) = 0;
    // Optional pacing: a waitable timer the main loop waits on next to the
    // capture event. When it fires the app calls OnPacingTimer().
    virtual HANDLE PacingTimer() const { return nullptr; }
    virtual void OnPacingTimer(ID3D11DeviceContext*, const StagePresentFn&) {}
    // Optional background GPU work: an auto-reset event the stage's worker
    // thread signals when a job finishes. The main loop waits on it next to
    // the capture event and calls OnWorkDone(), which presents whatever the
    // finished work made ready. Null = the stage does its work synchronously.
    virtual HANDLE WorkEvent() const { return nullptr; }
    virtual void OnWorkDone(ID3D11DeviceContext*, const StagePresentFn&) {}
    // Refresh rate of the monitor showing the window (0 = unknown). Decides
    // which output rates can be shown (e.g. 60 -> 120 needs a 120 Hz display).
    virtual void SetDisplayRefreshHz(double) {}
    // Optional 30-in-60 detection input (FramePhase.h). While the stage
    // returns true, the renderer compares each capture frame with the one
    // before it on the GPU, before any upscale stage, and reports the mean
    // luma change (0..255) a few frames later, oldest first. Skipped across
    // capture gaps.
    virtual bool WantsPhaseMeasurements() const { return false; }
    virtual void OnPhaseMeasurement(std::uint64_t /*sequence*/, double /*meanDiff*/) {}
    // How long real frames are held back right now compared with showing
    // them on arrival, in ms (0 while passing frames through). The app can
    // delay audio by the same amount ("Delay audio to match", AudioSync.h).
    virtual double VideoDelayMs() const { return 0.0; }
    virtual void Reset() {}
    virtual StageStatus Status() const = 0;
};

#endif
