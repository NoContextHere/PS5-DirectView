#pragma once
// Portable (no GPU, no OS) scheduling rules for RIFE frame generation.
// Unit-tested in tests/RifePacingTests.cpp.
//
// RIFE needs both real frames before it can make the frame between them, so
// the midpoint between pictures N-1 and N can only be shown after N has
// arrived and inference has finished. Two ways to place the frames:
//
//  * Smooth (default): the midpoint is shown a fixed delay D after N arrives
//    and N half a picture interval after that, so every output frame is on
//    screen for the same time. D follows the measured inference time (90th
//    percentile + 1 ms), so real frames wait D + half an interval.
//  * Low latency: the midpoint is shown as soon as it is ready and N half an
//    interval after it arrived, as if there were no inference. Real frames
//    wait only half an interval, but when inference is slow the midpoint is
//    on screen for less time than the real frame (uneven motion).
//
// Latest-frame policy: nothing is ever queued. When picture N+1 arrives
// while N still has presents pending, a midpoint that was not shown yet is
// dropped and N is shown at once, so a slow GPU drops generated frames
// instead of building up delay. A midpoint that would be ready later than
// 90% of the half interval is dropped too.
//
// Inference runs on a worker thread (RifeAsync.h): OnPicture() when the
// picture arrives, PlanMidpoint() when the worker reports the result, and
// MidpointAbandoned() when the next picture arrives first.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rife {

enum class PacingMode { Smooth = 0, LowLatency = 1 };

// ------------------------------------------------------------- cadence

// What the 30-in-60 detector sees in a 50/60/100/120 Hz capture.
enum class PhaseState {
    Locking,  // not enough frames measured yet
    Static,   // nothing is moving
    FullRate, // every capture frame brings a new picture (60 fps game in 60 Hz)
    HalfRate, // every other capture frame is new (30 fps game in 60 Hz)
};

// 60 Hz capture carrying 30 fps content: each game frame arrives twice.
// Instead of guessing the phase (the built-in interpolator samples a fixed
// parity, which after a reseed can be the duplicate and then shows the
// midpoint *after* the real frame it leads to: backwards judder), measure
// which capture parity brings new content. meanDiff is the mean luma change
// (0..255) from the previous capture frame.
class PhaseDetector {
public:
    void Reset() { ema_[0] = ema_[1] = 0; count_ = 0; }
    void Add(std::uint64_t sequence, double meanDiff) {
        double& e = ema_[sequence & 1];
        e += 0.25 * (meanDiff - e);
        if (count_ < 1000) ++count_;
    }
    PhaseState State() const {
        if (count_ < 8) return PhaseState::Locking;
        const double h = ema_[HighParity()], l = ema_[1 - HighParity()];
        if (h < 0.3) return PhaseState::Static;
        if (h < 4.0 * l + 0.2) return PhaseState::FullRate; // both parities change
        return PhaseState::HalfRate;
    }
    // Parity (0/1) of the frames that carry new game frames, or -1 unless
    // the signal is clearly half-rate (30 fps game in 60 Hz).
    int NewContentParity() const { return State() == PhaseState::HalfRate ? HighParity() : -1; }

private:
    int HighParity() const { return ema_[1] > ema_[0] ? 1 : 0; }
    double ema_[2]{};
    int count_ = 0;
};

enum class CadenceKind {
    PassThrough, // no generation; CadenceDecision::why says why
    EveryFrame,  // every capture frame is a new picture: output 2x the capture rate
    Alternate,   // every other capture frame is new: output = capture rate
};

struct CadenceDecision {
    CadenceKind kind = CadenceKind::PassThrough;
    double pictureIntervalMs = 0; // time between new pictures
    double outputFps = 0;
    const char* why = "";         // PassThrough reason, a static string
};

// Capture rates where some captured frames may be repeats of the game's
// previous frame, so the phase detector has to decide.
inline bool NeedsPhaseDetection(double captureFps) {
    return (captureFps >= 47.0 && captureFps <= 62.0) || (captureFps >= 95.0 && captureFps <= 122.0);
}

// displayHz: refresh rate of the monitor showing DirectView (0 = unknown,
// treated as 60). Generation is only offered where the display can show it.
inline CadenceDecision DecideCadence(double captureFps, PhaseState phase, double displayHz) {
    CadenceDecision d;
    if (!std::isfinite(captureFps) || captureFps <= 0) { d.why = "Measuring the capture frame rate."; return d; }
    const double display = displayHz > 0 ? displayHz : 60.0;
    if (captureFps >= 23.0 && captureFps <= 31.5) { // 24 / 25 / 30 fps capture
        if (2.0 * captureFps > display + 1.5) {
            d.why = "The display refreshes too slowly to show twice the capture rate.";
            return d;
        }
        d.kind = CadenceKind::EveryFrame;
        d.pictureIntervalMs = 1000.0 / captureFps;
        d.outputFps = 2.0 * captureFps;
        return d;
    }
    if (NeedsPhaseDetection(captureFps)) {
        switch (phase) {
        case PhaseState::Locking:
            d.why = "Measuring the game's frame rate inside the capture signal.";
            return d;
        case PhaseState::Static:
            d.why = "Nothing is moving: passing frames through.";
            return d;
        case PhaseState::HalfRate:
            if (captureFps > display + 1.5) {
                d.why = "The display refreshes slower than the capture.";
                return d;
            }
            d.kind = CadenceKind::Alternate;
            d.pictureIntervalMs = 2000.0 / captureFps;
            d.outputFps = captureFps;
            return d;
        case PhaseState::FullRate:
            if (2.0 * captureFps > display + 2.0) {
                d.why = captureFps < 70.0
                    ? "The game already runs at the capture rate (60 fps). Doubling it needs a 120 Hz or faster display."
                    : "The game already runs at the capture rate. Doubling it needs a display twice as fast.";
                return d;
            }
            d.kind = CadenceKind::EveryFrame;
            d.pictureIntervalMs = 1000.0 / captureFps;
            d.outputFps = 2.0 * captureFps;
            return d;
        }
    }
    d.why = "This capture frame rate is not supported (needs 24-30, 50/60 or 100/120 fps).";
    return d;
}

// ------------------------------------------------------------- pacing

struct PacerConfig {
    PacingMode mode = PacingMode::Smooth;
    double minGapMs = 3.0;          // never present two frames closer than this
    double maxInferenceShare = 0.9; // midpoint later than this share of the half interval is dropped
    double smoothMarginMs = 1.0;    // Smooth: added to the 90th percentile inference time
};

class FramePacer {
public:
    explicit FramePacer(PacerConfig config = {}) : config_(config) {}
    void SetConfig(const PacerConfig& c) { config_ = c; }
    const PacerConfig& Config() const { return config_; }

    void Reset() {
        pendingMid_ = pendingReal_ = false;
        arrival_ = 0; interval_ = 1000.0 / 30.0; delay_ = 0; midDue_ = realDue_ = 0;
        lastPresent_ = -1e9;
        samples_ = 0; next_ = 0;
    }

    struct Arrival {
        bool presentRealNow = false; // show the previous real frame now, before anything else
        bool midDropped = false;     // the previous midpoint was never shown
    };

    // A new picture arrived. intervalMs: time between pictures.
    Arrival OnPicture(double arrivalMs, double intervalMs) {
        Arrival a;
        if (pendingMid_) { a.midDropped = true; a.presentRealNow = true; ++droppedMid_; }
        if (pendingReal_) a.presentRealNow = true;
        pendingMid_ = pendingReal_ = false;
        arrival_ = arrivalMs;
        if (std::isfinite(intervalMs) && intervalMs > 1.0) interval_ = intervalMs;
        return a;
    }

    // Inference for the current picture finished at readyMs. Returns when
    // the midpoint should be shown, or a negative value when it is too late
    // to be useful: then the caller shows the real frame instead.
    double PlanMidpoint(double readyMs) {
        const double took = readyMs - arrival_;
        const double budget = Half() * config_.maxInferenceShare;
        AddSample(took);
        if (took > budget) { ++late_; return -1.0; }
        delay_ = config_.mode == PacingMode::Smooth ? std::clamp(Percentile90() + config_.smoothMarginMs, 0.0, budget)
                                                    : 0.0;
        midDue_ = std::max({readyMs, arrival_ + delay_, lastPresent_ + config_.minGapMs});
        pendingMid_ = true;
        return midDue_;
    }

    // The midpoint went out at presentedMs. Returns when the real frame is due.
    double MidPresented(double presentedMs) {
        pendingMid_ = false;
        lastPresent_ = presentedMs;
        realDue_ = std::max(presentedMs + config_.minGapMs, arrival_ + delay_ + Half());
        pendingReal_ = true;
        return realDue_;
    }

    // Latest time the current picture's midpoint can be ready and still be
    // shown (the same budget PlanMidpoint checks). Past it, the real frame
    // goes out without waiting for inference.
    double MidpointDeadlineMs() const { return arrival_ + Half() * config_.maxInferenceShare; }

    // Inference for the current picture was still running at nowMs when the
    // next picture arrived (call before OnPicture). Its midpoint is never
    // shown: counted as late, and the time so far feeds Smooth's delay.
    void MidpointAbandoned(double nowMs) {
        AddSample(std::max(nowMs - arrival_, Half() * config_.maxInferenceShare));
        ++late_;
    }

    // The pending real frame went out.
    void RealPresented(double presentedMs) { pendingReal_ = false; lastPresent_ = presentedMs; }
    // Something else was shown (a pass-through frame); keeps the minimum gap honest.
    void OtherPresented(double presentedMs) { lastPresent_ = presentedMs; }
    // Abandon whatever is pending (stage reset or failure).
    void CancelPending() { pendingMid_ = pendingReal_ = false; }

    enum class Due { None, Mid, Real };
    // What should be presented at nowMs (events due within slackMs count).
    Due DueAt(double nowMs, double slackMs = 0.3) const {
        if (pendingMid_ && midDue_ <= nowMs + slackMs) return Due::Mid;
        if (pendingReal_ && realDue_ <= nowMs + slackMs) return Due::Real;
        return Due::None;
    }
    // Earliest pending event, or a negative value when nothing is pending.
    double NextDueMs() const { return pendingMid_ ? midDue_ : pendingReal_ ? realDue_ : -1.0; }
    bool PendingMid() const { return pendingMid_; }
    bool PendingReal() const { return pendingReal_; }

    double IntervalMs() const { return interval_; }
    // Smooth: how long after arrival the midpoint is shown (0 in low latency).
    double MidpointDelayMs() const { return delay_; }
    // How long real frames wait after they arrive, in the current mode.
    double RealDelayMs() const {
        return (config_.mode == PacingMode::Smooth ? std::clamp(Percentile90() + config_.smoothMarginMs, 0.0,
                                                                Half() * config_.maxInferenceShare)
                                                   : 0.0) + Half();
    }
    std::uint64_t LateMidpoints() const { return late_; }
    std::uint64_t DroppedMidpoints() const { return droppedMid_; }

private:
    static constexpr int kSamples = 32;
    double Half() const { return interval_ * 0.5; }
    void AddSample(double ms) {
        sample_[next_] = ms;
        next_ = (next_ + 1) % kSamples;
        if (samples_ < kSamples) ++samples_;
    }
    double Percentile90() const {
        if (!samples_) return 0.0;
        double sorted[kSamples];
        std::copy(sample_, sample_ + samples_, sorted);
        std::sort(sorted, sorted + samples_);
        return sorted[std::min(samples_ - 1, static_cast<int>(0.9 * samples_))];
    }

    PacerConfig config_;
    bool pendingMid_ = false, pendingReal_ = false;
    double arrival_ = 0, interval_ = 1000.0 / 30.0, delay_ = 0, midDue_ = 0, realDue_ = 0, lastPresent_ = -1e9;
    double sample_[kSamples]{};
    int samples_ = 0, next_ = 0;
    std::uint64_t late_ = 0, droppedMid_ = 0;
};

} // namespace rife
