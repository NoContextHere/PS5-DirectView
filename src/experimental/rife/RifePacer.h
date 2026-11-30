#pragma once
// Portable (no GPU, no OS) scheduling rules for RIFE 30 -> 60 frame generation.
// Unit-tested in tests/RifePacingTests.cpp.
//
// RIFE needs both real frames before it can make the frame between them, so
// the midpoint between N-1 and N can only be shown after N has arrived. To
// keep output evenly spaced, the real frame N is then shown half an input
// interval later. That half interval (~16.7 ms at 30 fps) is the unavoidable
// frame-pairing delay; inference time adds to the midpoint, not on top of it,
// as long as inference finishes inside the half interval.
//
// Latest-frame policy: nothing is ever queued. If frame N+1 arrives while
// N's real present is still pending, N is presented at once and N+1 is
// handled immediately, so a slow GPU drops generated frames rather than
// building latency.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rife {

// Which capture cadence the incoming frames follow.
enum class InputCadence {
    Unsupported,   // RIFE passes frames straight through (no generation)
    Native30,      // capture delivers ~30 fps: generate on arrival, timed present
    Doubled60,     // 60 Hz capture carrying 30 fps content (existing 30-in-60 mode)
};

inline InputCadence ClassifyCadence(double captureFps) {
    if (!std::isfinite(captureFps)) return InputCadence::Unsupported;
    if (captureFps >= 29.0 && captureFps <= 31.0) return InputCadence::Native30;
    if (captureFps >= 59.0 && captureFps <= 61.0) return InputCadence::Doubled60;
    return InputCadence::Unsupported;
}

struct PacerConfig {
    // Low-latency mode shows the real frame as soon as a minimum gap after the
    // midpoint has passed, instead of at the even half-interval slot. Lower
    // delay, less even pacing.
    bool lowLatency = false;
    double minGapMs = 4.0;          // never present two frames closer than this
    // A midpoint that is ready later than this share of the half interval
    // after its real frame arrived is dropped (the real frame is shown
    // instead), because showing it would push every following frame late.
    double maxInferenceShare = 0.9;
};

class RifePacer {
public:
    struct OnFrameResult {
        bool flushPendingReal = false; // present the previous real frame now, first
        bool interpolate = false;      // run RIFE(prev, cur) and present the midpoint
        bool presentRealNow = false;   // no midpoint: present cur immediately
    };

    explicit RifePacer(PacerConfig config = {}) : config_(config) {}
    void SetConfig(const PacerConfig& c) { config_ = c; }
    const PacerConfig& Config() const { return config_; }

    void Reset() {
        havePrev_ = false; pendingReal_ = false; lastArrival_ = -1.0;
        intervalMs_ = kDefaultInterval; lastPresent_ = -1e9;
    }

    // A real frame arrived (Native30 cadence). sceneCut: the caller's cheap
    // difference test said the two frames are unrelated.
    OnFrameResult OnFrame(double nowMs, std::uint64_t sequence, bool sceneCut) {
        OnFrameResult r;
        if (pendingReal_) { r.flushPendingReal = true; pendingReal_ = false; }
        const bool consecutive = havePrev_ && sequence == prevSequence_ + 1;
        if (lastArrival_ >= 0.0 && consecutive) {
            const double d = nowMs - lastArrival_;
            // Ignore gaps outside 20..50 ms (pauses, drops) for the estimate.
            if (d > 20.0 && d < 50.0) intervalMs_ += 0.1 * (d - intervalMs_);
        }
        lastArrival_ = nowMs;
        prevSequence_ = sequence;
        havePrev_ = true;
        if (!consecutive || sceneCut) { r.presentRealNow = true; ++skipped_; return r; }
        r.interpolate = true;
        return r;
    }

    // Midpoint finished at readyMs (after OnFrame said interpolate). Returns
    // false if it is too late to be useful: present the real frame instead.
    bool MidpointReady(double arrivalMs, double readyMs) {
        const double half = intervalMs_ * 0.5;
        if (readyMs - arrivalMs > half * config_.maxInferenceShare) { ++late_; return false; }
        return true;
    }

    // Called right after the midpoint was presented at presentedMs; returns
    // when the real frame should be presented.
    double ScheduleReal(double arrivalMs, double presentedMs) {
        pendingReal_ = true;
        lastPresent_ = presentedMs;
        const double earliest = presentedMs + config_.minGapMs;
        if (config_.lowLatency) return earliest;
        return std::max(earliest, arrivalMs + intervalMs_ * 0.5);
    }

    // The scheduled real present happened (timer fired).
    void RealPresented(double presentedMs) { pendingReal_ = false; lastPresent_ = presentedMs; }

    bool PendingReal() const { return pendingReal_; }
    double IntervalMs() const { return intervalMs_; }
    std::uint64_t SkippedPairs() const { return skipped_; }
    std::uint64_t LateMidpoints() const { return late_; }

private:
    static constexpr double kDefaultInterval = 1000.0 / 30.0;
    PacerConfig config_;
    bool havePrev_ = false, pendingReal_ = false;
    std::uint64_t prevSequence_ = 0, skipped_ = 0, late_ = 0;
    double lastArrival_ = -1.0, intervalMs_ = kDefaultInterval, lastPresent_ = -1e9;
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
    // Parity (0/1) of the frames that carry new game frames, or -1 when the
    // signal is not clearly 30-in-60 (static image, 60 fps game, or still
    // locking: then frames pass through untouched).
    int NewContentParity() const {
        if (count_ < 8) return -1;
        const int hi = ema_[1] > ema_[0] ? 1 : 0;
        const double h = ema_[hi], l = ema_[1 - hi];
        if (h < 0.3) return -1;            // nothing is moving
        if (h < 4.0 * l + 0.2) return -1;  // both parities change: real 60 fps
        return hi;
    }
private:
    double ema_[2]{};
    int count_ = 0;
};

// Fixed-size ring of timings with p50/p95/p99, for the Experimental tab.
// Not thread-safe; owned by the render thread.
class TimingStats {
public:
    static constexpr int kCapacity = 512;
    void Add(double ms) { values_[next_] = ms; next_ = (next_ + 1) % kCapacity; count_ = std::min(count_ + 1, kCapacity); }
    void Clear() { next_ = 0; count_ = 0; }
    int Count() const { return count_; }
    double Percentile(double p) const {
        if (!count_) return 0.0;
        double sorted[kCapacity];
        std::copy(values_, values_ + count_, sorted);
        std::sort(sorted, sorted + count_);
        const double rank = std::clamp(p, 0.0, 1.0) * (count_ - 1);
        const int lo = static_cast<int>(rank);
        const int hi = std::min(lo + 1, count_ - 1);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
    }
private:
    double values_[kCapacity]{};
    int next_ = 0, count_ = 0;
};

} // namespace rife
