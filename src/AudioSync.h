#pragma once
// Portable (no OS, no audio API) pieces of the audio passthrough that keep
// sound in step with delayed video. Unit-tested in tests/AudioSyncTests.cpp.
//
// Frame generation holds every real frame back (RIFE: half an input interval,
// 16.7 ms at 30 fps, plus the RIFE time with Smooth pacing). Without help the
// sound then arrives that much before the picture. "Delay audio to match
// frame generation" holds the same amount of audio back:
//
//  * AudioDelayLine is the passthrough's queue of captured samples. On top of
//    the usual jitter cushion it keeps `Hold()` frames back, never handing
//    them to the output. Changing the hold splices the stream once with short
//    fades (silence inserted when it grows, audio cut when it shrinks), so a
//    change is a brief dip instead of a click or a hard skip.
//  * AudioSyncFollower decides, on the UI thread, which delay to ask for. It
//    rises at once, but only falls after the lower value has held for a few
//    seconds, so short pass-through moments (a still scene, a late frame) and
//    the small drift of the RIFE time don't keep moving the audio.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace audiosync {

// Longest audio delay the passthrough will add (a 24 fps capture with Smooth
// pacing holds frames at most ~38 ms; the rest is headroom).
constexpr double kMaxDelayMs = 100.0;

class AudioDelayLine {
public:
    // channels: interleaved input layout. fadeFrames: length of each splice fade.
    void Configure(unsigned channels, std::size_t fadeFrames) {
        ch_ = std::max(1u, channels);
        fade_ = fadeFrames;
        Clear();
    }
    // Forget all audio and the applied hold (stream restart). The requested
    // delay is kept and applied again by the next Update().
    void Clear() {
        ring_.clear();
        read_ = 0;
        hold_ = 0;
        consumed_ = 0;
        fadeInAt_ = kNoFade;
    }

    unsigned Channels() const { return ch_; }
    // Frames waiting, the held-back ones included.
    std::size_t Queued() const { return ring_.size() / ch_ - read_; }
    // Frames that may go to the output now (the queue minus the hold).
    std::size_t Available() const { return Queued() > hold_ ? Queued() - hold_ : 0; }
    // Frames currently held back for video sync.
    std::size_t Hold() const { return hold_; }
    std::size_t WantedHold() const { return wanted_; }

    void Append(const float* data, std::size_t frames) {
        ring_.insert(ring_.end(), data, data + frames * ch_);
    }
    void AppendSilence(std::size_t frames) { ring_.resize(ring_.size() + frames * ch_, 0.0f); }

    // Ask for a new hold; Update() applies it.
    void SetWantedHold(std::size_t frames) { wanted_ = frames; }

    // Applies a pending hold change. Growing is always possible: silence goes
    // in right after a short fade-out of the queued audio. Shrinking cuts
    // queued audio and waits until a little more than the cut is queued, so
    // the fade-out has samples to work on. outputIdle: nothing is playing
    // (start-up or an underrun), so splice without waiting for fade room.
    // Returns true when the hold changed.
    bool Update(bool outputIdle = false) {
        if (wanted_ == hold_) return false;
        const std::size_t queued = Queued();
        if (wanted_ > hold_) {
            const std::size_t grow = wanted_ - hold_;
            const std::size_t fo = std::min(fade_, queued);
            FadeOut(read_, fo);
            const std::size_t at = (read_ + fo) * ch_;
            ring_.insert(ring_.begin() + static_cast<std::ptrdiff_t>(at), grow * ch_, 0.0f);
            fadeInAt_ = consumed_ + fo + grow;
            hold_ = wanted_;
            return true;
        }
        const std::size_t cut = hold_ - wanted_;
        if (queued <= cut && !outputIdle) return false; // nothing left to fade out yet
        const std::size_t drop = std::min(cut, queued);
        const std::size_t fo = std::min(fade_, queued - drop);
        FadeOut(read_, fo);
        const std::size_t at = (read_ + fo) * ch_;
        ring_.erase(ring_.begin() + static_cast<std::ptrdiff_t>(at),
                    ring_.begin() + static_cast<std::ptrdiff_t>(at + drop * ch_));
        fadeInAt_ = consumed_ + fo;
        hold_ = wanted_;
        return true;
    }

    // Drops `frames` from the front (latency ceiling). The audio after the
    // jump fades in.
    void Skip(std::size_t frames) {
        frames = std::min(frames, Queued());
        read_ += frames;
        consumed_ += frames;
        fadeInAt_ = consumed_;
    }

    // Writes `frames` (at most Available()) to `out` with `outChannels`
    // channels and consumes them. Stereo into 5.1/7.1 keeps front L/R and
    // silences the rest; mono fills every channel. gain scales everything.
    void Read(float* out, std::size_t frames, unsigned outChannels, float gain) {
        frames = std::min(frames, Available());
        const float* in = ring_.data() + read_ * ch_;
        const bool fading = fadeInAt_ != kNoFade && fadeInAt_ + fade_ > consumed_;
        if (outChannels == ch_ && gain == 1.0f && !fading) {
            std::memcpy(out, in, frames * ch_ * sizeof(float));
        } else {
            for (std::size_t f = 0; f < frames; ++f) {
                const float g = gain * (fading ? FadeInGain(consumed_ + f) : 1.0f);
                for (unsigned c = 0; c < outChannels; ++c)
                    out[f * outChannels + c] =
                        g * (ch_ == 1 ? in[f] : c < ch_ ? in[f * ch_ + c] : 0.0f);
            }
        }
        read_ += frames;
        consumed_ += frames;
        if (fadeInAt_ != kNoFade && consumed_ >= fadeInAt_ + fade_) fadeInAt_ = kNoFade;
    }

    // Peak of the newest `frames` appended (for the level meter).
    float PeakOfLast(std::size_t frames) const {
        float peak = 0.0f;
        const std::size_t n = std::min(frames * ch_, ring_.size());
        for (std::size_t k = ring_.size() - n; k < ring_.size(); ++k) peak = std::max(peak, std::fabs(ring_[k]));
        return peak;
    }

    // Moves the unread audio to the front once enough has been read.
    void Compact(std::size_t afterFrames) {
        if (read_ <= afterFrames) return;
        ring_.erase(ring_.begin(), ring_.begin() + static_cast<std::ptrdiff_t>(read_ * ch_));
        read_ = 0;
    }

private:
    static constexpr std::uint64_t kNoFade = ~std::uint64_t{0};

    // Linear ramp over the fade length, from ~0 at fadeInAt_ to 1. Frames
    // before it (the faded-out audio and the inserted silence) play as they are.
    float FadeInGain(std::uint64_t frame) const {
        if (frame < fadeInAt_) return 1.0f;
        const std::uint64_t k = frame - fadeInAt_;
        return k >= fade_ ? 1.0f : static_cast<float>(k + 1) / static_cast<float>(fade_ + 1);
    }
    // Ramps `frames` queued frames starting at ring frame `from` down to ~0.
    void FadeOut(std::size_t from, std::size_t frames) {
        for (std::size_t f = 0; f < frames; ++f) {
            const float g = static_cast<float>(frames - f) / static_cast<float>(frames + 1);
            float* p = ring_.data() + (from + f) * ch_;
            for (unsigned c = 0; c < ch_; ++c) p[c] *= g;
        }
    }

    std::vector<float> ring_; // interleaved, input channel layout
    std::size_t read_ = 0;    // frames consumed from the front of ring_
    std::size_t hold_ = 0, wanted_ = 0;
    std::size_t fade_ = 0;
    unsigned ch_ = 2;
    std::uint64_t consumed_ = 0;        // frames read or skipped since Clear(), stream position
    std::uint64_t fadeInAt_ = kNoFade;  // stream position where a fade-in starts
};

// Turns the video delay reported by frame generation into the audio delay to
// apply. Rises right away; falls only after the lower value has held for
// fallHoldMs; ignores changes smaller than deadbandMs. Off or no frame
// generation is applied at once with Reset().
class AudioSyncFollower {
public:
    explicit AudioSyncFollower(double deadbandMs = 2.0, double fallHoldMs = 4000.0)
        : deadband_(deadbandMs), fallHold_(fallHoldMs) {}

    void Reset() { applied_ = 0.0; lowSince_ = -1.0; }
    double Applied() const { return applied_; }

    // videoDelayMs: how long real frames are held right now (0 = passing through).
    double Update(double nowMs, double videoDelayMs) {
        double wanted = std::isfinite(videoDelayMs) ? std::clamp(videoDelayMs, 0.0, kMaxDelayMs) : 0.0;
        wanted = std::round(wanted * 2.0) / 2.0; // 0.5 ms steps
        if (wanted > applied_ + deadband_) {
            applied_ = wanted;
            lowSince_ = -1.0;
        } else if (wanted < applied_ - deadband_ || (wanted == 0.0 && applied_ > 0.0)) {
            if (lowSince_ < 0) lowSince_ = nowMs;
            if (nowMs - lowSince_ >= fallHold_) {
                applied_ = wanted;
                lowSince_ = -1.0;
            }
        } else {
            lowSince_ = -1.0; // back within the deadband
        }
        return applied_;
    }

private:
    double deadband_, fallHold_;
    double applied_ = 0.0, lowSince_ = -1.0;
};

// Milliseconds to whole frames at `rate` Hz.
inline std::size_t MsToFrames(double ms, double rate) {
    if (!(ms > 0.0) || !(rate > 0.0)) return 0;
    return static_cast<std::size_t>(std::llround(ms * rate / 1000.0));
}

} // namespace audiosync
