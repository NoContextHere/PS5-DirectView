#pragma once
// Portable (no GPU, no OS) detection of 30 fps game content inside a
// 50/60/100/120 Hz capture signal. Shared by both frame generators:
//  * the built-in shader interpolator (FrameGeneration.h, Renderer.cpp)
//  * RIFE (src/experimental/rife/RifePacer.h, RifeStage.cpp)
// Unit-tested in tests/FrameGenerationTests.cpp and tests/RifePacingTests.cpp.
//
// A 60 Hz capture of a 30 fps game carries each game frame twice. Instead of
// guessing which capture frame is the new one and which is the repeat (a
// fixed guess can land on the repeat, which costs a capture frame of delay,
// and drifts after a hitch), measure which capture parity brings new content.
//
// The measurement is the mean luma change (0..255) from the previous capture
// frame, taken on an 8x8-pixel grid (one sample per 8x8 block, BT.709 luma
// (54 R + 183 G + 19 B) >> 8 on 8-bit values). The renderer measures it in a
// D3D11 shader (PSPhaseDiff) on the capture frame, before any upscaling, for
// the built-in interpolator and for RIFE (IFrameGenStage::OnPhaseMeasurement).
// RIFE's CUDA scene-cut check (RifeSceneDiff) uses the same grid and formula.

#include <cstdint>

enum class FramePhaseState {
    Locking,  // not enough frames measured yet
    Static,   // nothing is moving
    FullRate, // every capture frame brings a new picture (60 fps game in 60 Hz)
    HalfRate, // every other capture frame is new (30 fps game in 60 Hz)
};

inline const char* FramePhaseName(FramePhaseState s) {
    switch (s) {
    case FramePhaseState::Locking: return "measuring";
    case FramePhaseState::Static: return "static picture";
    case FramePhaseState::FullRate: return "every capture frame is new (60 fps game)";
    case FramePhaseState::HalfRate: return "every other capture frame is new (30 fps game)";
    }
    return "?";
}

class FramePhaseDetector {
public:
    void Reset() { ema_[0] = ema_[1] = 0; count_ = 0; }
    // meanDiff: mean luma change from capture frame sequence - 1 to sequence.
    // Skip the call when sequence - 1 was not seen (a capture gap).
    void Add(std::uint64_t sequence, double meanDiff) {
        double& e = ema_[sequence & 1];
        e += 0.25 * (meanDiff - e);
        if (count_ < 1000) ++count_;
    }
    FramePhaseState State() const {
        if (count_ < 8) return FramePhaseState::Locking;
        const double h = ema_[HighParity()], l = ema_[1 - HighParity()];
        if (h < 0.3) return FramePhaseState::Static;
        if (h < 4.0 * l + 0.2) return FramePhaseState::FullRate; // both parities change
        return FramePhaseState::HalfRate;
    }
    // Parity (0/1) of the frames that carry new game frames, or -1 unless
    // the signal is clearly half-rate (30 fps game in 60 Hz).
    int NewContentParity() const { return State() == FramePhaseState::HalfRate ? HighParity() : -1; }

private:
    int HighParity() const { return ema_[1] > ema_[0] ? 1 : 0; }
    double ema_[2]{};
    int count_ = 0;
};
