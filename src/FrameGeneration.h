#pragma once
#include "FramePhase.h"

#include <cmath>
#include <cstdint>

// Scheduling for the built-in shader interpolator: 30 fps game content inside
// a 59.94/60 Hz capture stream. Portable; unit-tested in
// tests/FrameGenerationTests.cpp.
//
// Every capture frame is converted and compared with the one before it
// (D3DRenderer measures the mean luma change on the GPU and feeds it back
// through AddMeasurement). FramePhaseDetector, the same detector RIFE uses,
// turns those measurements into "which capture frames carry new game frames".
// Only while the signal is clearly 30-in-60 does a new game frame get a
// generated midpoint in front of it:
//
//   capture tick   t-1         t              t+1
//   capture frame  repeat of A new frame B    repeat of B
//   presented      A           midpoint(A,B)  B
//
// A 60 fps game, a still picture, or the first few frames while the detector
// locks are passed through untouched, so 60 fps content (game or HUD) is no
// longer cut to 30. A wrong guess costs nothing visible: a midpoint between a
// frame and its own repeat is that frame.
class FrameGenerationCadence {
public:
    struct Plan {
        bool active = false;   // enabled and a 59-61 fps capture: measure this frame
        bool compare = false;  // the previous capture frame (sequence - 1) is still held: measure the change
        bool midpoint = false; // this frame is a new game frame: show midpoint(previous, this) now
    };

    void Reset() { phase_.Reset(); held_ = false; heldSequence_ = 0; }

    // Only a 59.94/60 fps capture can carry a 30 fps game as 30-in-60; other
    // capture modes pass through untouched.
    static bool SupportsRate(double captureFps) {
        return std::isfinite(captureFps) && captureFps >= 59.0 && captureFps <= 61.0;
    }

    // Call before converting capture frame `sequence`.
    Plan Next(bool enabled, double captureFps, std::uint64_t sequence) {
        Plan p;
        if (!enabled || !SupportsRate(captureFps)) {
            Reset();
            return p;
        }
        if (held_ && sequence <= heldSequence_) phase_.Reset(); // source restart: parities mean nothing now
        p.active = true;
        p.compare = held_ && sequence == heldSequence_ + 1;
        const int parity = phase_.NewContentParity();
        p.midpoint = p.compare && parity >= 0 && static_cast<int>(sequence & 1) == parity;
        return p;
    }

    // The frame's picture is now the converted image (call after a successful
    // convert). A frame that failed to upload is simply not reported, so the
    // next one is not compared across the gap.
    void Converted(std::uint64_t sequence) { held_ = true; heldSequence_ = sequence; }

    // Mean luma change (0..255, see FramePhase.h) from sequence - 1 to
    // sequence. May arrive a few frames late (asynchronous GPU readback).
    void AddMeasurement(std::uint64_t sequence, double meanDiff) {
        if (std::isfinite(meanDiff) && meanDiff >= 0) phase_.Add(sequence, meanDiff);
    }

    FramePhaseState Phase() const { return phase_.State(); }
    int NewContentParity() const { return phase_.NewContentParity(); }

private:
    FramePhaseDetector phase_;
    std::uint64_t heldSequence_ = 0;
    bool held_ = false;
};
