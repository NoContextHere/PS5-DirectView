#pragma once

// NIRE (Neural Image Reconstruction Engine) user settings. Rendered by the
// Experimental tab (Ui::DrawExperimentalTab) and persisted in main.cpp under
// HKCU\Software\PS5DirectView, values named Nire*. `enabled` is deliberately
// not persisted: experimental stages start switched off on every launch.

#include "../ExperimentalStage.h"

#include <algorithm>

struct NireSettings {
    bool enabled = false;
    StageStringT enginePath;   // TensorRT engine (.engine/.plan) or ONNX model; empty = default for this GPU
    int outputSize = 1;        // 0 model's native size, 1 fit within 3840x2160 (resampled when bigger)
    int tileMode = 0;          // 0 off (full frame), 1 auto, 2 on
    int tileSize = 512;        // px, multiple of 64
    int tileOverlap = 32;      // px
    bool temporal = false;     // NIRE-T1 (one previous frame), needs a T1 model
    bool showTimings = true;   // stage timings in the performance overlay

    void Clamp() {
        outputSize = std::clamp(outputSize, 0, 1);
        tileMode = std::clamp(tileMode, 0, 2);
        tileSize = std::clamp((tileSize + 32) / 64 * 64, 128, 1024);
        tileOverlap = std::clamp(tileOverlap, 0, 128);
    }
};

// The box "fit within 4K" resamples into.
constexpr int kNireFitWidth = 3840;
constexpr int kNireFitHeight = 2160;
