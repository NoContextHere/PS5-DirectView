#pragma once

// NIRE (Neural Image Reconstruction Engine) user settings. Rendered by the
// Experimental tab (Ui::DrawExperimentalTab) and persisted in main.cpp under
// HKCU\Software\PS5DirectView, values named Nire*. `enabled` is deliberately
// not persisted: experimental stages start switched off on every launch.

#include "../ExperimentalStage.h"

#include <algorithm>

struct NireSettings {
    bool enabled = false;
    StageStringT enginePath;   // TensorRT engine (.engine/.plan) or ONNX model
    int precision = 0;         // 0 FP16, 1 FP32, 2 INT8
    int tileMode = 0;          // 0 off (full frame), 1 auto, 2 on
    int tileSize = 512;        // px, multiple of 64
    int tileOverlap = 32;      // px
    bool temporal = false;     // NIRE-T1 (one previous frame), needs a T1 model
    bool showTimings = true;   // stage timings in the performance overlay

    void Clamp() {
        precision = std::clamp(precision, 0, 2);
        tileMode = std::clamp(tileMode, 0, 2);
        tileSize = std::clamp((tileSize + 32) / 64 * 64, 128, 1024);
        tileOverlap = std::clamp(tileOverlap, 0, 128);
    }
};
