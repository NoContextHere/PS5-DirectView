#pragma once

// RIFE frame generation user settings. Rendered by the Experimental tab
// (Ui::DrawExperimentalTab) and persisted in main.cpp under
// HKCU\Software\PS5DirectView, values named Rife*. `enabled` is deliberately
// not persisted: experimental stages start switched off on every launch.
// RIFE and the built-in 30-in-60 shader interpolation are mutually exclusive.

#include "../ExperimentalStage.h"

#include <algorithm>

struct RifeSettings {
    bool enabled = false;
    StageStringT enginePath;      // TensorRT engine or ONNX model
    int backend = 0;              // 0 TensorRT, 1 ONNX Runtime CUDA EP
    int precision = 0;            // 0 FP16, 1 FP32
    int multiplier = 2;           // generated frames per real frame + 1
    float flowScale = 1.0f;       // 1.0 quality, 0.5 speed
    bool sceneChangeFallback = true;
    bool showTimings = true;

    void Clamp() {
        backend = std::clamp(backend, 0, 1);
        precision = std::clamp(precision, 0, 1);
        multiplier = std::clamp(multiplier, 2, 4);
        flowScale = flowScale < 0.75f ? 0.5f : 1.0f;
    }
};
