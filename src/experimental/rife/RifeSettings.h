#pragma once

// RIFE frame generation user settings. Rendered by the Experimental tab
// (Ui::DrawExperimentalTab) and persisted in main.cpp under
// HKCU\Software\PS5DirectView, values named Rife* (syncAudio: RifeSyncAudio). `enabled` is deliberately
// not persisted: experimental stages start switched off on every launch.
// RIFE and the built-in 30-in-60 shader interpolation are mutually exclusive.
//
// Precision and flow scale are not settings: they are baked into the .onnx
// export (TensorRT 11 networks are strongly typed) and read from its sidecar.

#include "../ExperimentalStage.h"

#include <algorithm>

struct RifeSettings {
    bool enabled = false;
    StageStringT enginePath;      // RIFE .onnx; empty = the default model for this GPU, if one ships
    int backend = 0;              // 0 TensorRT, 1 ONNX Runtime CUDA EP
    int multiplier = 2;           // generated frames per real frame + 1 (only 2x so far)
    int pacing = 0;               // 0 Smooth (even frame spacing), 1 Low latency
    bool sceneChangeFallback = true;
    bool protectStatic = true;    // keep still HUD/text pixels from the real frames
    bool showTimings = true;
    bool syncAudio = false;       // delay the audio passthrough by the real-frame hold (AudioSync.h)

    void Clamp() {
        backend = std::clamp(backend, 0, 1);
        multiplier = std::clamp(multiplier, 2, 4);
        pacing = std::clamp(pacing, 0, 1);
    }
};
