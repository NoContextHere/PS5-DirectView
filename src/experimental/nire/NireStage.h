#pragma once

// Factory the app calls to create the NIRE upscaler. With
// DIRECTVIEW_ENABLE_NIRE=OFF (the default) NireStub.cpp provides these and
// reports the backend as unavailable. The real backend replaces that file.

#include "NireSettings.h"

#ifdef _WIN32
#include <memory>

class INireStage : public IUpscaleStage {
public:
    // Apply changed options. Return false when the change needs a new engine;
    // the app then destroys this stage and calls CreateNireStage() again.
    virtual bool Configure(const NireSettings& settings) = 0;
};

// True when this build contains the NIRE backend.
bool NireBackendAvailable();

// Creates the stage on the renderer's D3D11 device. Returns nullptr and sets
// `error` to a one-line reason when it can't (no NVIDIA GPU, engine missing,
// incompatible engine, ...).
std::unique_ptr<INireStage> CreateNireStage(ID3D11Device* device, const NireSettings& settings,
                                            std::wstring& error);
#endif
