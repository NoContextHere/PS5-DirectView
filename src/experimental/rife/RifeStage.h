#pragma once

// Factory the app calls to create RIFE frame generation. With
// DIRECTVIEW_ENABLE_RIFE=OFF (the default) RifeStub.cpp provides these and
// reports the backend as unavailable. The real backend replaces that file.

#include "RifeSettings.h"

#ifdef _WIN32
#include <memory>

class IRifeStage : public IFrameGenStage {
public:
    // Apply changed options. Return false when the change needs a new engine;
    // the app then destroys this stage and calls CreateRifeStage() again.
    virtual bool Configure(const RifeSettings& settings) = 0;
};

// True when this build contains the RIFE backend.
bool RifeBackendAvailable();

// True when the optional ONNX Runtime CUDA backend is compiled in as well
// (-DONNXRUNTIME_ROOT). Without it the Experimental tab only offers TensorRT.
bool RifeOrtBackendAvailable();

// Creates the stage on the renderer's D3D11 device. Returns nullptr and sets
// `error` to a one-line reason when it can't.
std::unique_ptr<IRifeStage> CreateRifeStage(ID3D11Device* device, const RifeSettings& settings,
                                            std::wstring& error);
#endif
