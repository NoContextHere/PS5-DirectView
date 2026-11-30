#pragma once
// The RIFE model DirectView uses when the user has not picked a file
// (RifeSettings::enginePath is empty). A file the user picked always wins.
//
// RifeStage calls this twice: when the stage is created, with the capture
// size unknown (0 x 0), so a missing default can switch the toggle off with
// a reason straight away; then on the first frame with the real capture
// size, which may pick another file (e.g. a flow-scale 0.5 export for 4K).
// The returned .onnx is loaded exactly like a user-picked one (sidecar
// checks included). Only compiled into RIFE-enabled builds.

#include <cstddef>
#include <filesystem>
#include <string>

struct RifeDefaultQuery {
    int computeMajor = 0, computeMinor = 0, smCount = 0;
    std::size_t totalVramBytes = 0;
    std::string gpuName;
    int captureWidth = 0, captureHeight = 0; // 0 when not known yet
};

// Returns the default .onnx for this GPU and capture, or an empty path with
// `why` set to a one-line reason the user can act on.
std::filesystem::path RifeDefaultModelPath(const RifeDefaultQuery& q, std::string& why);
