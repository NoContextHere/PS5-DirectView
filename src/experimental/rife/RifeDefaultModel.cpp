// Default frame-generation model for this GPU and frame size, from the shipped
// models folder (or your own manifest in %LOCALAPPDATA%\PS5DirectView\models).
// The rules are data, models\manifest.json, built by
// tools/models/build_pack.py; docs/MODELS.md explains why each GPU class gets
// the model it does.
#include "RifeDefaultModel.h"

#include "Log.h"
#include "experimental/ModelCatalog.h"

#include <cstdint>

std::filesystem::path RifeDefaultModelPath(const RifeDefaultQuery& q, std::string& why) {
    const modelcat::GpuDesc gpu{q.gpuName, q.computeMajor, q.computeMinor, q.smCount,
                                static_cast<std::uint64_t>(q.totalVramBytes)};
    std::string reason;
    auto path = modelcat::FindDefaultModel(modelcat::DefaultManifestDirs(), "framegen", gpu, q.captureWidth,
                                           q.captureHeight, why, &reason);
    if (path.empty()) {
        why = "No default RIFE model: " + why + ". Choose a RIFE .onnx file.";
        LOG_WARN("rife", "%s", why.c_str());
    } else {
        LOG_INFO("rife", "Default RIFE model: %s -> %s", reason.c_str(), modelcat::PathText(path).c_str());
    }
    return path;
}
