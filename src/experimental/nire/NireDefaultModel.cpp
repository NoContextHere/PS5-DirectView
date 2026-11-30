// Default upscaler for this GPU, from the shipped models folder (or your own
// manifest in %LOCALAPPDATA%\PS5DirectView\models). The rules are data,
// models\manifest.json, built by tools/models/build_pack.py; docs/MODELS.md
// explains why each GPU class gets the model it does.
#include "NireDefaultModel.h"

#include "Log.h"
#include "experimental/ModelCatalog.h"

#include <cstdint>

std::filesystem::path NireDefaultModelPath(const NireDefaultQuery& q, std::string& why) {
    const modelcat::GpuDesc gpu{q.gpuName, q.computeMajor, q.computeMinor, q.smCount,
                                static_cast<std::uint64_t>(q.totalVramBytes)};
    std::string reason;
    auto path = modelcat::FindDefaultModel(modelcat::DefaultManifestDirs(), "upscaler", gpu, q.captureWidth,
                                           q.captureHeight, why, &reason);
    if (path.empty()) {
        why = "No default upscaler: " + why + ". Choose an .onnx or .engine file.";
        LOG_WARN("nire", "%s", why.c_str());
    } else {
        LOG_INFO("nire", "Default upscaler: %s -> %s", reason.c_str(), modelcat::PathText(path).c_str());
    }
    return path;
}
