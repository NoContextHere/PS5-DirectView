#include "NireEngineCache.h"

#include "NireModelInfo.h"

#include "../trt/TrtBuilder.h"

#include <NvInferVersion.h>

#include <cstdint>

namespace fs = std::filesystem;

namespace nire {

namespace {
std::string PathUtf8(const fs::path& p) { return dvlog::Utf8(p.wstring()); }
} // namespace

fs::path EngineDirectory(const fs::path& model) {
    const fs::path data = dvlog::DataDirectory();
    return data.empty() ? model.parent_path() : data / L"nire" / L"engines";
}

fs::path CachedEnginePath(const fs::path& model, const dvtrt::GpuInfo& gpu, int inputW, int inputH) {
    EngineCacheKey k;
    k.modelStem = PathUtf8(model.stem());
    k.modelPath = PathUtf8(model);
    std::error_code ec;
    k.modelBytes = static_cast<std::uint64_t>(fs::file_size(model, ec));
    const auto written = fs::last_write_time(model, ec);
    if (!ec) k.modelWriteTime = static_cast<std::int64_t>(written.time_since_epoch().count());
    k.gpuName = gpu.name;
    k.computeMajor = gpu.computeMajor;
    k.computeMinor = gpu.computeMinor;
    k.trtMajor = NV_TENSORRT_MAJOR;
    k.trtMinor = NV_TENSORRT_MINOR;
    k.minW = k.optW = k.maxW = inputW;
    k.minH = k.optH = k.maxH = inputH;
    return EngineDirectory(model) / dvlog::Wide(EngineCacheName(k));
}

fs::path TimingCachePath(const fs::path& model, const dvtrt::GpuInfo& gpu) {
    return EngineDirectory(model) /
           dvlog::Wide(SafeFilePart(gpu.name, 32) + ".sm" + std::to_string(gpu.computeMajor) +
                 std::to_string(gpu.computeMinor) + ".trt" + std::to_string(NV_TENSORRT_MAJOR) + "." +
                 std::to_string(NV_TENSORRT_MINOR) + ".timing.cache");
}

bool EngineUsable(const fs::path& engine, const dvtrt::GpuInfo& gpu) {
    std::error_code ec;
    if (!fs::exists(engine, ec)) return false;
    dvtrt::EngineMeta meta;
    return dvtrt::ReadEngineMeta(engine, meta) && dvtrt::CheckEngineCompatible(meta, gpu).empty();
}

void BuildEngine(const fs::path& onnx, const fs::path& engine, const fs::path& timingCache, int device, int inputW,
                 int inputH, const std::function<void(const std::string&)>& progress) {
    dvtrt::BuildOptions o;
    o.onnx = onnx;
    o.engine = engine;
    o.timingCache = timingCache;
    o.device = device;
    // Exact shape (min = opt = max): the fastest kernels for this size and the
    // least activation memory. Another capture size simply gets its own engine.
    const nvinfer1::Dims4 dims{1, 3, inputH, inputW};
    o.profiles.push_back({"", dims, dims, dims}); // "" = the model's first input, whatever its name
    dvtrt::BuildEngineFromOnnx(o, progress);
}

} // namespace nire
