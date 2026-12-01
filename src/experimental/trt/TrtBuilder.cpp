#include "TrtBuilder.h"

#include "experimental/ModelCatalog.h" // modelcat::PathText

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

#include <chrono>
#include <fstream>
#include <iterator>
#include <mutex>

namespace dvtrt {

namespace {
std::vector<char> ReadAll(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::vector<char>(std::istreambuf_iterator<char>(in), {});
}
void WriteAll(const std::filesystem::path& path, const void* data, size_t size) {
    std::filesystem::create_directories(path.parent_path().empty() ? "." : path.parent_path());
    const auto tmp = std::filesystem::path(path).concat(".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw TrtError("Could not write " + modelcat::PathText(tmp));
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!out) throw TrtError("Could not write " + modelcat::PathText(tmp) + " (disk full?)");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) throw TrtError("Could not replace " + modelcat::PathText(path) + ": " + ec.message());
}
} // namespace

void BuildEngineFromOnnx(const BuildOptions& o, const std::function<void(const std::string&)>& progress) {
    // One build at a time per process: NIRE and RIFE building together would
    // double the builder's GPU memory on an 8 GB card and slow both down.
    static std::mutex buildMutex;
    std::unique_lock<std::mutex> buildLock(buildMutex, std::try_to_lock);
    if (!buildLock.owns_lock()) {
        if (progress) progress("Waiting for another TensorRT engine build to finish");
        LOG_INFO("trtbuild", "Waiting for another engine build to finish before building %s",
                 modelcat::PathText(o.engine).c_str());
        buildLock.lock();
    }
    const auto started = std::chrono::steady_clock::now();
    auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };
    auto say = [&](const std::string& s) {
        LOG_INFO("trtbuild", "[%.1f s] %s", elapsed(), s.c_str());
        if (progress) progress(s);
    };
    LOG_INFO("trtbuild", "Engine build requested: %s -> %s (workspace %zu MB, opt level %d)",
             modelcat::PathText(o.onnx).c_str(), modelcat::PathText(o.engine).c_str(), o.workspaceBytes >> 20,
             o.optimizationLevel);
    for (const auto& p : o.profiles)
        LOG_INFO("trtbuild", "  profile '%s' min %s opt %s max %s", p.input.c_str(), DimsToString(p.min).c_str(),
                 DimsToString(p.opt).c_str(), DimsToString(p.max).c_str());
    CudaCheck(cudaSetDevice(o.device), "cudaSetDevice");
    LogRuntimeOnce(o.device);
    const GpuInfo gpu = QueryGpu(o.device);
    if (!std::filesystem::exists(o.onnx)) throw TrtError("ONNX model not found: " + modelcat::PathText(o.onnx));

    GlobalLogger().ClearErrors();
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(GlobalLogger()));
    if (!builder) throw TrtError("Could not create the TensorRT builder.");
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, GlobalLogger()));

    const std::string onnxName = modelcat::PathText(o.onnx.filename());
    say("Parsing " + onnxName);
    // parseFromFile takes a narrow path, which on Windows only holds names in
    // the ANSI code page. A model path outside it (e.g. under a user name in
    // another script) is read here and parsed from memory instead.
    std::string narrowPath;
    try {
        narrowPath = o.onnx.string();
    } catch (const std::exception&) {
        narrowPath.clear();
    }
    bool parsed = false;
    if (!narrowPath.empty()) {
        parsed = parser->parseFromFile(narrowPath.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));
    } else {
        const std::vector<char> model = ReadAll(o.onnx);
        if (model.empty()) throw TrtError("Could not read " + modelcat::PathText(o.onnx));
        parsed = parser->parse(model.data(), model.size());
    }
    if (!parsed) {
        std::string why;
        for (int i = 0; i < parser->getNbErrors(); ++i) { why += parser->getError(i)->desc(); why += "\n"; }
        throw TrtError("TensorRT could not parse " + onnxName + ":\n" + why);
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, o.workspaceBytes);
    config->setBuilderOptimizationLevel(o.optimizationLevel);

    bool dynamic = false;
    for (int i = 0; i < network->getNbInputs(); ++i) {
        const auto d = network->getInput(i)->getDimensions();
        for (int k = 0; k < d.nbDims; ++k) dynamic |= d.d[k] < 0;
        LOG_INFO("trtbuild", "  ONNX input '%s' %s %s", network->getInput(i)->getName(),
                 DataTypeName(network->getInput(i)->getType()), DimsToString(d).c_str());
    }
    for (int i = 0; i < network->getNbOutputs(); ++i)
        LOG_INFO("trtbuild", "  ONNX output '%s' %s %s", network->getOutput(i)->getName(),
                 DataTypeName(network->getOutput(i)->getType()),
                 DimsToString(network->getOutput(i)->getDimensions()).c_str());
    if (dynamic) {
        if (o.profiles.empty())
            throw TrtError("The ONNX model has dynamic input sizes; pass a shape profile (min/opt/max).");
        auto* profile = builder->createOptimizationProfile();
        for (const auto& p : o.profiles) {
            using S = nvinfer1::OptProfileSelector;
            // An empty name means the network's first input, for models whose input
            // isn't called what our own exports call it ("input").
            const std::string name = p.input.empty() ? std::string(network->getInput(0)->getName()) : p.input;
            nvinfer1::ITensor* tensor = nullptr;
            for (int i = 0; i < network->getNbInputs() && !tensor; ++i)
                if (name == network->getInput(i)->getName()) tensor = network->getInput(i);
            if (!tensor) throw TrtError("The ONNX model has no input named '" + name + "'.");
            // Axes the model fixes itself (often the batch) keep the model's value.
            const nvinfer1::Dims fixed = tensor->getDimensions();
            auto fit = [&](nvinfer1::Dims d) {
                for (int k = 0; k < d.nbDims && k < fixed.nbDims; ++k) if (fixed.d[k] >= 0) d.d[k] = fixed.d[k];
                return d;
            };
            if (!profile->setDimensions(name.c_str(), S::kMIN, fit(p.min)) ||
                !profile->setDimensions(name.c_str(), S::kOPT, fit(p.opt)) ||
                !profile->setDimensions(name.c_str(), S::kMAX, fit(p.max)))
                throw TrtError("Invalid shape profile for input '" + name + "'.");
            LOG_INFO("trtbuild", "  profile applied to '%s': min %s opt %s max %s", name.c_str(),
                     DimsToString(fit(p.min)).c_str(), DimsToString(fit(p.opt)).c_str(), DimsToString(fit(p.max)).c_str());
        }
        config->addOptimizationProfile(profile);
    }

    // The timing cache makes rebuilds on the same GPU take seconds instead of minutes.
    const auto cachePath = o.timingCache.empty() ? std::filesystem::path(o.engine).concat(".timing.cache") : o.timingCache;
    const std::vector<char> cacheBlob = ReadAll(cachePath);
    LOG_INFO("trtbuild", "Timing cache %s: %s", modelcat::PathText(cachePath).c_str(),
             cacheBlob.empty() ? "none yet (first build is the slow one)" : "found, rebuild should be quick");
    std::unique_ptr<nvinfer1::ITimingCache> cache(config->createTimingCache(cacheBlob.data(), cacheBlob.size()));
    if (!cache || !config->setTimingCache(*cache, /*ignoreMismatch=*/false)) {
        // Damaged, or from another driver/GPU: start a fresh one, which replaces the file below.
        if (!cacheBlob.empty()) LOG_WARN("trtbuild", "Timing cache doesn't fit this GPU/driver; starting a new one");
        cache.reset(config->createTimingCache(nullptr, 0));
        if (cache) config->setTimingCache(*cache, /*ignoreMismatch=*/false);
    }

    say("Building TensorRT engine for " + gpu.name + " (this can take a few minutes the first time)");
    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan || plan->size() == 0) {
        const std::string why = GlobalLogger().LastError();
        const bool oom = why.find("memory") != std::string::npos || why.find("Memory") != std::string::npos;
        throw TrtError("TensorRT engine build failed. " + why, oom);
    }

    LOG_INFO("trtbuild", "Build finished in %.1f s, engine %zu MB", elapsed(), plan->size() >> 20);
    WriteAll(o.engine, plan->data(), plan->size());
    if (const auto* updated = config->getTimingCache()) {
        std::unique_ptr<nvinfer1::IHostMemory> blob(updated->serialize());
        if (blob) WriteAll(cachePath, blob->data(), blob->size());
    }

    EngineMeta meta;
    meta.trtMajor = NV_TENSORRT_MAJOR;
    meta.trtMinor = NV_TENSORRT_MINOR;
    meta.trtPatch = NV_TENSORRT_PATCH;
    meta.computeMajor = gpu.computeMajor;
    meta.computeMinor = gpu.computeMinor;
    meta.gpuName = gpu.name;
    meta.source = modelcat::PathText(o.onnx);
    WriteEngineMeta(o.engine, meta);
    say("Engine written: " + modelcat::PathText(o.engine.filename()));
}

} // namespace dvtrt
