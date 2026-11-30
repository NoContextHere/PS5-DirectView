#include "TrtBuilder.h"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>

#include <fstream>
#include <iterator>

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
        if (!out) throw TrtError("Could not write " + tmp.string());
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!out) throw TrtError("Could not write " + tmp.string() + " (disk full?)");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) throw TrtError("Could not replace " + path.string() + ": " + ec.message());
}
} // namespace

void BuildEngineFromOnnx(const BuildOptions& o, const std::function<void(const std::string&)>& progress) {
    auto say = [&](const std::string& s) { if (progress) progress(s); };
    CudaCheck(cudaSetDevice(o.device), "cudaSetDevice");
    const GpuInfo gpu = QueryGpu(o.device);
    if (!std::filesystem::exists(o.onnx)) throw TrtError("ONNX model not found: " + o.onnx.string());

    GlobalLogger().ClearErrors();
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(GlobalLogger()));
    if (!builder) throw TrtError("Could not create the TensorRT builder.");
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, GlobalLogger()));

    say("Parsing " + o.onnx.filename().string());
    if (!parser->parseFromFile(o.onnx.string().c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::string why;
        for (int i = 0; i < parser->getNbErrors(); ++i) { why += parser->getError(i)->desc(); why += "\n"; }
        throw TrtError("TensorRT could not parse " + o.onnx.filename().string() + ":\n" + why);
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, o.workspaceBytes);
    config->setBuilderOptimizationLevel(o.optimizationLevel);

    bool dynamic = false;
    for (int i = 0; i < network->getNbInputs(); ++i) {
        const auto d = network->getInput(i)->getDimensions();
        for (int k = 0; k < d.nbDims; ++k) dynamic |= d.d[k] < 0;
    }
    if (dynamic) {
        if (o.profiles.empty())
            throw TrtError("The ONNX model has dynamic input sizes; pass a shape profile (min/opt/max).");
        auto* profile = builder->createOptimizationProfile();
        for (const auto& p : o.profiles) {
            using S = nvinfer1::OptProfileSelector;
            if (!profile->setDimensions(p.input.c_str(), S::kMIN, p.min) ||
                !profile->setDimensions(p.input.c_str(), S::kOPT, p.opt) ||
                !profile->setDimensions(p.input.c_str(), S::kMAX, p.max))
                throw TrtError("Invalid shape profile for input '" + p.input + "'.");
        }
        config->addOptimizationProfile(profile);
    }

    // The timing cache makes rebuilds on the same GPU take seconds instead of minutes.
    const auto cachePath = o.timingCache.empty() ? std::filesystem::path(o.engine).concat(".timing.cache") : o.timingCache;
    const std::vector<char> cacheBlob = ReadAll(cachePath);
    std::unique_ptr<nvinfer1::ITimingCache> cache(config->createTimingCache(cacheBlob.data(), cacheBlob.size()));
    if (cache) config->setTimingCache(*cache, /*ignoreMismatch=*/false);

    say("Building TensorRT engine for " + gpu.name + " (this can take a few minutes the first time)");
    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan || plan->size() == 0) {
        const std::string why = GlobalLogger().LastError();
        const bool oom = why.find("memory") != std::string::npos || why.find("Memory") != std::string::npos;
        throw TrtError("TensorRT engine build failed. " + why, oom);
    }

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
    meta.source = o.onnx.string();
    WriteEngineMeta(o.engine, meta);
    say("Engine written: " + o.engine.filename().string());
}

} // namespace dvtrt
