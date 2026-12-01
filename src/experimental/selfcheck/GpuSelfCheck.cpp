// PS5DirectView-SelfCheck.exe: one command that checks NIRE and RIFE on this PC.
//
// For the default models DirectView picks for this GPU (models\manifest.json,
// docs/MODELS.md) it
//   1. builds the TensorRT engines, into the same cache files DirectView uses,
//      so DirectView's own first start afterwards needs no build,
//   2. runs each engine once on a synthetic picture and checks the output,
//   3. times a few hundred runs (GPU time, one frame at a time, like DirectView),
//   4. writes a plain-text report to %LOCALAPPDATA%\PS5DirectView\selfcheck,
//      and opens its folder, so the file can be sent back.
//
// No capture card, PS5 or window is needed. docs/GPU-SELF-CHECK.md has the
// details. Built with -DDIRECTVIEW_ENABLE_NIRE=ON -DDIRECTVIEW_ENABLE_RIFE=ON.

#include "experimental/selfcheck/SelfCheckReport.h"

#include "experimental/ModelCatalog.h"
#include "experimental/nire/NireEngineCache.h"
#include "experimental/nire/NireModelInfo.h"
#include "experimental/rife/RifeBackend.h"
#include "experimental/rife/RifeModelInfo.h"

#include "D3D11CudaInterop.h"
#include "TrtEngine.h"

#include "Log.h"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>

#include <windows.h>
#include <d3d11.h>
#include <shellapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef PS5DV_VERSION
#define PS5DV_VERSION "dev"
#endif

namespace fs = std::filesystem;
using Microsoft::WRL::ComPtr;

namespace {

using Clock = std::chrono::steady_clock;

// ------------------------------------------------------------------ options

struct Options {
    int iterations = 300;
    int warmup = 30;
    bool rebuild = false;
    bool allModels = false;
    int allW = 1920, allH = 1080;
    int device = -1; // -1 = the GPU driving the main display
    bool pause = true;
    bool open = true;
    bool cudaGraph = true;
};

const char* kUsage =
    "PS5DirectView-SelfCheck.exe [options]\n"
    "\n"
    "Builds the TensorRT engines for this GPU's default NIRE and RIFE models, checks\n"
    "and times them, and writes a report to %LOCALAPPDATA%\\PS5DirectView\\selfcheck.\n"
    "Engines go into DirectView's own cache, so DirectView starts faster afterwards.\n"
    "\n"
    "  --iterations N   timed runs per test (default 300)\n"
    "  --warmup N       untimed runs first (default 30)\n"
    "  --rebuild        build every engine again even if DirectView has it cached\n"
    "  --all-models     also test every extra model in models\\ (takes much longer)\n"
    "  --size WxH       frame size for --all-models (default 1920x1080)\n"
    "  --device N       CUDA device number (default: the GPU driving the main display)\n"
    "  --no-pause       don't wait for Enter at the end\n"
    "  --no-open        don't open the report folder at the end\n"
    "  --no-cuda-graph  launch inference with plain enqueueV3, like DIRECTVIEW_TRT_CUDA_GRAPH=0\n";

std::string Narrow(const std::wstring& w) { return dvlog::Utf8(w); }

bool ParseInt(const std::wstring& s, int lo, int hi, int& out) {
    if (s.empty() || s.size() > 7) return false;
    for (wchar_t c : s)
        if (c < L'0' || c > L'9') return false;
    out = std::stoi(s);
    return out >= lo && out <= hi;
}

// Returns false (and prints why) on a bad command line.
bool ParseArgs(int argc, wchar_t** argv, Options& o, bool& help) {
    help = false;
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        auto next = [&](std::wstring& v) {
            if (i + 1 >= argc) return false;
            v = argv[++i];
            return true;
        };
        std::wstring v;
        if (a == L"--help" || a == L"-h" || a == L"/?") help = true;
        else if (a == L"--rebuild") o.rebuild = true;
        else if (a == L"--all-models") o.allModels = true;
        else if (a == L"--no-pause") o.pause = false;
        else if (a == L"--no-open") o.open = false;
        else if (a == L"--no-cuda-graph") o.cudaGraph = false;
        else if (a == L"--iterations" && next(v) && ParseInt(v, 10, 100000, o.iterations)) {}
        else if (a == L"--warmup" && next(v) && ParseInt(v, 0, 10000, o.warmup)) {}
        else if (a == L"--device" && next(v) && ParseInt(v, 0, 64, o.device)) {}
        else if (a == L"--size" && next(v) && selfcheck::ParseSize(Narrow(v), o.allW, o.allH)) {}
        else {
            std::printf("Unknown or incomplete option: %s\n\n%s", Narrow(a).c_str(), kUsage);
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ console

std::string Fixed(double v, int decimals) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
    return buf;
}

void Say(const std::string& s) {
    std::fputs(s.c_str(), stdout);
    std::fflush(stdout);
}

// Runs `work` on a thread and shows the elapsed seconds while it runs, so a
// TensorRT build that takes minutes never looks stuck. Rethrows its error.
double RunWithTicker(const std::string& what, const std::function<void()>& work) {
    const auto started = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - started).count(); };
    auto job = std::async(std::launch::async, work);
    while (job.wait_for(std::chrono::milliseconds(500)) != std::future_status::ready)
        Say("\r  " + what + "... " + Fixed(elapsed(), 0) + " s   ");
    const double seconds = elapsed();
    try {
        job.get();
    } catch (...) {
        Say("\r  " + what + "... failed after " + Fixed(seconds, 1) + " s\n");
        throw;
    }
    Say("\r  " + what + "... done in " + Fixed(seconds, 1) + " s\n");
    return seconds;
}

// ------------------------------------------------------------------ NVML (optional)

// The driver's NVML (nvml.dll, installed with every NVIDIA driver), loaded at
// run time for the driver version and the clocks, temperature and power during
// a test. Everything here is best-effort: without it the report just has less.
class Nvml {
public:
    ~Nvml() {
        if (shutdown_) shutdown_();
        if (lib_) FreeLibrary(lib_);
    }
    bool Open(int cudaDevice) {
        lib_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib_) {
            wchar_t pf[MAX_PATH] = {};
            if (GetEnvironmentVariableW(L"ProgramW6432", pf, MAX_PATH))
                lib_ = LoadLibraryW((std::wstring(pf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll").c_str());
        }
        if (!lib_) return false;
        init_ = Get<Fn0>("nvmlInit_v2");
        shutdown_ = Get<Fn0>("nvmlShutdown");
        driver_ = Get<FnDriver>("nvmlSystemGetDriverVersion");
        byPci_ = Get<FnByPci>("nvmlDeviceGetHandleByPciBusId_v2");
        byIndex_ = Get<FnByIndex>("nvmlDeviceGetHandleByIndex_v2");
        count_ = Get<FnCount>("nvmlDeviceGetCount_v2");
        clock_ = Get<FnClock>("nvmlDeviceGetClockInfo");
        maxClock_ = Get<FnClock>("nvmlDeviceGetMaxClockInfo");
        temp_ = Get<FnClock>("nvmlDeviceGetTemperature");
        power_ = Get<FnUint>("nvmlDeviceGetPowerUsage");
        limit_ = Get<FnUint>("nvmlDeviceGetEnforcedPowerLimit");
        util_ = Get<FnUtil>("nvmlDeviceGetUtilizationRates");
        if (!init_ || init_() != 0) { init_ = nullptr; shutdown_ = nullptr; return false; }
        char bus[32] = {};
        if (byPci_ && cudaDeviceGetPCIBusId(bus, sizeof bus, cudaDevice) == cudaSuccess && byPci_(bus, &dev_) != 0)
            dev_ = nullptr;
        unsigned n = 0;
        if (!dev_ && count_ && byIndex_ && count_(&n) == 0 && n == 1 && byIndex_(0, &dev_) != 0) dev_ = nullptr;
        return true;
    }
    std::string Driver() const {
        char v[96] = {};
        return driver_ && driver_(v, sizeof v) == 0 ? std::string(v) : std::string();
    }
    // "1905 MHz core (max 2100), 7000 MHz memory, 63 C, 182 W of 215 W"
    std::string State() const {
        if (!dev_) return {};
        std::string s;
        unsigned v = 0, m = 0;
        if (clock_ && clock_(dev_, 0 /*NVML_CLOCK_GRAPHICS*/, &v) == 0) {
            s += std::to_string(v) + " MHz core";
            if (maxClock_ && maxClock_(dev_, 0, &m) == 0) s += " (max " + std::to_string(m) + ")";
        }
        if (clock_ && clock_(dev_, 2 /*NVML_CLOCK_MEM*/, &v) == 0) s += (s.empty() ? "" : ", ") + std::to_string(v) + " MHz memory";
        if (temp_ && temp_(dev_, 0 /*NVML_TEMPERATURE_GPU*/, &v) == 0) s += (s.empty() ? "" : ", ") + std::to_string(v) + " C";
        if (power_ && power_(dev_, &v) == 0) {
            s += (s.empty() ? "" : ", ") + std::to_string(v / 1000) + " W";
            if (limit_ && limit_(dev_, &m) == 0) s += " of " + std::to_string(m / 1000) + " W";
        }
        return s;
    }
    // GPU busy percentage over the driver's last sample period, -1 if unknown.
    int Utilization() const {
        struct Rates { unsigned gpu, memory; } r{};
        return dev_ && util_ && util_(dev_, &r) == 0 ? static_cast<int>(r.gpu) : -1;
    }

private:
    using Fn0 = int (*)();
    using FnDriver = int (*)(char*, unsigned);
    using FnByPci = int (*)(const char*, void**);
    using FnByIndex = int (*)(unsigned, void**);
    using FnCount = int (*)(unsigned*);
    using FnClock = int (*)(void*, int, unsigned*);
    using FnUint = int (*)(void*, unsigned*);
    using FnUtil = int (*)(void*, void*);
    template <class F> F Get(const char* name) {
        return reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(lib_, name)));
    }
    HMODULE lib_ = nullptr;
    void* dev_ = nullptr;
    Fn0 init_ = nullptr, shutdown_ = nullptr;
    FnDriver driver_ = nullptr;
    FnByPci byPci_ = nullptr;
    FnByIndex byIndex_ = nullptr;
    FnCount count_ = nullptr;
    FnClock clock_ = nullptr, maxClock_ = nullptr, temp_ = nullptr;
    FnUint power_ = nullptr, limit_ = nullptr;
    FnUtil util_ = nullptr;
};

// ------------------------------------------------------------------ system info

std::string WindowsVersion() {
    using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    OSVERSIONINFOW v{};
    v.dwOSVersionInfoSize = sizeof v;
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    const auto get = ntdll ? reinterpret_cast<RtlGetVersionFn>(reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")))
                           : nullptr;
    if (!get || get(&v) != 0) return "unknown";
    return std::to_string(v.dwMajorVersion) + "." + std::to_string(v.dwMinorVersion) + " build " +
           std::to_string(v.dwBuildNumber) + (v.dwBuildNumber >= 22000 ? " (Windows 11)" : " (Windows 10)");
}

std::string LocalTime(const char* format) {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &now);
    char buf[64];
    std::strftime(buf, sizeof buf, format, &tm);
    return buf;
}

// The CUDA device behind the default D3D11 adapter (the GPU driving the main
// display), which is where DirectView's window normally runs. -1 + `why` if
// that adapter is not an NVIDIA GPU.
int DisplayCudaDevice(std::string& why) {
    ComPtr<ID3D11Device> device;
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, ARRAYSIZE(levels),
                                 D3D11_SDK_VERSION, &device, nullptr, nullptr))) {
        why = "could not create a Direct3D 11 device";
        return -1;
    }
    try {
        return dvtrt::CudaDeviceForD3D11(device.Get());
    } catch (const std::exception& e) {
        why = e.what();
        return -1;
    }
}

// ------------------------------------------------------------------ pictures

// IEEE half -> float.
float HalfToFloat(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { // subnormal
            int e = -1;
            do { ++e; mant <<= 1; } while (!(mant & 0x400u));
            bits = sign | static_cast<std::uint32_t>(127 - 15 - e) << 23 | (mant & 0x3FFu) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | mant << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | mant << 13;
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// A smooth synthetic picture in 0..1, defined at any (continuous) position, so
// an upscaler's output can be compared with the exact picture at its own
// resolution. Low frequencies only (periods of 100+ pixels): every sensible
// upscaler and interpolator reproduces it almost exactly.
double Picture(double x, double y, int c) {
    return 0.5 + 0.3 * std::sin(x * 0.045 + c * 1.3) * std::cos(y * 0.037 - c * 0.7) + 0.1 * std::sin((x + y) * 0.011);
}

// Fills a 1x3xHxW tensor (FP16 or FP32) with Picture() mapped through scale/bias,
// shifted by `dx` pixels. Returns the raw bytes.
std::vector<std::uint8_t> MakeTensor(int w, int h, bool half, float scale, float bias, double dx = 0) {
    const size_t n = size_t(3) * w * h;
    std::vector<std::uint8_t> bytes(n * (half ? 2 : 4));
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = (size_t(c) * h + y) * w + x;
                const float v = static_cast<float>(Picture(x + dx, y, c)) * scale + bias;
                if (half) {
                    const std::uint16_t b = rife::FloatToHalfBits(v);
                    std::memcpy(bytes.data() + i * 2, &b, 2);
                } else {
                    std::memcpy(bytes.data() + i * 4, &v, 4);
                }
            }
    return bytes;
}

std::vector<float> Download(const void* device, size_t elements, bool half, cudaStream_t stream) {
    std::vector<std::uint8_t> raw(elements * (half ? 2 : 4));
    dvtrt::CudaCheck(cudaMemcpyAsync(raw.data(), device, raw.size(), cudaMemcpyDeviceToHost, stream), "copy output");
    dvtrt::CudaCheck(cudaStreamSynchronize(stream), "copy output");
    std::vector<float> out(elements);
    for (size_t i = 0; i < elements; ++i) {
        if (half) {
            std::uint16_t b;
            std::memcpy(&b, raw.data() + i * 2, 2);
            out[i] = HalfToFloat(b);
        } else {
            std::memcpy(&out[i], raw.data() + i * 4, 4);
        }
    }
    return out;
}

// Compares a 1x3xHxW output (already mapped to 0..1) with Picture() sampled at
// the output's resolution (pixel centres mapped back onto the input grid).
// Sets r.sanity / r.sanityOk.
void CheckOutput(const std::vector<float>& out, int outW, int outH, int inW, int inH, selfcheck::Result& r) {
    const double sx = static_cast<double>(inW) / outW, sy = static_cast<double>(inH) / outH;
    size_t bad = 0;
    double sumDiff = 0;
    size_t counted = 0;
    const int margin = 16; // borders depend on each model's padding; judge the inside
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < outH; ++y)
            for (int x = 0; x < outW; ++x) {
                const float v = out[(size_t(c) * outH + y) * outW + x];
                if (!std::isfinite(v)) { ++bad; continue; }
                const double ix = (x + 0.5) * sx - 0.5, iy = (y + 0.5) * sy - 0.5;
                if (ix < margin || iy < margin || ix > inW - margin || iy > inH - margin) continue;
                sumDiff += std::fabs(v - Picture(ix, iy, c));
                ++counted;
            }
    const double mean = counted ? sumDiff / counted : 1.0;
    // A smooth picture should come back within about 1% (2.5/255); 4% means the
    // model or the tensor layout is wrong.
    r.sanityOk = bad == 0 && mean < 0.04;
    std::ostringstream o;
    o << "output " << outW << "x" << outH;
    if (bad) o << " has " << bad << " NaN/Inf values,";
    o << " differs from the test picture by " << Fixed(mean * 255.0, 2) << "/255 on average";
    if (!r.sanityOk && !bad) o << " (expected under " << Fixed(0.04 * 255.0, 1) << ")";
    r.sanity = o.str();
}

// DirectView replays inference as a CUDA graph from the second run on
// (dvtrt::TrtEngine). `plain` is the first run, `replay` the same input run
// again: they have to match. Adds a note, or fails the output check.
void CheckReplay(const std::vector<float>& plain, const std::vector<float>& replay, const std::string& mode,
                 selfcheck::Result& r) {
    if (mode.empty()) return; // not TensorRT
    r.notes.push_back("inference launch: " + mode);
    if (mode != "CUDA graph") return;
    double maxDiff = 0;
    size_t bad = plain.size() == replay.size() ? 0 : 1;
    for (size_t i = 0; !bad && i < plain.size(); ++i) {
        const double d = std::fabs(static_cast<double>(plain[i]) - replay[i]);
        if (!std::isfinite(d)) ++bad;
        else maxDiff = std::max(maxDiff, d);
    }
    if (!bad && maxDiff * 255.0 <= 0.5) {
        r.notes.push_back("CUDA graph replay gives the same picture as the plain run (max difference " +
                          Fixed(maxDiff * 255.0, 3) + "/255)");
        return;
    }
    r.sanityOk = false;
    r.sanity += "; the CUDA graph replay differs from the plain run (" +
                (bad ? std::string("NaN/Inf or size mismatch") : "max " + Fixed(maxDiff * 255.0, 2) + "/255") +
                "): please report this, and run DirectView with DIRECTVIEW_TRT_CUDA_GRAPH=0 meanwhile";
}

// ------------------------------------------------------------------ timing

// Times `enqueue` on `stream`: warm-up runs, then one run at a time (start
// event, work, end event, wait), like DirectView runs a stage per frame. Also
// measures runs queued back to back. `midway` runs once, halfway through.
void TimeRuns(const std::function<void()>& enqueue, cudaStream_t stream, const Options& opt, selfcheck::Result& r,
              const std::function<void()>& midway) {
    cudaEvent_t start = nullptr, stop = nullptr;
    dvtrt::CudaCheck(cudaEventCreate(&start), "cudaEventCreate");
    dvtrt::CudaCheck(cudaEventCreate(&stop), "cudaEventCreate");
    struct Events {
        cudaEvent_t a, b;
        ~Events() { cudaEventDestroy(a); cudaEventDestroy(b); }
    } guard{start, stop};

    for (int i = 0; i < opt.warmup; ++i) enqueue();
    dvtrt::CudaCheck(cudaStreamSynchronize(stream), "warm-up");

    r.samples.clear();
    r.samples.reserve(static_cast<size_t>(opt.iterations));
    const auto began = Clock::now();
    for (int i = 0; i < opt.iterations; ++i) {
        dvtrt::CudaCheck(cudaEventRecord(start, stream), "cudaEventRecord");
        enqueue();
        dvtrt::CudaCheck(cudaEventRecord(stop, stream), "cudaEventRecord");
        dvtrt::CudaCheck(cudaEventSynchronize(stop), "inference");
        float ms = 0;
        dvtrt::CudaCheck(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        r.samples.push_back(ms);
        if (i == opt.iterations / 2 && midway) midway();
        if (i % 25 == 0)
            Say("\r  Timing " + std::to_string(opt.iterations) + " runs... " + std::to_string(i * 100 / opt.iterations) + "%   ");
    }
    r.stats = selfcheck::Summarize(r.samples);

    const int queued = std::min(opt.iterations, 100);
    dvtrt::CudaCheck(cudaEventRecord(start, stream), "cudaEventRecord");
    for (int i = 0; i < queued; ++i) enqueue();
    dvtrt::CudaCheck(cudaEventRecord(stop, stream), "cudaEventRecord");
    dvtrt::CudaCheck(cudaEventSynchronize(stop), "inference");
    float total = 0;
    dvtrt::CudaCheck(cudaEventElapsedTime(&total, start, stop), "cudaEventElapsedTime");
    r.backToBackMs = total / queued;
    const double wall = std::chrono::duration<double>(Clock::now() - began).count();
    Say("\r  Timing " + std::to_string(opt.iterations) + " runs... done in " + Fixed(wall, 1) + " s: median " +
        Fixed(r.stats.median, 2) + " ms, P95 " + Fixed(r.stats.p95, 2) + " ms\n");
}

double FreeVramMB() {
    size_t freeBytes = 0, total = 0;
    if (cudaMemGetInfo(&freeBytes, &total) != cudaSuccess) return -1;
    return static_cast<double>(freeBytes) / (1 << 20);
}

std::uint64_t FileBytes(const fs::path& p) {
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    return ec ? 0 : static_cast<std::uint64_t>(n);
}

std::string ReadText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ------------------------------------------------------------------ the two stages

struct Gpu {
    int device = 0;
    dvtrt::GpuInfo info;
    Nvml* nvml = nullptr;
};

// NIRE: the same exact-shape engine NireStage builds for this capture (input
// padded to the model's multiple, no tiles), cached in the same file.
void RunNire(const selfcheck::Case& c, const Gpu& gpu, const Options& opt, selfcheck::Result& r) {
    nire::ModelInfo info;
    fs::path sidecar = c.model;
    sidecar.replace_extension(".nire.json");
    if (fs::exists(sidecar)) {
        const std::string why = nire::ParseModelInfo(ReadText(sidecar), info);
        if (!why.empty()) throw dvtrt::TrtError(modelcat::PathText(sidecar.filename()) + ": " + why);
    } else {
        r.notes.push_back("no .nire.json next to the model: NIRE's own conventions assumed (RGB, 0..1)");
    }
    const int align = std::max(1, info.inputMultiple);
    const int w = (c.frameW + align - 1) / align * align, h = (c.frameH + align - 1) / align * align;
    r.tensorW = w;
    r.tensorH = h;

    const fs::path engine = nire::CachedEnginePath(c.model, gpu.info, w, h);
    r.enginePath = modelcat::PathText(engine);
    if (opt.rebuild || !nire::EngineUsable(engine, gpu.info)) {
        const fs::path timing = nire::TimingCachePath(c.model, gpu.info);
        r.buildSeconds = RunWithTicker("Building the TensorRT engine for " + std::to_string(w) + "x" + std::to_string(h) +
                                           " (first time only, can take a few minutes)",
                                       [&] { nire::BuildEngine(c.model, engine, timing, gpu.device, w, h); });
        r.built = true;
    }
    r.engineBytes = FileBytes(engine);

    const double freeBefore = FreeVramMB();
    std::unique_ptr<dvtrt::TrtEngine> eng;
    r.loadSeconds = RunWithTicker("Loading the engine", [&] {
        cudaSetDevice(gpu.device); // the engine's stream is created on this thread's current device
        eng = std::make_unique<dvtrt::TrtEngine>(engine, gpu.device);
    });
    const auto& in = eng->FirstInput();
    const auto& out = eng->FirstOutput();
    if (in.shape.nbDims != 4 || out.shape.nbDims != 4)
        throw dvtrt::TrtError("This engine is not an image upscaler (expected a 1x3xHxW input and output).");
    const bool halfIn = in.type == nvinfer1::DataType::kHALF, halfOut = out.type == nvinfer1::DataType::kHALF;
    if ((!halfIn && in.type != nvinfer1::DataType::kFLOAT) || (!halfOut && out.type != nvinfer1::DataType::kFLOAT))
        throw dvtrt::TrtError("NIRE engines must use FP16 or FP32 input/output tensors.");
    r.precision = halfIn ? "FP16" : "FP32";
    bool dynamic = false;
    for (int k = 0; k < in.shape.nbDims; ++k) dynamic |= in.shape.d[k] < 0;
    if (dynamic) eng->SetInputShape(in.name, nvinfer1::Dims4{1, 3, h, w});
    const auto inDims = eng->CurrentShape(in.name), outDims = eng->CurrentShape(out.name);
    if (inDims.d[1] != 3 || outDims.d[1] != 3 || inDims.d[2] != h || inDims.d[3] != w)
        throw dvtrt::TrtError("Engine shapes " + dvtrt::DimsToString(inDims) + " -> " + dvtrt::DimsToString(outDims) +
                              " don't match a " + std::to_string(w) + "x" + std::to_string(h) + " RGB input.");
    r.outW = static_cast<int>(outDims.d[3]);
    r.outH = static_cast<int>(outDims.d[2]);

    void* inBuf = eng->TensorBuffer(in.name);
    void* outBuf = eng->TensorBuffer(out.name);
    const auto input = MakeTensor(w, h, halfIn, info.InScale(), info.InBias());
    dvtrt::CudaCheck(cudaMemcpyAsync(inBuf, input.data(), input.size(), cudaMemcpyHostToDevice, eng->Stream()), "upload");
    const size_t outElements = size_t(3) * r.outW * r.outH;
    eng->Enqueue();
    std::vector<float> result = Download(outBuf, outElements, halfOut, eng->Stream());
    for (float& v : result) v = v * info.OutScale() + info.OutBias();
    CheckOutput(result, r.outW, r.outH, w, h, r);
    eng->Enqueue(); // same input again: a CUDA graph replay from here on
    std::vector<float> replay = Download(outBuf, outElements, halfOut, eng->Stream());
    for (float& v : replay) v = v * info.OutScale() + info.OutBias();
    CheckReplay(result, replay, eng->LaunchMode(), r);
    result = {};
    replay = {};
    if (freeBefore >= 0) r.vramMB = std::max(0.0, freeBefore - FreeVramMB());

    TimeRuns([&] { eng->Enqueue(); }, eng->Stream(), opt, r, [&] { r.gpuState = gpu.nvml ? gpu.nvml->State() : ""; });
    r.ran = true;
}

// RIFE: the same engine RifeStage builds (capture padded to the model's
// multiple), cached in the same file, bound by the app's own backend.
void RunRife(const selfcheck::Case& c, const Gpu& gpu, const Options& opt, selfcheck::Result& r) {
    const fs::path sidecar = fs::path(c.model).concat(".json");
    if (!fs::exists(sidecar))
        throw dvtrt::TrtError("Missing " + modelcat::PathText(sidecar.filename()) + " next to the model.");
    rife::ModelInfo model;
    std::string why = rife::ParseModelInfo(ReadText(sidecar), model);
    if (why.empty()) why = rife::CheckModelFits(model, c.frameW, c.frameH);
    if (!why.empty()) throw dvtrt::TrtError("Can't use " + modelcat::PathText(c.model.filename()) + ": " + why + ".");
    int pw = 0, ph = 0;
    rife::PaddedSize(model, c.frameW, c.frameH, pw, ph);
    r.tensorW = r.outW = pw;
    r.tensorH = r.outH = ph;
    r.precision = model.Half() ? "FP16" : "FP32";

    const fs::path engine = rife::EngineCachePath(c.model, gpu.device, pw, ph);
    r.enginePath = modelcat::PathText(engine);
    const std::string buildWhat = "Building the TensorRT engine for " + std::to_string(pw) + "x" + std::to_string(ph) +
                                  " (first time only, can take a few minutes)";
    auto build = [&] {
        r.buildSeconds = RunWithTicker(buildWhat, [&] {
            rife::BuildTensorRtEngine(c.model, engine, model, gpu.device, pw, ph, {});
        });
        r.built = true;
    };
    if (opt.rebuild || !fs::exists(engine)) build();
    r.engineBytes = FileBytes(engine);

    const double freeBefore = FreeVramMB();
    std::unique_ptr<rife::Backend> backend;
    auto load = [&] {
        r.loadSeconds = RunWithTicker("Loading the engine", [&] {
            cudaSetDevice(gpu.device); // the engine's stream is created on this thread's current device
            backend = rife::CreateTensorRtBackend(engine, model, gpu.device, pw, ph);
        });
    };
    try {
        load();
    } catch (const dvtrt::TrtError& e) {
        if (e.OutOfMemory() || r.built) throw;
        // Like RifeStage: a cached engine that no longer loads is set aside and rebuilt once.
        std::error_code ec;
        fs::rename(engine, fs::path(engine).concat(".bad"), ec);
        r.notes.push_back(std::string("the cached engine did not load (") + e.what() + "), so it was rebuilt");
        build();
        r.engineBytes = FileBytes(engine);
        load();
    }

    // img0 == img1: the midpoint has to be the same picture.
    const bool half = backend->Half();
    const auto frame = MakeTensor(pw, ph, half, 1.0f, 0.0f);
    cudaStream_t stream = backend->Stream();
    dvtrt::CudaCheck(cudaMemcpyAsync(backend->Input0(), frame.data(), frame.size(), cudaMemcpyHostToDevice, stream), "upload");
    dvtrt::CudaCheck(cudaMemcpyAsync(backend->Input1(), frame.data(), frame.size(), cudaMemcpyHostToDevice, stream), "upload");
    backend->Enqueue();
    std::vector<float> mid = Download(backend->Output(), size_t(3) * pw * ph, half, stream);
    CheckOutput(mid, pw, ph, pw, ph, r);
    r.sanity = "two identical frames in: " + r.sanity;
    backend->Enqueue(); // same inputs again: a CUDA graph replay from here on
    std::vector<float> replay = Download(backend->Output(), size_t(3) * pw * ph, half, stream);
    CheckReplay(mid, replay, backend->LaunchMode(), r);
    mid = {};
    replay = {};
    if (freeBefore >= 0) r.vramMB = std::max(0.0, freeBefore - FreeVramMB());

    // Time it on a moving pair (the second frame shifted 12 pixels).
    const auto moved = MakeTensor(pw, ph, half, 1.0f, 0.0f, 12.0);
    dvtrt::CudaCheck(cudaMemcpyAsync(backend->Input1(), moved.data(), moved.size(), cudaMemcpyHostToDevice, stream), "upload");
    TimeRuns([&] { backend->Enqueue(); }, stream, opt, r, [&] { r.gpuState = gpu.nvml ? gpu.nvml->State() : ""; });
    r.ran = true;
}

// ------------------------------------------------------------------ main flow

bool LaunchedFromExplorer() {
    DWORD ids[2];
    return GetConsoleProcessList(ids, 2) == 1; // this process owns its console: a double-click
}

void Finish(const Options& opt) {
    if (opt.pause && LaunchedFromExplorer()) {
        Say("\nPress Enter to close.");
        std::getchar();
    }
}

int Run(const Options& opt) {
    selfcheck::Report rep;
    Say("PS5 DirectView GPU self-check " PS5DV_VERSION "\n"
        "Builds and times the NIRE and RIFE engines DirectView uses on this GPU.\n"
        "The first run builds the engines and can take 5-15 minutes; keep this window open.\n\n");

    auto env = [&](const std::string& k, const std::string& v) { rep.environment.emplace_back(k, v); };
    env("DirectView", PS5DV_VERSION);
    env("Date", LocalTime("%Y-%m-%d %H:%M:%S (local time)"));
    env("Windows", WindowsVersion());

    int runtime = 0, driverCuda = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driverCuda);
    const int trt = getInferLibVersion();
    env("TensorRT", std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
                        std::to_string(NV_TENSORRT_PATCH) + " (DLL " + std::to_string(trt / 10000) + "." +
                        std::to_string((trt / 100) % 100) + "." + std::to_string(trt % 100) + ")");
    if (trt / 10000 != NV_TENSORRT_MAJOR || (trt / 100) % 100 != NV_TENSORRT_MINOR)
        rep.warnings.push_back("the nvinfer DLL next to the exe is not the TensorRT version DirectView was built with; "
                               "use the DLLs from the same download");
    env("CUDA", "runtime " + std::to_string(runtime / 1000) + "." + std::to_string((runtime % 1000) / 10) +
                    " (built in), driver supports " + std::to_string(driverCuda / 1000) + "." +
                    std::to_string((driverCuda % 1000) / 10));

    int count = 0;
    const cudaError_t countErr = cudaGetDeviceCount(&count);
    std::string fatal;
    if (countErr == cudaErrorInsufficientDriver || (driverCuda > 0 && driverCuda < runtime))
        fatal = "The NVIDIA driver is too old for CUDA " + std::to_string(runtime / 1000) + "." +
                std::to_string((runtime % 1000) / 10) + ". Install driver R580 or newer from nvidia.com.";
    else if (countErr != cudaSuccess || count == 0)
        fatal = std::string("No NVIDIA GPU found (") + cudaGetErrorString(countErr) +
                "). NIRE and RIFE need an NVIDIA RTX 20 / GTX 16 or newer with a current driver.";

    Nvml nvml;
    Gpu gpu;
    if (fatal.empty()) {
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess)
                env("CUDA device " + std::to_string(i), std::string(p.name) + ", compute " + std::to_string(p.major) + "." +
                                                            std::to_string(p.minor) + ", " +
                                                            std::to_string(p.multiProcessorCount) + " SMs, " +
                                                            std::to_string(p.totalGlobalMem >> 20) + " MB");
        }
        std::string displayWhy;
        const int display = DisplayCudaDevice(displayWhy);
        if (opt.device >= 0) {
            if (opt.device >= count) fatal = "--device " + std::to_string(opt.device) + ": there are only " +
                                             std::to_string(count) + " CUDA devices";
            gpu.device = opt.device;
        } else if (display >= 0) {
            gpu.device = display;
        } else {
            gpu.device = 0;
            rep.warnings.push_back("the GPU driving the main display is not an NVIDIA GPU (" + displayWhy +
                                   "). DirectView runs NIRE and RIFE only when its window is on an NVIDIA GPU; "
                                   "this check used CUDA device 0");
        }
    }
    cudaDeviceProp prop{};
    if (fatal.empty()) {
        try {
            dvtrt::CudaCheck(cudaSetDevice(gpu.device), "cudaSetDevice");
            dvtrt::CudaCheck(cudaGetDeviceProperties(&prop, gpu.device), "cudaGetDeviceProperties");
            gpu.info = dvtrt::QueryGpu(gpu.device);
            dvtrt::LogRuntimeOnce(gpu.device);
        } catch (const std::exception& e) {
            fatal = e.what();
        }
    }

    std::vector<selfcheck::Case> plan;
    if (fatal.empty()) {
        env("Tested GPU", gpu.info.name + " (CUDA device " + std::to_string(gpu.device) + "), compute " +
                              std::to_string(gpu.info.computeMajor) + "." + std::to_string(gpu.info.computeMinor) + ", " +
                              std::to_string(prop.multiProcessorCount) + " SMs, " +
                              std::to_string(gpu.info.totalMemory >> 20) + " MB (" +
                              std::to_string(gpu.info.freeMemory >> 20) + " MB free at start)");
        if (nvml.Open(gpu.device)) {
            gpu.nvml = &nvml;
            const std::string d = nvml.Driver();
            if (!d.empty()) env("Driver", d);
            const std::string s = nvml.State();
            if (!s.empty()) env("GPU at start", s);
            const int busy = nvml.Utilization();
            if (busy >= 20)
                rep.warnings.push_back("the GPU was " + std::to_string(busy) +
                                       "% busy when the check started; close games, video and other GPU apps for clean numbers");
        }
        const modelcat::GpuDesc desc{gpu.info.name, gpu.info.computeMajor, gpu.info.computeMinor,
                                     prop.multiProcessorCount, static_cast<std::uint64_t>(gpu.info.totalMemory)};
        const modelcat::GpuTier tier = modelcat::ClassifyGpu(desc);
        env("GPU class", tier.reason);
        const auto dirs = modelcat::DefaultManifestDirs();
        std::string dirText;
        for (const auto& d : dirs) dirText += (dirText.empty() ? "" : ", ") + modelcat::PathText(d);
        env("Models from", dirText);
        plan = selfcheck::PlanDefaults(dirs, desc);
        if (opt.allModels) {
            auto extra = selfcheck::PlanAllModels(dirs, opt.allW, opt.allH, plan);
            plan.insert(plan.end(), extra.begin(), extra.end());
        }
        if (gpu.info.totalMemory > 0 && gpu.info.freeMemory < gpu.info.totalMemory / 4)
            rep.warnings.push_back("only " + std::to_string(gpu.info.freeMemory >> 20) +
                                   " MB of GPU memory was free at the start; other apps are using the rest");
    }
    env("Runs per test", std::to_string(opt.warmup) + " warm-up + " + std::to_string(opt.iterations) + " timed" +
                             (opt.rebuild ? ", engines rebuilt (--rebuild)" : ""));
    {
        const char* graphEnv = std::getenv("DIRECTVIEW_TRT_CUDA_GRAPH");
        env("Inference launch", opt.cudaGraph ? std::string("CUDA graph replay, like DirectView") +
                                                    (graphEnv ? std::string(" (DIRECTVIEW_TRT_CUDA_GRAPH=") + graphEnv + ")" : "")
                                              : "plain enqueueV3 (--no-cuda-graph)");
    }
    if (!fatal.empty()) rep.warnings.push_back(fatal);

    // Run every test; a failure is recorded and the next one still runs.
    const int total = static_cast<int>(plan.size());
    for (int i = 0; i < total; ++i) {
        selfcheck::Result r;
        r.test = plan[static_cast<size_t>(i)];
        Say("[" + std::to_string(i + 1) + "/" + std::to_string(total) + "] " + r.test.label + ": " +
            (r.test.model.empty() ? std::string("no default model") : r.test.modelName + " (" +
                                                                         modelcat::PathText(r.test.model.filename()) + ")") +
            "\n");
        if (r.test.model.empty()) {
            Say("  Not run: " + r.test.reason + "\n");
            rep.results.push_back(std::move(r));
            continue;
        }
        LOG_INFO("selfcheck", "Test %d/%d: %s, %s", i + 1, total, r.test.label.c_str(),
                 modelcat::PathText(r.test.model).c_str());
        try {
            dvtrt::CudaCheck(cudaSetDevice(gpu.device), "cudaSetDevice");
            if (r.test.kind == selfcheck::Kind::Upscaler) RunNire(r.test, gpu, opt, r);
            else RunRife(r.test, gpu, opt, r);
            Say(std::string("  Output check: ") + (r.sanityOk ? "OK" : "LOOKS WRONG") + " (" + r.sanity + ")\n");
            LOG_INFO("selfcheck", "%s: median %.2f ms, P95 %.2f ms, P99 %.2f ms, output %s", r.test.label.c_str(),
                     r.stats.median, r.stats.p95, r.stats.p99, r.sanity.c_str());
        } catch (const std::exception& e) {
            r.ran = false;
            r.error = e.what();
            Say("  FAILED: " + r.error + "\n");
            LOG_ERROR("selfcheck", "%s failed: %s", r.test.label.c_str(), e.what());
        }
        cudaDeviceSynchronize(); // engines and buffers of this test are gone before the next one
        rep.results.push_back(std::move(r));
        Say("\n");
    }

    // Write the report.
    const fs::path data = dvlog::DataDirectory();
    fs::path dir = data.empty() ? fs::temp_directory_path() / L"PS5DirectView" / L"selfcheck" : data / L"selfcheck";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string stamp = LocalTime("%Y-%m-%d_%H-%M-%S"); // ASCII only
    const fs::path reportPath = dir / (L"GPU-SelfCheck-" + std::wstring(stamp.begin(), stamp.end()) + L".txt");
    rep.reportPath = modelcat::PathText(reportPath);
    env("Report", rep.reportPath);
    env("Log", Narrow(dvlog::CurrentLogPath()));
    dvlog::Flush();
    rep.log = ReadText(fs::path(dvlog::CurrentLogPath()));
    const std::string text = selfcheck::FormatReport(rep);
    bool written = false;
    {
        std::ofstream out(reportPath, std::ios::binary | std::ios::trunc);
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        written = static_cast<bool>(out);
    }

    Say("Summary\n-------\n" + selfcheck::FormatSummary(rep));
    if (written) {
        Say("\nReport saved to:\n  " + rep.reportPath + "\nSend that file back. It lists your GPU, driver and file paths; no passwords or keys.\n");
        if (opt.open) {
            const std::wstring args = L"/select,\"" + reportPath.wstring() + L"\"";
            ShellExecuteW(nullptr, L"open", L"explorer.exe", args.c_str(), nullptr, SW_SHOWNORMAL);
        }
    } else {
        Say("\nCould not write the report to " + rep.reportPath + ". Copy the text above instead.\n");
    }
    if (!fatal.empty()) return 2;
    return selfcheck::CountFailed(rep.results) == 0 ? 0 : 1;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    Options opt;
    bool help = false;
    if (!ParseArgs(argc, argv, opt, help)) return 64;
    if (help) {
        std::fputs(kUsage, stdout);
        return 0;
    }
    // TrtEngine reads this when each engine loads.
    if (!opt.cudaGraph) _putenv_s("DIRECTVIEW_TRT_CUDA_GRAPH", "0");
    dvlog::Init(false);
    LOG_INFO("selfcheck", "GPU self-check %s started", PS5DV_VERSION);
    int code = 3;
    try {
        code = Run(opt);
    } catch (const std::exception& e) {
        Say(std::string("\nThe self-check stopped: ") + e.what() + "\n");
        LOG_ERROR("selfcheck", "Stopped: %s", e.what());
    }
    LOG_INFO("selfcheck", "GPU self-check finished, exit code %d", code);
    dvlog::Shutdown();
    Finish(opt);
    return code;
}
