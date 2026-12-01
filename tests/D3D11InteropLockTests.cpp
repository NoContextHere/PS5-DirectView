// The Direct3D 11 API lock around CUDA graphics interop (D3D11ApiLock.h).
//
// Why it exists: the NVIDIA driver's cudaGraphicsMapResources /
// UnmapResources / RegisterResource / UnregisterResource use the D3D11
// immediate context internally without taking the D3D11 runtime's lock. When
// another thread draws or presents on that context at the same moment (the
// render thread while the RIFE worker maps, or Media Foundation's decoder
// threads while NIRE maps), the context is corrupted and the GPU hangs
// (TDR, DXGI_ERROR_DEVICE_HUNG, cudaErrorUnknown from the next map).
//
// Portable part: every interop call in src/ goes through D3D11CudaInterop.cpp
// and holds the lock. Windows part: the lock really excludes D3D11 calls made
// on another thread, is re-entrant on its own thread, and is released when an
// exception leaves the scope. Runs on any D3D11 adapter (the CI runner's
// Basic Render Driver or WARP); no CUDA or NVIDIA GPU needed.

#ifdef _WIN32
#include "experimental/trt/D3D11ApiLock.h"

#include <d3d11_4.h>
#include <windows.h>
#include <wrl/client.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef DV_SOURCE_DIR
#define DV_SOURCE_DIR "."
#endif

static int failures = 0;
static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// ------------------------------------------------------------ source scan

static std::string StripLineComment(const std::string& line) {
    const auto at = line.find("//");
    return at == std::string::npos ? line : line.substr(0, at);
}

static std::vector<std::string> ReadLines(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(StripLineComment(line));
    return lines;
}

// Interop calls that touch the D3D11 immediate context inside the driver.
static const std::regex kInteropCall(
    R"(\b(cudaGraphicsMapResources|cudaGraphicsUnmapResources|cudaGraphicsD3D11RegisterResource|cudaGraphicsUnregisterResource|cuGraphicsMapResources|cuGraphicsUnmapResources|cuGraphicsD3D11RegisterResource|cuGraphicsUnregisterResource)\s*\()");
static const std::regex kLockHeld(R"(\bD3D11ApiLock\s+\w+\s*[({])");

static void TestInteropCallsHoldTheLock() {
    const std::filesystem::path src = std::filesystem::path(DV_SOURCE_DIR) / "src";
    require(std::filesystem::exists(src), "source tree found (DV_SOURCE_DIR)");
    int calls = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(src)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext != ".cpp" && ext != ".h" && ext != ".cu") continue;
        const auto lines = ReadLines(entry.path());
        const bool home = entry.path().filename() == "D3D11CudaInterop.cpp";
        for (size_t i = 0; i < lines.size(); ++i) {
            if (!std::regex_search(lines[i], kInteropCall)) continue;
            ++calls;
            if (!home) {
                std::fprintf(stderr, "  %s:%zu calls CUDA graphics interop directly\n",
                             entry.path().string().c_str(), i + 1);
                require(false, "CUDA graphics interop is only called from D3D11CudaInterop.cpp");
                continue;
            }
            // The lock is declared in the same scope, a few lines above the call.
            bool locked = false;
            for (size_t back = 0; back <= 8 && back <= i && !locked; ++back)
                locked = std::regex_search(lines[i - back], kLockHeld);
            if (!locked)
                std::fprintf(stderr, "  %s:%zu interop call without a D3D11ApiLock in scope\n",
                             entry.path().string().c_str(), i + 1);
            require(locked, "every CUDA graphics interop call holds the D3D11 API lock");
        }
    }
    // Register, unregister, map, unmap (+ unmap on the error path).
    require(calls >= 5, "the interop calls were found (scan is looking in the right place)");
}

// ------------------------------------------------------------ D3D11 lock

#ifdef _WIN32
using Microsoft::WRL::ComPtr;

static bool CreateDevice(ComPtr<ID3D11Device>& device, ComPtr<ID3D11DeviceContext>& context) {
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    for (const D3D_DRIVER_TYPE type : {D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP}) {
        if (SUCCEEDED(D3D11CreateDevice(nullptr, type, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels,
                                        ARRAYSIZE(levels), D3D11_SDK_VERSION, &device, nullptr, &context)))
            return true;
    }
    return false;
}

// Runs a D3D11 immediate-context call on another thread and reports whether
// it finished within `waitMs`.
struct OtherThreadCall {
    std::atomic<bool> done{false};
    std::thread thread;
    explicit OtherThreadCall(ID3D11DeviceContext* ctx) {
        thread = std::thread([this, ctx] {
            ctx->Flush();
            done = true;
        });
    }
    bool FinishedWithin(int waitMs) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(waitMs);
        while (!done && std::chrono::steady_clock::now() < until) Sleep(5);
        return done;
    }
    ~OtherThreadCall() { if (thread.joinable()) thread.join(); }
};

static void TestD3D11Lock() {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    if (!CreateDevice(device, context)) {
        require(false, "create a D3D11 device (hardware or WARP)");
        return;
    }
    D3D11_TEXTURE2D_DESC d{};
    d.Width = d.Height = 64;
    d.MipLevels = d.ArraySize = 1;
    d.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> texture;
    require(SUCCEEDED(device->CreateTexture2D(&d, nullptr, &texture)), "create a texture");
    if (!texture) return;

    // Protection off, as on a device nobody configured: the helper turns it on,
    // otherwise D3D11 calls on other threads wouldn't take the lock at all.
    ComPtr<ID3D11Multithread> raw;
    require(SUCCEEDED(context.As(&raw)), "ID3D11Multithread from the immediate context");
    if (raw) raw->SetMultithreadProtected(FALSE);
    const ComPtr<ID3D11Multithread> lock = dvtrt::D3D11ApiLockFor(texture.Get());
    require(lock != nullptr, "the texture's device has an API lock");
    if (!lock) return;
    require(lock->GetMultithreadProtected() == TRUE, "the helper turns multithread protection on");

    // Held: a D3D11 call on another thread (the render thread) waits.
    {
        std::unique_ptr<OtherThreadCall> other;
        {
            dvtrt::D3D11ApiLock hold(lock.Get());
            other = std::make_unique<OtherThreadCall>(context.Get());
            require(!other->FinishedWithin(250), "another thread's D3D11 call waits while the lock is held");
        }
        require(other->FinishedWithin(5000), "...and runs once the lock is released");
    }

    // Re-entrant: the thread holding it can still call D3D11 (the driver does
    // inside cudaGraphicsMapResources), and can take it twice.
    {
        dvtrt::D3D11ApiLock outer(lock.Get());
        dvtrt::D3D11ApiLock inner(lock.Get());
        context->Flush();
        require(true, "re-entrant on the owning thread");
    }

    // An exception (a failed map throws dvtrt::TrtError) releases it.
    try {
        dvtrt::D3D11ApiLock hold(lock.Get());
        throw 42;
    } catch (int) {
    }
    {
        OtherThreadCall other(context.Get());
        require(other.FinishedWithin(5000), "the lock is released when an exception leaves the scope");
    }

    // No lock (device without ID3D11Multithread): a no-op, not a crash.
    { dvtrt::D3D11ApiLock none(nullptr); }
    require(dvtrt::D3D11ApiLockFor(nullptr) == nullptr, "no resource, no lock");
}
#endif

int main() {
    TestInteropCallsHoldTheLock();
#ifdef _WIN32
    TestD3D11Lock();
#endif
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("D3D11 interop lock tests passed\n");
    return 0;
}
