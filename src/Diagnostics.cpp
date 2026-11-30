#include "Diagnostics.h"
#include "Log.h"

#ifdef _WIN32

#include <psapi.h>

#include <cstdio>
#include <string>
#include <vector>

#ifndef PS5DV_VERSION
  #define PS5DV_VERSION "dev"
#endif

using Microsoft::WRL::ComPtr;

namespace dvdiag {
namespace {

std::wstring RegString(HKEY root, const wchar_t* key, const wchar_t* name) {
    wchar_t buffer[512]{};
    DWORD size = sizeof(buffer);
    if (RegGetValueW(root, key, name, RRF_RT_REG_SZ, nullptr, buffer, &size) != ERROR_SUCCESS) return {};
    return buffer;
}

bool RegDword(HKEY root, const wchar_t* key, const wchar_t* name, DWORD& out) {
    DWORD size = sizeof(out);
    return RegGetValueW(root, key, name, RRF_RT_REG_DWORD, nullptr, &out, &size) == ERROR_SUCCESS;
}

void LogOs() {
    using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
    RTL_OSVERSIONINFOW v{};
    v.dwOSVersionInfoSize = sizeof(v);
    if (auto fn = reinterpret_cast<RtlGetVersionFn>(
            GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion")))
        fn(&v);
    const wchar_t* cv = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    DWORD ubr = 0;
    RegDword(HKEY_LOCAL_MACHINE, cv, L"UBR", ubr);
    LOG_INFO("env", "OS: %s %s (build %lu.%lu.%lu.%lu)",
             dvlog::Utf8(RegString(HKEY_LOCAL_MACHINE, cv, L"ProductName")).c_str(),
             dvlog::Utf8(RegString(HKEY_LOCAL_MACHINE, cv, L"DisplayVersion")).c_str(),
             v.dwMajorVersion, v.dwMinorVersion, v.dwBuildNumber, ubr);
    // Windows 11 still reports "Windows 10" in ProductName; the build number decides.
    if (v.dwBuildNumber >= 22000) LOG_INFO("env", "OS: build >= 22000, this is Windows 11.");
}

void LogCpuAndMemory() {
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    GlobalMemoryStatusEx(&mem);
    LOG_INFO("env", "CPU: %s, %lu logical processors",
             dvlog::Utf8(RegString(HKEY_LOCAL_MACHINE,
                 L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", L"ProcessorNameString")).c_str(),
             si.dwNumberOfProcessors);
    LOG_INFO("env", "RAM: %.1f GB total, %.1f GB free (%lu%% in use)",
             static_cast<double>(mem.ullTotalPhys) / (1ull << 30),
             static_cast<double>(mem.ullAvailPhys) / (1ull << 30), mem.dwMemoryLoad);
    SYSTEM_POWER_STATUS power{};
    if (GetSystemPowerStatus(&power))
        LOG_INFO("env", "Power: %s%s", power.ACLineStatus == 1 ? "on AC" :
                 power.ACLineStatus == 0 ? "ON BATTERY (expect lower clocks)" : "unknown",
                 power.BatteryFlag == 128 ? ", no battery" : "");
}

void LogGraphicsSettings() {
    DWORD hags = 0;
    if (RegDword(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers",
                 L"HwSchMode", hags))
        LOG_INFO("env", "Hardware-accelerated GPU scheduling: %s",
                 hags == 2 ? "on" : hags == 1 ? "off" : "unknown");
    else
        LOG_INFO("env", "Hardware-accelerated GPU scheduling: not set (driver default)");
    DWORD gameMode = 1;
    const bool hasGameMode = RegDword(HKEY_CURRENT_USER, L"Software\\Microsoft\\GameBar",
                                      L"AutoGameModeEnabled", gameMode);
    LOG_INFO("env", "Game Mode: %s", !hasGameMode ? "default (on)" : gameMode ? "on" : "off");
}

// NVIDIA's UMD version 31.0.15.6636 is driver 566.36: last digit of the third
// part followed by the fourth part.
std::string DriverVersion(const LARGE_INTEGER& umd, UINT vendor) {
    const unsigned a = HIWORD(umd.HighPart), b = LOWORD(umd.HighPart);
    const unsigned c = HIWORD(umd.LowPart), d = LOWORD(umd.LowPart);
    char text[96];
    if (vendor == 0x10DE) {
        const unsigned nv = (c % 10) * 10000 + d;
        std::snprintf(text, sizeof(text), "%u.%u.%u.%u (NVIDIA %u.%02u)", a, b, c, d, nv / 100, nv % 100);
    } else {
        std::snprintf(text, sizeof(text), "%u.%u.%u.%u", a, b, c, d);
    }
    return text;
}

const char* VendorName(UINT vendor) {
    switch (vendor) {
        case 0x10DE: return "NVIDIA";
        case 0x1002: return "AMD";
        case 0x8086: return "Intel";
        case 0x1414: return "Microsoft (software)";
        default: return "other";
    }
}

void LogAdapters(ID3D11Device* device) {
    LUID renderLuid{};
    D3D_FEATURE_LEVEL level{};
    if (device) {
        level = device->GetFeatureLevel();
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC desc{};
        if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) &&
            SUCCEEDED(dxgi->GetAdapter(&adapter)) && SUCCEEDED(adapter->GetDesc(&desc)))
            renderLuid = desc.AdapterLuid;
    }
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return;
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i, adapter.Reset()) {
        DXGI_ADAPTER_DESC1 d{};
        if (FAILED(adapter->GetDesc1(&d))) continue;
        LARGE_INTEGER umd{};
        const bool hasUmd = SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd));
        const bool render = d.AdapterLuid.LowPart == renderLuid.LowPart &&
                            d.AdapterLuid.HighPart == renderLuid.HighPart;
        LOG_INFO("env", "GPU %u%s: %s [%s %04X:%04X rev %02X] VRAM %llu MB, shared %llu MB, driver %s%s",
                 i, render ? " (RENDER)" : "", dvlog::Utf8(d.Description).c_str(), VendorName(d.VendorId),
                 d.VendorId, d.DeviceId, d.Revision,
                 static_cast<unsigned long long>(d.DedicatedVideoMemory >> 20),
                 static_cast<unsigned long long>(d.SharedSystemMemory >> 20),
                 hasUmd ? DriverVersion(umd, d.VendorId).c_str() : "?",
                 (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ? " (software)" : "");
        ComPtr<IDXGIOutput> output;
        for (UINT o = 0; adapter->EnumOutputs(o, &output) != DXGI_ERROR_NOT_FOUND; ++o, output.Reset()) {
            DXGI_OUTPUT_DESC od{};
            if (FAILED(output->GetDesc(&od))) continue;
            DEVMODEW mode{};
            mode.dmSize = sizeof(mode);
            EnumDisplaySettingsW(od.DeviceName, ENUM_CURRENT_SETTINGS, &mode);
            MONITORINFOEXW mi{};
            mi.cbSize = sizeof(mi);
            GetMonitorInfoW(od.Monitor, &mi);
            LOG_INFO("env", "  Display %s: %lux%lu @ %lu Hz, %lu bpp%s",
                     dvlog::Utf8(od.DeviceName).c_str(), mode.dmPelsWidth, mode.dmPelsHeight,
                     mode.dmDisplayFrequency, mode.dmBitsPerPel,
                     (mi.dwFlags & MONITORINFOF_PRIMARY) ? ", primary" : "");
        }
    }
    if (device)
        LOG_INFO("env", "D3D11 feature level %X_%X on the render GPU",
                 (static_cast<unsigned>(level) >> 12) & 0xF, (static_cast<unsigned>(level) >> 8) & 0xF);
}

std::string FileVersion(const wchar_t* path) {
    DWORD ignored = 0;
    const DWORD size = GetFileVersionInfoSizeW(path, &ignored);
    if (!size) return "?";
    std::vector<unsigned char> data(size);
    if (!GetFileVersionInfoW(path, 0, size, data.data())) return "?";
    VS_FIXEDFILEINFO* info = nullptr;
    UINT len = 0;
    if (!VerQueryValueW(data.data(), L"\\", reinterpret_cast<void**>(&info), &len) || !info) return "?";
    char text[64];
    std::snprintf(text, sizeof(text), "%u.%u.%u.%u", HIWORD(info->dwFileVersionMS),
                  LOWORD(info->dwFileVersionMS), HIWORD(info->dwFileVersionLS), LOWORD(info->dwFileVersionLS));
    return text;
}

// Looks for a DLL the way the loader would (exe folder, System32, PATH)
// without loading it.
void LogDll(const wchar_t* name, const char* what) {
    wchar_t path[MAX_PATH]{};
    if (HMODULE loaded = GetModuleHandleW(name)) {
        GetModuleFileNameW(loaded, path, MAX_PATH);
        LOG_INFO("env", "%s: %s loaded from %s, version %s", what, dvlog::Utf8(name).c_str(),
                 dvlog::Utf8(path).c_str(), FileVersion(path).c_str());
        return;
    }
    if (SearchPathW(nullptr, name, nullptr, MAX_PATH, path, nullptr))
        LOG_INFO("env", "%s: %s found at %s, version %s", what, dvlog::Utf8(name).c_str(),
                 dvlog::Utf8(path).c_str(), FileVersion(path).c_str());
    else
        LOG_VERBOSE("env", "%s: %s not found on the DLL search path", what, dvlog::Utf8(name).c_str());
}

void LogCudaAndTensorRt() {
    // The CUDA driver API ships with the NVIDIA display driver. Only
    // cuDriverGetVersion is called; it needs no context and no cuInit.
    if (HMODULE cuda = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        using Fn = int(__stdcall*)(int*);
        int version = 0;
        if (auto fn = reinterpret_cast<Fn>(GetProcAddress(cuda, "cuDriverGetVersion")); fn && fn(&version) == 0)
            LOG_INFO("env", "CUDA driver: supports CUDA %d.%d (TensorRT 11 needs 13.0+)",
                     version / 1000, (version % 1000) / 10);
        FreeLibrary(cuda);
    } else {
        LOG_INFO("env", "CUDA driver: nvcuda.dll not found (no NVIDIA driver?) - NIRE/RIFE cannot run");
    }
    bool anyTrt = false;
    for (const wchar_t* name : {L"nvinfer_11.dll", L"nvinfer_10.dll", L"nvinfer.dll"}) {
        wchar_t path[MAX_PATH]{};
        if (GetModuleHandleW(name) || SearchPathW(nullptr, name, nullptr, MAX_PATH, path, nullptr)) {
            LogDll(name, "TensorRT runtime");
            anyTrt = true;
        }
    }
    if (!anyTrt) LOG_INFO("env", "TensorRT runtime: no nvinfer DLL on the search path");
    LogDll(L"nvonnxparser_11.dll", "TensorRT ONNX parser");
    LogDll(L"nvonnxparser_10.dll", "TensorRT ONNX parser");
    LogDll(L"nvinfer_builder_resource_11.dll", "TensorRT builder resource");
    LogDll(L"nvinfer_builder_resource_10.dll", "TensorRT builder resource");
    LogDll(L"onnxruntime.dll", "ONNX Runtime");
}

} // namespace

std::string HResultText(HRESULT hr) {
    const char* name = nullptr;
    switch (static_cast<unsigned long>(hr)) {
        case 0x887A0005: name = "DXGI_ERROR_DEVICE_REMOVED"; break;
        case 0x887A0006: name = "DXGI_ERROR_DEVICE_HUNG"; break;
        case 0x887A0007: name = "DXGI_ERROR_DEVICE_RESET"; break;
        case 0x887A0020: name = "DXGI_ERROR_DRIVER_INTERNAL_ERROR"; break;
        case 0x887A0001: name = "DXGI_ERROR_INVALID_CALL"; break;
        case 0x8007000E: name = "E_OUTOFMEMORY"; break;
        case 0x80070057: name = "E_INVALIDARG"; break;
        case 0x80004005: name = "E_FAIL"; break;
        case 0xC00D36B4: name = "MF_E_INVALIDMEDIATYPE"; break;
        case 0xC00DABE0: name = "MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED (unplugged?)"; break;
        case 0xC00DABE1: name = "MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED (another app took the card?)"; break;
        case 0xC00D3704: name = "MF_E_HW_MFT_FAILED_START_STREAMING"; break;
        case 0x80070005: name = "E_ACCESSDENIED (camera privacy setting or another app?)"; break;
        case 0x800700AA: name = "ERROR_BUSY (device in use by another app?)"; break;
        default: break;
    }
    char text[160];
    std::snprintf(text, sizeof(text), "0x%08lX%s%s", static_cast<unsigned long>(hr), name ? " " : "", name ? name : "");
    return text;
}

void LogBuild(const wchar_t* commandLine) {
    wchar_t exe[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
#ifdef NDEBUG
    const char* config = "release";
#else
    const char* config = "DEBUG build";
#endif
#ifdef DIRECTVIEW_NIRE_BUILT
    const char* nire = "built in";
#else
    const char* nire = "not built (stub)";
#endif
#ifdef DIRECTVIEW_RIFE_BUILT
    const char* rife = "built in";
#else
    const char* rife = "not built (stub)";
#endif
    LOG_INFO("app", "PS5 DirectView %s (built %s %s), %s", PS5DV_VERSION, __DATE__, __TIME__, config);
    LOG_INFO("app", "Build options: NIRE %s, RIFE %s", nire, rife);
    LOG_INFO("app", "Exe: %s", dvlog::Utf8(exe).c_str());
    LOG_INFO("app", "Command line: %s", dvlog::Utf8(commandLine ? commandLine : L"").c_str());
    LOG_INFO("app", "Log file: %s%s", dvlog::Utf8(dvlog::CurrentLogPath()).c_str(),
             dvlog::Verbose() ? " (verbose)" : "");
}

void LogEnvironment(ID3D11Device* device) {
    LogOs();
    LogCpuAndMemory();
    LogGraphicsSettings();
    LogAdapters(device);
    LogCudaAndTensorRt();
}

void GpuMemoryProbe::Init(ID3D11Device* device) {
    adapter_.Reset();
    if (!device) return;
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) && SUCCEEDED(dxgi->GetAdapter(&adapter)))
        adapter.As(&adapter_);
}

bool GpuMemoryProbe::Query(double& usedMB, double& budgetMB) const {
    if (!adapter_) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return false;
    usedMB = static_cast<double>(info.CurrentUsage) / (1 << 20);
    budgetMB = static_cast<double>(info.Budget) / (1 << 20);
    return true;
}

double ProcessWorkingSetMB() {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
    return static_cast<double>(pmc.WorkingSetSize) / (1 << 20);
}

} // namespace dvdiag

#endif
