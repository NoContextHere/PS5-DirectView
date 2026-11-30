#pragma once

// One-off environment report written to the log at startup, plus a couple of
// cheap probes the 1 Hz status timer uses for the periodic stats line.
// Windows only; see docs/DIAGNOSTICS.md for what each line means.

#ifdef _WIN32

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <string>

namespace dvdiag {

// OS, CPU, RAM, power, GPU scheduling, every GPU with its driver version and
// VRAM (marking the one DirectView renders on), displays and refresh rates,
// CUDA driver and TensorRT/CUDA DLLs found on PATH.
void LogEnvironment(ID3D11Device* device);

// Command line, exe path, build options.
void LogBuild(const wchar_t* commandLine);

// Process VRAM use vs. the OS budget on the render adapter
// (IDXGIAdapter3::QueryVideoMemoryInfo, a cheap kernel query).
class GpuMemoryProbe {
public:
    void Init(ID3D11Device* device);
    bool Query(double& usedMB, double& budgetMB) const;
private:
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter_;
};

double ProcessWorkingSetMB();

// "0x887A0005 DXGI_ERROR_DEVICE_REMOVED" style text for common HRESULTs.
std::string HResultText(HRESULT hr);

} // namespace dvdiag

#endif
