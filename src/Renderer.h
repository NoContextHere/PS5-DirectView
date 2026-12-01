#pragma once

#include "Capture.h"
#include "FrameGeneration.h"
#include "experimental/ExperimentalStage.h"

#include <functional>
#include <memory>

  #include <windows.h>
  #include <d2d1_1.h>
  #include <d3d11.h>
  #include <dxgi1_5.h>
  #include <mfapi.h>
  #include <wrl/client.h>


class D3DRenderer {
public:
    void Initialize(HWND window);
    void Resize(unsigned width, unsigned height);
    void ResetVideo();
    void Render(const VideoFrame& frame);
    void Redraw();
    void SetFrameGeneration(bool enabled);
    bool FrameGeneration() const { return frameGeneration_; }
    // One line for the Experimental tab: what the built-in interpolator is
    // doing with the current signal ("" while it is off or bypassed).
    const wchar_t* BuiltinInterpolationStatus() const;
    void SetFsrUpscaling(bool enabled) { fsrUpscaling_ = enabled; }
    bool FsrUpscaling() const { return fsrUpscaling_; }
    using OverlayFn = std::function<void(ID2D1DeviceContext*, const D2D1_RECT_F& videoRect)>;
    void SetOverlay(OverlayFn fn) { overlay_ = std::move(fn); }
    ID2D1DeviceContext* D2D() const { return d2d_.Get(); }
    void SetDpi(float dpi);
    float Dpi() const { return dpi_; }
    bool HasImage() const { return hasImage_; }
    void SetVSync(bool enabled) { vsync_ = enabled; }
    IMFDXGIDeviceManager* DeviceManager() const { return deviceManager_.Get(); }
    void SetRangeOverride(int mode) { rangeOverride_ = mode; paramsDirty_ = true; }
    void SetSharpness(float amount) { sharpness_ = amount; paramsDirty_ = true; }

    // Experimental stages (src/experimental). Null = off, which is the
    // default and leaves the classic pipeline byte-for-byte unchanged. While
    // either stage is set, the built-in 30-in-60 interpolation is bypassed.
    ID3D11Device* Device() const { return device_.Get(); }
    void SetUpscaleStage(std::unique_ptr<IUpscaleStage> stage);
    void SetFrameGenStage(std::unique_ptr<IFrameGenStage> stage);
    // Frame-generation pacing hook for the main loop's wait (null = none).
    HANDLE PacingTimer() const { return frameGenStage_ ? frameGenStage_->PacingTimer() : nullptr; }
    void OnPacingTimer();
    // Frame-generation background work (RIFE inference on its own thread):
    // the main loop waits on this event too (null = none).
    HANDLE FrameGenWorkEvent() const { return frameGenStage_ ? frameGenStage_->WorkEvent() : nullptr; }
    void OnFrameGenWorkDone();

    // CPU time spent on the render thread per stage, summed since the last
    // TakeTimings() (QueryPerformanceCounter, a few calls per frame). GPU
    // work is asynchronous, so these are submit costs; Present also includes
    // any wait for a free back buffer, which is where GPU overload shows up.
    struct Timings {
        std::uint64_t frames = 0, presents = 0, uploads = 0, gpuCopies = 0;
        double convertMs = 0, upscaleMs = 0, frameGenMs = 0, presentMs = 0, totalMs = 0;
        double maxTotalMs = 0, maxPresentMs = 0;
    };
    Timings TakeTimings() { const Timings t = timings_; timings_ = {}; return t; }

private:
    Timings timings_;
    friend struct D3DRendererTestAccess;
    void PresentFrame(const StageFrame& frame);
    ID3D11ShaderResourceView* CurrentView() const;
    void CreateRenderTarget();
    void EnsureTextures(const FrameFormat& format);
    bool Upload(const VideoFrame& frame);
    bool CopyGpuFrame(const VideoFrame& frame);
    void UpdateParams(const FrameFormat& format);
    void Convert(ID3D11ShaderResourceView* view0, ID3D11ShaderResourceView* view1);
    void Present();
    void GenerateMidpoint();
    void ResetBuiltinInterpolation();
    // 30-in-60 detection (FramePhase.h) for the built-in interpolator, or
    // for a frame generation stage that asks for it (RIFE).
    struct PhaseReadback {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
        std::uint64_t sequence = 0;
        double samples = 0;
        bool pending = false;
        bool forStage = false; // result goes to frameGenStage_, not cadence_
    };
    static constexpr int kPhaseReadbacks = 4;
    void MeasurePhase(std::uint64_t sequence, bool forStage);
    bool ReadPhase(PhaseReadback& slot, bool wait);
    void DropPhaseReadbacks();
    void LogPhaseChange();
    Microsoft::WRL::ComPtr<ID3D11PixelShader> psPhaseDiff_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> phaseDiffTexture_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> phaseDiffTarget_;
    PhaseReadback phaseReadback_[kPhaseReadbacks];
    int phaseNext_ = 0;
    int loggedPhase_ = -1;
    bool builtinActive_ = false;
    // Capture frame held in rgbTexture_ for the stage's measurements.
    std::uint64_t stagePhaseSequence_ = 0;
    bool stagePhaseHeld_ = false;
    void UpdateDisplayRefresh(bool force);
    Microsoft::WRL::ComPtr<ID3D11Texture2D> previousRgb_, motionTexture_, midpointTexture_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> previousView_, motionView_, midpointView_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> motionTarget_, midpointTarget_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> psMotion_, psMidpoint_;
    bool showMidpoint_ = false;

    HWND hwnd_ = nullptr;
    unsigned clientWidth_ = 0;
    unsigned clientHeight_ = 0;
    unsigned textureWidth_ = 0;
    unsigned textureHeight_ = 0;
    PixelFormat texturePixel_ = PixelFormat::BGRA;
    bool textureBt709_ = true;
    bool textureFullRange_ = false;
    bool fsrUpscaling_ = false;
    bool frameGeneration_ = false;
    FrameGenerationCadence cadence_;
    bool hasImage_ = false;
    bool paramsDirty_ = true;
    int rangeOverride_ = 0;
    float sharpness_ = 0.5f;
    FrameFormat lastFormat_;
    bool vsync_ = false;
    bool allowTearing_ = false;
    double displayHz_ = 0;            // refresh of the monitor showing the window, for frame generation
    LONGLONG displayHzCheckedQpc_ = 0;

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    Microsoft::WRL::ComPtr<IDXGISwapChain1> swapChain_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv_;
    Microsoft::WRL::ComPtr<ID3D11VertexShader> vertexShader_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> psBgra_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> psYuy2_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> psNv12_;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> psPresent_;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> sampler_;
    Microsoft::WRL::ComPtr<ID3D11Buffer> yuvConstants_;
    Microsoft::WRL::ComPtr<IMFDXGIDeviceManager> deviceManager_;
    Microsoft::WRL::ComPtr<ID2D1Factory1> d2dFactory_;
    Microsoft::WRL::ComPtr<ID2D1Device> d2dDevice_;
    Microsoft::WRL::ComPtr<ID2D1DeviceContext> d2d_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> d2dTarget_;
    OverlayFn overlay_;
    float dpi_ = 96.0f;
    UINT deviceManagerToken_ = 0;

    Microsoft::WRL::ComPtr<ID3D11Texture2D> gpuFrame_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> gpuView0_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> gpuView1_;
    D3D11_TEXTURE2D_DESC gpuDesc_{};

    Microsoft::WRL::ComPtr<ID3D11Texture2D> plane0_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> plane0View_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> plane1_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> plane1View_;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> rgbTexture_;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rgbTarget_;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> rgbView_;

    // Declared last so they are destroyed first, while the device is alive.
    std::unique_ptr<IUpscaleStage> upscaleStage_;
    std::unique_ptr<IFrameGenStage> frameGenStage_;
    StageFrame stageOutput_{}; // last upscaled frame, presented instead of rgbView_
    ID3D11ShaderResourceView* presentOverride_ = nullptr;
};

