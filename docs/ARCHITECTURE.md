# DirectView architecture

A short map of how a frame gets from the capture card to the screen, where
the existing picture features live, and where the experimental stages
(NIRE upscaling, RIFE frame generation) plug in. DirectView is Windows-only
(the macOS port was removed in this edition's v1.0.0; it is still in upstream
and in this repository's history up to DirectView v1.3.0).

## Threads

| Thread | Owner | Job |
|---|---|---|
| Main / render | `App::Run` in `src/main.cpp` | Window messages, UI, and **all** D3D11 work. Waits on the capture event with `MsgWaitForMultipleObjectsEx`. |
| Capture | Media Foundation source reader in `src/Capture.cpp` | Programs the UVC card to a mode (resolution, frame rate, format: Auto or the user's capture mode, `src/CaptureModes.h`), reads frames, keeps only the newest one (`LatestFrame`), signals the frame event. |
| Audio | `src/Audio.cpp` | HDMI audio passthrough (WASAPI). Can hold audio back to match frame generation (`src/AudioSync.h`). |
| Input | `src/InputManager.cpp` | Raw mouse/keyboard to controller state. |
| Remote Play | `src/RemotePlayClient.cpp` (chiaki core) | Sends controller state to the PS5. Video from Remote Play is dropped undecoded. |
| Log writer | `src/Log.cpp` | Drains the in-memory log ring to disk ~4x a second (below-normal priority). |
| Crash reporter / watchdog | `src/CrashHandler.cpp` | Idle until a crash; the watchdog checks the UI thread heartbeat once a second. See [DIAGNOSTICS.md](DIAGNOSTICS.md). |

## Frame path (Windows)

```
UVC card ──MF──▶ Capture thread ──LatestFrame (1 slot, newest wins)──▶ frame event
                                                                         │
main thread: OnFrameReady() ── TryConsume ──▶ D3DRenderer::Render(frame) │
                                                                         ▼
  1. EnsureTextures      (re)creates planes + rgbTexture_ on format change, calls ResetVideo()
  2. cadence_.Next       built-in 30-in-60 interpolation scheduling (FrameGeneration.h);
                         keeps the previous converted frame when it will be compared
  3. CopyGpuFrame/Upload NV12 / YUY2 / BGRA into plane textures (GPU copy when MF decoded on GPU)
  4. Convert             YUV -> RGB into rgbTexture_   (BGRA8, capture resolution, SDR)
  5. MeasurePhase        luma change vs the previous capture frame -> 30 fps detector
                         (built-in interpolator, or IFrameGenStage::OnPhaseMeasurement for RIFE)
     GenerateMidpoint    built-in interpolation, only in front of new game frames
  6. IUpscaleStage       ◀── NIRE hook (experimental, null by default)
  7. IFrameGenStage      ◀── RIFE hook (experimental, null by default)
  8. Present             letterbox + sharpen or FSR 1 EASU (present shader) + D2D UI, then
                         IDXGISwapChain::Present (tearing allowed when V-Sync is off)
```

Latency stats come from two clocks in `OnFrameReady`: card timestamp to app
receive (`usbMs`) and app receive to `Present` returned (`appMs`). The UI shows
both; the overlay adds a 60 s sparkline.

There is **no frame queue**: if the main thread is busy, the capture thread
overwrites the slot and the drop counter goes up. Experimental stages must keep
that property (process the newest frame, never build a backlog).

## Existing picture features

| Feature | Where | Notes |
|---|---|---|
| Sharpening | `psPresent_` shader in `Renderer.cpp` | Off / Low / Medium / High. |
| FSR 1 EASU | `psPresent_` shader + `third_party/fsr1` | Spatial, only when the image is enlarged. F6. |
| 30-in-60 interpolation | `FrameGeneration.h` (`FrameGenerationCadence`) + `MeasurePhase()` / `psPhaseDiff_` + `GenerateMidpoint()` + `psMotion_` / `psMidpoint_` | Block-motion shader, no AI. Detects 30 fps content inside a 59.94/60 Hz signal with the detector shared with RIFE (`FramePhase.h`); 60 fps content passes through. F7. Bypassed while any experimental stage is set. |
| Colour range | `MakeYuvParams` | Auto / full / limited. |

## Experimental stages

All shared types are in `src/experimental/ExperimentalStage.h`:

- `StageFrame`: one GPU image (`ID3D11Texture2D*` + SRV, size, capture
  sequence, receive time). The producer owns it until it is called again.
- `IUpscaleStage::Process(context, input, output)`: called once per new frame
  right after step 4. Return `false` to pass the frame through.
- `IFrameGenStage::OnFrame(context, current, present)`: called once per new
  real frame after the upscaler. It may present generated frames through
  `present` and decide when the real frame goes out; return `false` to let the
  renderer present `current` normally.
- `IFrameGenStage::PacingTimer()` / `OnPacingTimer()`: optional waitable
  timer. When non-null, the main loop waits on it next to the capture event
  and calls `D3DRenderer::OnPacingTimer()` when it fires. Use it for timed
  presents of generated frames; with tearing on, back-to-back presents are
  useless.
- `IFrameGenStage::WorkEvent()` / `OnWorkDone()`: optional auto-reset event
  a stage's worker thread signals when background GPU work finishes. The main
  loop waits on it as well and calls `D3DRenderer::OnFrameGenWorkDone()`, so
  the stage can present a result without the render thread ever waiting for
  the GPU. RIFE uses it (`src/experimental/rife/RifeAsync.h`); the worker maps
  only stage-owned textures, and the render thread only reuses one after
  every job that reads it has finished. Multithread protection alone does
  not make CUDA interop safe next to the render thread: the NVIDIA driver uses
  the immediate context inside `cudaGraphicsMapResources` / `Unmap` /
  `Register` / `Unregister` without taking the D3D11 lock, and the race
  corrupted the context and hung the GPU in v1.0.1 (TDR,
  `DXGI_ERROR_DEVICE_HUNG`). Every interop call therefore goes through
  `dvtrt::RegisteredTexture` / `MappedTextures`, which hold the device's
  `ID3D11Multithread` lock around it (`src/experimental/trt/D3D11ApiLock.h`);
  `tests/D3D11InteropLockTests.cpp` fails if a call bypasses them.
- `IFrameGenStage::WantsPhaseMeasurements()` / `OnPhaseMeasurement()`:
  while the stage asks for it, the renderer compares each capture frame with
  the previous one (`MeasurePhase`, D3D11, before any upscale stage) and
  reports the mean luma change a few frames later. RIFE uses it for 30-in-60
  detection instead of running its own measurement on the worker.
- `StageStatus`: what the UI shows (state, detail, backend, engine state,
  median / P95 / P99 ms, processed / dropped, VRAM, in/out size).
- `StageTimer<N>`: fixed-size rolling window that computes the percentiles.

Per feature:

| | NIRE | RIFE |
|---|---|---|
| Settings struct | `src/experimental/nire/NireSettings.h` | `src/experimental/rife/RifeSettings.h` |
| Factory | `nire/NireStage.h`: `NireBackendAvailable()`, `CreateNireStage()` returning `INireStage` | `rife/RifeStage.h`: `RifeBackendAvailable()`, `CreateRifeStage()` returning `IRifeStage` |
| Stub (default build) | `nire/NireStub.cpp` | `rife/RifeStub.cpp` |
| CMake option | `DIRECTVIEW_ENABLE_NIRE` (OFF) | `DIRECTVIEW_ENABLE_RIFE` (OFF) |
| Backend hook-in | `src/experimental/nire/nire.cmake` appends to `PS5DV_EXPERIMENTAL_SRC` / `PS5DV_EXPERIMENTAL_LIBS` | `src/experimental/rife/rife.cmake`, same lists |
| Renderer setter | `D3DRenderer::SetUpscaleStage` | `D3DRenderer::SetFrameGenStage` |
| Engine cache + build (shared with the GPU self-check) | `nire/NireEngineCache.h` | `rife/RifeBackend.h`: `EngineCachePath()`, `BuildTensorRtEngine()` |

The GPU self-check (`src/experimental/selfcheck/`, `PS5DirectView-SelfCheck.exe`,
[GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)) builds and times both stages' default
engines through those same functions, so it fills the app's engine cache.

Lifecycle, all on the main thread (`App::ApplyExperimental` in `main.cpp`):

1. The user flips a switch or changes an option in the Experimental tab; the
   UI emits `UiCommand::ExperimentalChanged` (or `ChooseEngineFile` /
   `ClearEngineFile` with index 0 = NIRE, 1 = RIFE).
2. If the stage exists, `Configure(settings)` is tried first. Returning
   `false` means "needs a new engine": the app destroys the stage and calls the
   factory again.
3. If the factory returns null, its `error` string is shown in the tab and the
   switch turns back off. Nothing falls back silently.
4. `ResetVideo()` (device change, resolution change, capture restart, a new
   capture mode) calls `Reset()` on both stages. **`rgbTexture_` is recreated
   at that point**, so any CUDA/D3D11 interop registration must be redone.
   When the capture size changes (`App::OnCaptureSizeChanged`), a stage running
   its default model is created again so it picks the default for the new size.
5. Stages are owned by the renderer and destroyed before the D3D11 device.

Persistence: options live in `HKCU\Software\PS5DirectView` as `Nire*` and
`Rife*` values (`LoadSettings` / `SaveSettings` in `main.cpp`). The `enabled`
switches are not saved, so an experimental stage that crashes can never trap
the app at startup.

UI: `Ui::DrawExperimentalTab` in `src/Ui.cpp` renders a status card
(`Ui::StageCard`), the switch, the engine file row and the options for each
feature. To add an option: add the field to the settings struct (with a
`Clamp()` rule), save/load it in `main.cpp`, and add one row in that tab.

## Constraints worth knowing

- **Everything after step 4 is 8-bit SDR BGRA, and that is deliberate.** HDR is
  out of scope for this build (owner's decision, 2026-11-30) because it costs
  latency and complexity. Stages must not add HDR paths or conversions.
- **Capture resolution is set by the card**, not by the PS5 output. Common
  MS2109/MS2130 cards deliver at most 1080p60 (4K input is downscaled in the
  card). NIRE's 1440p input target needs a card that actually outputs 1440p.
  The user picks among the card's own modes in Settings > Video & audio >
  Capture mode (registry `CaptureWidth`, `CaptureHeight`, `CaptureFps` in
  frames per 1000 s; 0 = Auto). `Negotiate` in `Capture.cpp` tries the matching
  modes first and falls back to the rest, and the fallback is shown in the UI.
- **Frame budget**: at 60 fps the whole path has 16.7 ms. Anything a stage
  adds shows up in `appMs` on the overlay. Measure on the real GPU; report
  median / P95 / P99, not averages.
- The renderer is D3D11 on one immediate context. CUDA work must synchronise
  with it explicitly (keyed mutex or CUDA-D3D11 interop map/unmap), never with
  CPU readbacks, and interop calls must hold the D3D11 API lock (use
  `dvtrt::RegisteredTexture` / `MappedTextures`, never the CUDA calls directly).
