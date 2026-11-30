# RIFE 4.26 frame generation (experimental)

"No Context FG": DirectView's own capture feeds RIFE v4.26 on the GPU and the
generated frames go out through DirectView's own renderer. One app, no
VapourSynth, no virtual camera, no second program.

It lives in **Settings → Experimental → Frame generation → RIFE frame
generation**, next to the original shader 30-in-60 interpolator, which is kept
as the default and as the fallback. Only one of the two runs at a time.

> **Status: built and unit-tested in CI/Linux, not yet run on an RTX 2070
> Super.** Nothing in this document is a measured GPU result. The numbers
> that matter (inference ms, capture-to-display latency, stable 60 fps) have
> to come from your PC; section 6 says how to get them.

## 1. What runs where

```
PS5 ─HDMI─▶ capture card ─USB─▶ Media Foundation (capture thread, newest frame only)
                                   │
main thread: D3DRenderer::Render ──┤ NV12/YUY2 → BGRA8 on the GPU (rgbTexture_)
                                   ▼
RifeStage::OnFrame (src/experimental/rife/RifeStage.cpp)
  map rgbTexture_, previous frame, output texture into CUDA   (D3D11 interop, no CPU copy)
  RifePackPair      BGRA8 → two padded [1,3,H,W] FP16 tensors (edge replicated)
  RifeSceneDiff     cheap luma difference, for the scene-cut fallback
  TensorRT enqueueV3 (or ONNX Runtime CUDA)   RIFE v4.26, t = 0.5
  UnpackNchwToBgra8 midpoint → output texture
  unmap             orders the CUDA work before D3D11 uses the texture
  present(midpoint) now, present(real frame) half an interval later (waitable timer)
                                   ▼
D3DRenderer::Present: letterbox, sharpen / FSR 1, Direct2D UI, swap chain
```

Frame data never leaves the GPU. The only CPU readback is one 8-byte number
(the scene-difference sum).

## 2. Cadences it supports

| Capture reports | What RIFE does |
|---|---|
| ~30 fps (29–31), e.g. 1440p30 | On each real frame N: build mid(N-1, N), show it at once, show N half an input interval later. 30 in, 60 out. |
| ~60 fps carrying 30 fps content | Measures which capture frames bring new content (each game frame arrives twice), shows the midpoint on the new frame and the real image on its duplicate one tick later. A static picture or a real 60 fps game is detected and passed through. |
| anything else | Pass-through, and the Experimental tab says why. |

Latest-frame rule: nothing is queued. If frame N+1 arrives while N's real
present is still pending, N is shown immediately and N+1 is processed. A
midpoint that is ready later than 90% of the half interval is dropped (the
real frame is shown) instead of pushing every later frame late. A gap in the
capture sequence or a scene cut shows the real frame with no midpoint.

## 3. Latency, honestly

RIFE needs both real frames before it can make the one between them. So:

* The **midpoint** between N-1 and N appears at *arrival of N + RIFE time*.
* The **real frame N** appears at *arrival of N + half an input interval*
  (16.7 ms at 30 fps), so output frames are evenly spaced.

That half interval is the unavoidable frame-pairing delay of interpolation.
It is added on top of the capture card's own USB delay. RIFE time does not
add to it as long as RIFE finishes inside the half interval. Controls still
respond at the game's real 30 fps. If responsiveness matters more than
smoothness, turn RIFE off. (`RifePacer` also has a low-latency mode that shows
the real frame right after the midpoint; it is not in the UI yet.)

The overlay's `appMs` and the Experimental tab's RIFE card show the stage's
GPU time as median / P95 / P99, generated count, dropped midpoints, late
midpoints, scene cuts and the frame-pairing delay.

## 4. Setting it up on your PC

### 4.1 Check the capture format first

RIFE's 30→60 path needs the card to really deliver 30 fps, or 60 Hz with a 30
fps game. Many USB 3.0 cards (MS2130-class) advertise 1440p or 4K *input* but
deliver at most 1080p60 over USB. Open the capture info in DirectView and note
the exact size and fps Windows negotiated. That size is what you export for.

### 4.2 Export the model (one time, any PC with Python 3.10+)

```
cd tools\rife
python -m pip install -r requirements.txt
python download_weights.py
python export_onnx.py --checkpoint models\flownet_v4.26.pkl --width 2560 --height 1440 ^
       --scale 1.0 --precision fp16 --output models\rife_v4.26_2560x1440_s1.0_fp16.onnx
python validate_onnx.py --checkpoint models\flownet_v4.26.pkl --onnx models\rife_v4.26_2560x1440_s1.0_fp16.onnx
```

* `--width/--height`: the capture size from 4.1. The model is padded on the
  GPU to a multiple of 64 (scale 1.0) or 128 (scale 0.5): 1440 → 1472 rows.
* `--scale 0.5` halves the flow resolution: faster, a little less accurate on
  fine motion. Upstream recommends 0.5 for 4K.
* `--precision fp16` (default) is the fast path. TensorRT 11 builds strongly
  typed networks, so the engine precision is the ONNX precision. The warp
  (GridSample) is always FP32 inside the graph, because FP16 normalised
  coordinates are only accurate to about 0.6 px at 2560 px wide.
* A `.onnx.json` sidecar is written next to the model. DirectView refuses a
  file that is not RIFE v4.26, was exported with untrained test weights, or
  was exported for another capture size, and says which.

The Experimental tab's **Precision** and **Flow scale** must match the file
you pick; if they don't, the tab tells you instead of running something else.

### 4.3 Build DirectView with RIFE

Install, then point CMake at them:

* Visual Studio 2022 (MSVC x64), CMake 3.23+
* NVIDIA driver R580 or newer
* CUDA Toolkit 13.x (still supports Turing / SM 7.5)
* TensorRT 11.x for Windows / CUDA 13 (zip from NVIDIA). TensorRT 11.4/11.5
  list SM 7.5 as supported.
* Optional, for the CUDA fallback: ONNX Runtime GPU for Windows, built for the
  same CUDA major version as your toolkit.

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DDIRECTVIEW_ENABLE_RIFE=ON ^
      -DTENSORRT_ROOT=C:\SDK\TensorRT-11.x [-DONNXRUNTIME_ROOT=C:\SDK\onnxruntime-win-x64-gpu-1.x]
cmake --build build --config Release
```

Copy the TensorRT DLLs (`nvinfer_11.dll`, `nvonnxparser_11.dll`, and the
builder resource DLLs from the zip's `bin`/`lib`) next to `PS5DirectView.exe`;
for the CUDA fallback also `onnxruntime.dll` and `onnxruntime_providers_*.dll`.

Verify every version pairing against NVIDIA's TensorRT support matrix for your
exact driver before installing; they were taken from the TensorRT 11.5 headers
and docs, not from a run on your machine.

### 4.4 First run

Experimental → RIFE frame generation: pick the `.onnx`, choose backend
TensorRT, switch it on. The first time on a GPU, DirectView builds the
TensorRT engine in the background (the card says "Building TensorRT engine";
expect minutes, frames pass through meanwhile) and caches it in
`%LOCALAPPDATA%\PS5DirectView\rife\`. The cache name contains the GPU, compute
capability, TensorRT version and the ONNX size/time, so a driver/TensorRT
upgrade or a new export rebuilds it. A stale or foreign engine is refused with
a "rebuild on this PC" message, never loaded blindly.

## 5. Backends

| Backend | What it is | Precision |
|---|---|---|
| TensorRT (preferred) | Engine built on your GPU from the ONNX; `enqueueV3` on a CUDA stream. | From the export (FP16 recommended, FP32 for reference) |
| CUDA (ONNX) | ONNX Runtime CUDA execution provider on the same CUDA stream with I/O bound to the same device buffers. Same model, no TensorRT. | From the export |
| Built-in 30-in-60 | The original shader block-matching interpolator (no AI). | — |

RIFE never runs on the CPU. If a backend fails, the tab shows the reason and
switches RIFE off; nothing falls back silently.

## 6. What to measure on the RTX 2070 Super (not done yet)

Run with a real PS5 signal at your target mode and report median / P95 / P99:

1. **Model export check**: `validate_onnx.py` (PyTorch vs ONNX) passes.
2. **TensorRT vs reference**: `validate_onnx.py --provider CUDAExecutionProvider`
   with two real captured PNGs (`--frames a.png b.png`) and visually compare
   `mid_torch.png` / `mid_onnx.png`. An in-app TensorRT-vs-CUDA comparison is
   follow-up work.
3. **Engine build**: does it build on SM 7.5, how long, how much VRAM (the card
   shows the stage's VRAM delta).
4. **RIFE GPU time** (RIFE card, median / P95 / P99) at scale 1.0 and 0.5. Every
   midpoint is shown only while this stays under ~15 ms at 30 fps input.
5. **Dropped / late midpoints** over a 30-minute session.
6. **Capture-to-display latency**: film the PS5's own output and DirectView
   side by side at 240 fps (or use a photodiode). RIFE on vs off. This is the
   number that matters; inference time alone is not latency.
7. GPU power, clocks and utilisation (`nvidia-smi dmon -s pucm`), and CPU use.

If the GPU time is too high at 1440p, in order: flow scale 0.5, then a 1080p
capture/export.

## 7. Known limits and follow-ups

* Only 2x (one generated frame per real frame, t = 0.5). The multiplier
  option shows 2x only.
* Inference is synchronous on the render thread (the result decides what to
  present). Making it asynchronous with an event the main loop waits on would
  free the thread during inference; the capture thread is unaffected either
  way.
* The 60 Hz mode locks onto the new-content phase by measuring frame
  differences (`PhaseDetector` in `RifePacer.h`), so it cannot show a
  midpoint after the real frame it leads to. The built-in shader
  interpolator still uses a fixed phase. The thresholds are starting values.
* The scene-cut threshold (mean luma difference 38/255) is a starting value;
  tune it with real footage.
* SDR only: everything after YUV→RGB is 8-bit BGRA (see docs/ARCHITECTURE.md).
* Not verified here: the D3D11 interop files and the ONNX Runtime backend
  compile only with the Windows SDK / ONNX Runtime headers, which this
  environment does not have. The TensorRT backend and the CUDA kernels were
  compile-checked against TensorRT 11.5 headers and CUDA 13.5 (`sm_75`).
* Audio is not delayed to match the frame-pairing delay.

## 8. What came from where (licences)

| Project | Licence | Used |
|---|---|---|
| [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) | MIT | RIFE v4.26 model and weights (`flownet_v4.26.pkl`). |
| [vs-rife](https://github.com/HolyWu/vs-rife) 5.7.0 | MIT | IFNet v4.26 module code adapted in `tools/rife/ifnet_v4_26.py`; weight mirror URL. Notices in `third_party/rife/LICENSE`. |
| [capture-smooth](https://github.com/d3Ita/capture-smooth) | MIT | Ideas only (latest-frame pacing, drop late frames, half-res flow option). No code: it is Python/PyTorch, DirectView is C++. |
| [vs-mlrt](https://github.com/AmusementClub/vs-mlrt) | GPL-3.0 | Not used. Its TensorRT approach (engine per GPU, FP16) is the same idea; no code or models copied. |
| [realtime-RIFE-portable](https://github.com/We0M/realtime-RIFE-portable) | none | A setup guide for MPV + VapourSynth + vs-mlrt; nothing to integrate. |
| [SmoovPlay](https://github.com/smoovplay/smoovplay) | MIT | Not used (Remote Play stream + Python pipeline). |
| [FrameMeld](https://github.com/Luxbane/FrameMeld) | MIT | Not used (offline video tool). |
| [Real-Video-Enhancer](https://github.com/sovcha/real-video-enhancer) | AGPL-3.0 | Not used. |
| [AIFrameEngine](https://github.com/JacobMathewCS/AIFrameEngine) | none declared | Not used: no licence means no permission to copy. |
| [SmoothMyVideo](https://github.com/flowreen/SmoothMyVideo) | MIT | Not used. |

DirectView itself is AGPL-3.0; MIT code and weights are compatible with it.
TensorRT, CUDA and ONNX Runtime are linked from the SDKs you install and are
not redistributed in this repository.
