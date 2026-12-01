# RIFE frame generation (experimental)

"No Context FG": DirectView's own capture feeds RIFE 4.x on the GPU and the
generated frames go out through DirectView's own renderer. One app, no
VapourSynth, no virtual camera, no second program.

It lives in **Settings → Experimental → Frame generation → RIFE**, next to the
original shader 30-in-60 interpolator, which is kept as the default and as the
fallback. Only one of the two runs at a time.

> **Status: built for Windows and unit-tested, not yet run on an NVIDIA GPU.**
> Nothing in this document is a measured GPU result. The numbers that matter
> (inference ms, capture-to-display latency, steady output) have to come from
> your PC; section 9 says how to get them, and the log has what is needed to
> debug a bad run (section 6).

## 1. What runs where

```
PS5 ─HDMI─▶ capture card ─USB─▶ Media Foundation (capture thread, newest frame only)
                                   │
main thread: D3DRenderer::Render ──┤ NV12/YUY2 → BGRA8 on the GPU (rgbTexture_)
                                   │ 50/60/100/120 Hz capture: luma change vs the previous
                                   │ capture frame (D3D11 PSPhaseDiff, before NIRE) → phase detector
                                   ▼
RifeStage::OnFrame (src/experimental/rife/RifeStage.cpp)
  map rgbTexture_, previous frame, output texture into CUDA   (D3D11 interop, no CPU copy)
  RifePackPair      BGRA8 → two padded [1,3,H,W] RGB tensors (edge replicated)
  RifeSceneDiff     cheap luma difference, for the scene-cut fallback
  TensorRT enqueueV3 (or ONNX Runtime CUDA)   RIFE 4.x, t = 0.5
  RifeUnpackMid     midpoint → output texture, still pixels (HUD) kept from the real frames
  unmap             orders the CUDA work before D3D11 uses the texture
  present(midpoint) and present(real frame) on the pacing schedule (waitable timer)
                                   ▼
D3DRenderer::Present: letterbox, sharpen / FSR 1, Direct2D UI, swap chain
```

Frame data never leaves the GPU. The only CPU readbacks are one 8-byte number
per generated frame (the scene-difference sum) and, on a 50/60/100/120 Hz
capture, the renderer's tiny phase measurement (one float per 64x64 pixels,
read a few frames later without waiting). The phase is measured on the
capture frame before NIRE, so the RIFE worker only ever runs interpolation
jobs and a NIRE frame repeated while NIRE is busy can't look like a repeated
game frame.

## 2. Models

Any RIFE 4.x model that `tools/rife/export_onnx.py` exports works. One `.onnx`
file serves every capture size: DirectView builds one TensorRT engine per
padded capture size on your GPU the first time and caches it.

| `--model` | Notes | Compute at 1080p, flow 1.0 / 0.5 | Pads to |
|---|---|---|---|
| `4.6` | older design, no feature encoder | 88 / 22 GMAC | 32 (64) |
| `4.13`, `4.14`, `4.15`, `4.17`, `4.18`, `4.19`, `4.24` | feature encoder, 4 blocks | 116 / 47 GMAC | 32 (64) |
| `4.15-lite`, `4.16-lite`, `4.17-lite` | | 55 / 18 GMAC | 32 (64) |
| `4.20` | wider first block | 127 / 50 GMAC | 32 (64) |
| `4.21`, `4.22`, `4.23` | features handed from block to block | 121 / 48 GMAC | 32 (64) |
| `4.22-lite` | | 53 / 18 GMAC | 32 (64) |
| `4.25-lite` | lightest | 24 / 13 GMAC | 128 (256 at flow 0.5) |
| `4.25` | 5 blocks | 46 / 17 GMAC | 64 (128) |
| `4.26` | upstream's general recommendation | 46 / 17 GMAC | 64 (128) |
| `4.25-heavy` | heaviest, wider blocks | 147 / 44 GMAC | 64 (128) |
| `4.26-heavy` | wider encoder | 53 / 22 GMAC | 64 (128) |

The compute column is multiply-accumulates counted with PyTorch's FLOP
counter on the exported network at 1920x1080 padded (GridSample not counted).
It is a guide to relative cost, not a GPU time: memory traffic and TensorRT
tactics decide the real ms, and 2560x1440 costs about 1.8 times as much.
Which model is the default for which GPU is decided by benchmarking, not by
this table. Every version in the table was checked against vs-rife's own
network (`tools/rife/test_vsrife_parity.py`): same output to within 1e-5,
with random weights for every version and with the official weights for every
shipped one.

**Shipped models.** The NVIDIA download has 11 of these in `models\rife`, all
FP16 at flow 1.0: the defaults 4.25 lite, 4.25 and 4.25 heavy, and eight
extras to pick by hand (4.6, 4.15 lite, 4.17 lite, 4.18, 4.22 lite, 4.22,
4.26, 4.26 heavy). Their scores are in [MODELS.md](MODELS.md).

**Default model.** With no file chosen, DirectView picks the default for your
GPU and frame size from `models\manifest.json` next to the exe: RIFE 4.25 lite
on GTX 16 / RTX 20 and small RTX 30 cards, RIFE 4.25 on RTX 30, RIFE 4.25 heavy
on RTX 40 / 50 up to 1080p, one step lighter on bigger frames. The benchmark
behind those picks, the GPU classes and how to make your own model the default
are in [MODELS.md](MODELS.md).

### 2.1 Use your own RIFE model

The runtime does not hard-code a model. It accepts any ONNX file with:

* inputs `img0` and `img1`, `[1,3,H,W]`, RGB in 0..1, FP16 or FP32, H and W a
  multiple of the pad multiple (dynamic H/W, or fixed);
* optionally `timestep`, `[1,1,1,1]`, same type (DirectView writes 0.5);
* output `mid`, `[1,3,H,W]`, same type, the frame halfway between;
* a sidecar `<model>.onnx.json` next to it:

```json
{
  "format": 2,
  "model": "rife-v4.26",
  "display_name": "RIFE 4.26",
  "precision": "fp16",
  "scale": 1.0,
  "dynamic": true,
  "pad_multiple": 64,
  "timestep_input": "timestep"
}
```

`model` must be `rife-v4.<n>` with an optional `-lite`/`-heavy` suffix.
`precision` is `fp16` or `fp32`, `scale` is the flow scale it was exported
with (1.0, 0.5 or 0.25). Without `timestep_input`, `"timestep": 0.5` must say
the timestep is baked in. A fixed-size export (`"dynamic": false`) also needs
`"capture": [w, h]` and `"padded": [w, h]`, and only runs at that capture
size. Unknown keys are ignored, so a catalog can keep its own fields in the
same file. Format 1 sidecars (the first RIFE 4.26 exports) still load.

The easiest way to get all of this right is to train or fine-tune with the
Practical-RIFE code and export the `.pkl` with `export_onnx.py`; any of the
architectures above loads strictly, and a checkpoint for another version is
refused with the version it looks like.

## 3. Cadences

DirectView reads the capture rate and the refresh rate of the monitor showing
it, and only generates frames the display can show.

| Capture | Display | What RIFE does |
|---|---|---|
| 24–30 fps (1440p30, 1080p30...) | ≥ 2x the capture | Every capture frame is a new picture: 30 in, 60 out. |
| 50/60 Hz carrying a 25/30 fps game | ≥ the capture | Measures which capture frames bring new content (each game frame arrives twice) and replaces the repeat with a generated frame: 30 game fps → 60. |
| 50/60 Hz carrying a 50/60 fps game | ≥ 2x (120 Hz+) | Doubles it: 60 → 120. On a 60 Hz display it is passed through. |
| 100/120 Hz | ≥ the capture (60-in-120) or ≥ 2x | Same two rules at the higher rate. |
| a still picture, or anything else | | Pass-through, and the Experimental tab says why. |

Latest-frame rule: nothing is queued. If frame N+1 arrives while N's real
present is still pending, N is shown immediately and N+1 is processed. A
midpoint that is ready later than 90% of the half interval is skipped (the
real frame is shown) instead of pushing every later frame late. A gap in the
capture sequence or a scene cut shows the real frame with no midpoint.

## 4. Pacing and latency, honestly

RIFE needs both real frames before it can make the one between them, so every
real frame waits. **Pacing** in the RIFE card picks how:

* **Smooth** (default): output frames are evenly spaced. The midpoint between
  N-1 and N is shown at *arrival of N + D*, the real frame N at
  *arrival of N + D + half an input interval*, where D is the 90th percentile
  of recent RIFE time + 1 ms (capped at 90% of the half interval). Even spacing
  is what makes 2x look like 60 fps rather than judder.
* **Low latency**: the midpoint is shown as soon as RIFE finishes, the real
  frame half an interval after arrival. Real frames wait D less, at the cost of
  uneven spacing when RIFE time varies.

Either way the half interval (16.7 ms at 30 fps, 8.3 ms at 60 fps) is the
unavoidable frame-pairing delay of interpolation, on top of the capture
card's own USB delay. Controls still respond at the game's real frame rate.
The RIFE card shows how long real frames wait right now ("Real frames wait ~N
ms"). If responsiveness matters more than smoothness, turn RIFE off.

**Where the work runs.** RIFE inference does not block the render thread. The
render thread copies each new picture into RIFE's own textures (a GPU copy)
and hands the pair to a worker thread, which runs pack, inference and unpack
on the GPU and waits for it. Meanwhile the main loop keeps presenting, drawing
the UI and taking capture frames; when the worker finishes, it signals an event
the main loop waits on, and the midpoint is scheduled as above. If the result
is not ready by the deadline (90% of the half interval after the picture
arrived), the real frame goes out without it and the midpoint counts as
late; a slow GPU therefore costs generated frames, never real-frame delay
beyond that budget. The `fg` figure in the log's "render avg" line is only
the render thread's share (copies and scheduling); RIFE's GPU time is the
p50/p95/p99 in the RIFE card. The stage holds 8 frame-sized textures (about
15 MB each at 1440p) so the GPU and the render thread never touch the same one at the same time.

### 4.1 Delay audio to match

Because real frames wait, the HDMI audio passthrough would otherwise play
ahead of the picture. **Delay audio to match** in the RIFE card (off by
default, saved as `RifeSyncAudio`) holds the audio back by the same amount:

* The delay is what the pacer reports as the real-frame wait (half an input
  interval, plus D with Smooth pacing), only while RIFE is generating. It
  is re-read once a second, applied in 0.5 ms steps, and changes under 2 ms
  are ignored.
* It rises at once, but only drops after the lower value has held for 4 s,
  so a still scene or a short pass-through doesn't move the audio back and
  forth. Switching the option or RIFE off removes it at once.
* Each change is one splice in the audio stream with 3 ms fades (silence
  inserted when the delay grows, audio cut when it shrinks), never a click
  or a hard skip. The jitter cushion and latency ceiling of the passthrough
  ignore the held-back part, so the delay doesn't trigger skips.
* The audio status line shows it: "(~N ms, 16.7 ms frame-gen sync)". The
  log has one `audio` line per change ("Frame-generation sync: audio
  delayed by N ms").

The logic lives in `src/AudioSync.h` and is covered by `AudioSyncTests`.
It is not measured on a real card yet: check lip sync and the status line
on your PC (section 9).

## 5. Quality features

* **Keep still HUD sharp** (on by default): where the two real frames do not
  change in a pixel's 3x3 neighbourhood (largest channel difference ≤ 4/255,
  fully RIFE at ≥ 12/255), the generated frame keeps the real frames' pixels
  instead of RIFE's estimate. This stops HUD text, subtitles, crosshairs and
  minimaps from wobbling or ghosting while the scene behind them moves. The
  thresholds are starting values for uncompressed HDMI capture; noisier
  sources may need higher ones.
* **Scene-change fallback** (on by default): a mean luma change above 38/255
  between the pair shows the real frame with no midpoint. Starting value.
* Edge-replicated padding (as upstream does) so the borders of the picture
  aren't pulled toward black.

## 6. Logs

Everything goes to the session log in `%LOCALAPPDATA%\PS5DirectView\logs\` (F9 opens
the folder; docs/DIAGNOSTICS.md has the details).
For a RIFE run the useful lines are, in order:

* `Stage ready on <GPU> (<SMs>, <VRAM>)`: pacing, HUD protection, scene fallback.
* `Model <file>: RIFE 4.25 Lite, FP16, flow 1.0 (id, format, size, timestep, pad multiple)`.
* `No cached engine for WxH: building ...`, `Engine for WxH ready after N s`
  (or `failed after N s` with TensorRT's reason), `Backend ready: ... stage
  VRAM ~N MB, N MB free`.
* `Display refresh: N Hz` (from the renderer) and `Capture N fps, display N Hz:
  <cadence>` each time the cadence changes, with the pass-through reason.
* `First generated frame: N ms GPU at WxH (padded WxH), off the render thread`.
* Every 30 s: generated / late / skipped / cuts, GPU p50/p95/p99, midpoint and
  real-frame delay, capture fps and display Hz.

A cached engine that no longer loads (driver or TensorRT update, damaged
file) is renamed to `.bad` and rebuilt once, with a warning in the log.

## 7. Setting it up on your PC

### 7.1 Check the capture format first

Many USB 3.0 cards (MS2130-class) advertise 1440p or 4K *input* but deliver at
most 1080p60 over USB. Open the capture info in DirectView and note the exact
size and fps Windows negotiated; section 3 says what RIFE does with it.

### 7.2 Export a model (one time, any PC with Python 3.10+)

Only needed for a version or flow scale that isn't in `models\rife` already
(section 2).

```
cd tools\rife
python -m pip install -r requirements.txt
python download_weights.py --model 4.26
python export_onnx.py --model 4.26 --checkpoint models\flownet_v4.26.pkl --output models\rife_v4.26_fp16.onnx
python validate_onnx.py --checkpoint models\flownet_v4.26.pkl --onnx models\rife_v4.26_fp16.onnx
```

* `--model`: one of the names in section 2 (vs-rife spellings such as
  `4.25.lite` work too). `download_weights.py --model all` gets every one.
* `--scale 0.5` halves the flow resolution: faster, a little less accurate on
  fine motion. Upstream recommends 0.5 for 4K.
* `--precision fp16` (default) is the fast path. TensorRT 11 builds strongly
  typed networks, so the engine precision is the ONNX precision. The warp
  (GridSample) is always FP32 inside the graph, because FP16 normalised
  coordinates are only accurate to about 0.6 px at 2560 px wide.
* The `.onnx.json` sidecar is written next to the model (section 2.1).
  DirectView refuses a file exported with `--random-weights` (test only) and
  says why.
* `validate_onnx.py` compares PyTorch and ONNX Runtime at two sizes (or on two
  real frames with `--frames a.png b.png`) and fails below 35 dB (FP16).
* `test_export.py` is the toolchain's own test (all versions, both
  precisions, random weights); it needs no download.
  `test_vsrife_parity.py --vsrife <vs-rife checkout>` compares every version
  with vs-rife's networks (add `--weights <folder>` for the official files).

### 7.3 Build DirectView with RIFE

Skip this with the NVIDIA download: it has RIFE built in and brings the
TensorRT DLLs. Building yourself is only for changing the code. Install, then
point CMake at them:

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

### 7.4 First run

Experimental → RIFE: pick the `.onnx` (or leave it empty to use the default
model for your GPU, [MODELS.md](MODELS.md)), choose backend TensorRT, switch
it on. The first time at a capture size on a GPU, DirectView builds the TensorRT engine in the
background (the card says "First run at WxH ... building the TensorRT engine
(N s so far)"; expect minutes, frames pass through meanwhile) and caches it
in `%LOCALAPPDATA%\PS5DirectView\rife\`. The cache name contains the GPU,
compute capability, TensorRT version, the ONNX file's size and date and the
padded size, so a
driver/TensorRT upgrade, a new export or a new capture size builds a new one.
All RIFE models and sizes share one TensorRT timing cache per GPU in the same
folder, so layers already timed for another model or size aren't timed again
and later builds are quicker.
Switching RIFE off and on during a build joins the running build.

## 8. Backends

| Backend | What it is | Precision |
|---|---|---|
| TensorRT (preferred) | Engine built on your GPU from the ONNX for the exact padded capture size; `enqueueV3` on a CUDA stream, replayed as a CUDA graph from the second run (one launch per frame; `DIRECTVIEW_TRT_CUDA_GRAPH=0` turns that off). | From the export (FP16 recommended, FP32 for reference) |
| CUDA (ONNX) | ONNX Runtime CUDA execution provider on the same CUDA stream with I/O bound to the same device buffers. Same model, no TensorRT. Only in your own build with `-DONNXRUNTIME_ROOT`; the NVIDIA download is TensorRT only. | From the export |
| Built-in 30-in-60 | The original shader block-matching interpolator (no AI). | — |

RIFE never runs on the CPU. If a backend fails, the tab shows the reason and
switches RIFE off; nothing falls back silently.

## 9. What to measure (not done yet)

Items 3 and 4 (engine build, VRAM, GPU time per model against the 15 / 7.5 ms
budgets) are one command: `PS5DirectView-SelfCheck.exe` in the DirectView
folder writes a report with them ([GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)).
The rest needs a real signal.

Run with a real PS5 signal at your target mode and report median / P95 / P99:

1. **Model export check**: `validate_onnx.py` (PyTorch vs ONNX) passes.
2. **TensorRT vs reference**: `validate_onnx.py --provider CUDAExecutionProvider`
   with two real captured PNGs (`--frames a.png b.png`) and visually compare
   `mid_torch.png` / `mid_onnx.png`.
3. **Engine build**: does it build on SM 7.5, how long, how much VRAM (the log
   and the card show the stage's VRAM delta).
4. **RIFE GPU time** (RIFE card, median / P95 / P99) per model at flow 1.0 and
   0.5. Every midpoint is shown only while P90 stays under 90% of half the
   input interval: ~15 ms at 30 fps input, ~7.5 ms for 60 → 120.
5. **Late / skipped midpoints** over a 30-minute session, Smooth and Low latency.
6. **Capture-to-display latency**: film the PS5's own output and DirectView
   side by side at 240 fps (or use a photodiode). RIFE off, Smooth, Low
   latency. This is the number that matters; inference time alone is not
   latency.
7. HUD protection on/off on a game with a static HUD over a moving scene.
8. GPU power, clocks and utilisation (`nvidia-smi dmon -s pucm`), and CPU use.
9. **Lip sync** with Delay audio to match on and off: in the same 240 fps
   recording, a clap or a muzzle flash with its sound. With it on, sound and
   picture should line up within a few ms; listen for any click when the
   delay changes (switching pacing moves it by the RIFE time).

If the GPU time is too high: a Lite model, then flow scale 0.5, then a lower
capture resolution.

## 10. Known limits and follow-ups

* Only 2x (one generated frame per real frame, t = 0.5). The multiplier
  option shows 2x only.
* The phase detector and scene-cut thresholds are starting values; tune them
  with real footage.
* The 30-in-60 phase detector (`src/FramePhase.h`) and its measurement
  (`D3DRenderer::MeasurePhase`) are shared with the built-in shader
  interpolator, so threshold changes affect both.
* SDR only: everything after YUV→RGB is 8-bit BGRA (see docs/ARCHITECTURE.md).
* Compiled, not run: the NVIDIA release build (`.github/workflows/release.yml`)
  compiles all of the RIFE code, D3D11 interop included, with MSVC (Visual
  Studio 2022) and nvcc 13.5 against TensorRT 11.5, with CUDA kernels for
  `sm_75`, `sm_86`, `sm_89` and `sm_120` (plus PTX for newer GPUs), and runs
  the CPU-side tests; it first did so on 30 November 2026. None of it has run
  on a GPU yet.
* The ONNX Runtime (CUDA) backend is not in the release build and has never
  been compiled: it needs the ONNX Runtime headers (`-DONNXRUNTIME_ROOT`).
* Audio follows the frame-pairing delay only with **Delay audio to match**
  on (section 4.1). The built-in 30-in-60 shader interpolator doesn't
  report a delay, so audio isn't delayed for it.

## 11. What came from where (licences)

| Project | Licence | Used |
|---|---|---|
| [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) | MIT | RIFE 4.6 and 4.13–4.26 models and weights (`flownet_v4.*.pkl`); 11 ship as FP16 ONNX in the NVIDIA download. |
| [vs-rife](https://github.com/HolyWu/vs-rife) 5.7.0 | MIT | IFNet architecture table and modules adapted in `tools/rife/ifnet.py`; weight mirror URL. Notices in `third_party/rife/LICENSE`. |
| [capture-smooth](https://github.com/d3Ita/capture-smooth) | MIT | Ideas only (latest-frame pacing, drop late frames, half-res flow option). No code: it is Python/PyTorch, DirectView is C++. |
| [vs-mlrt](https://github.com/AmusementClub/vs-mlrt) | GPL-3.0 | Not used. Its TensorRT approach (engine per GPU, FP16) is the same idea; no code or models copied. |
| [realtime-RIFE-portable](https://github.com/We0M/realtime-RIFE-portable) | none | A setup guide for MPV + VapourSynth + vs-mlrt; nothing to integrate. |
| [SmoovPlay](https://github.com/smoovplay/smoovplay) | MIT | Not used (Remote Play stream + Python pipeline). |
| [FrameMeld](https://github.com/Luxbane/FrameMeld) | MIT | Not used (offline video tool). |
| [Real-Video-Enhancer](https://github.com/sovcha/real-video-enhancer) | AGPL-3.0 | Not used. |
| [AIFrameEngine](https://github.com/JacobMathewCS/AIFrameEngine) | none declared | Not used: no licence means no permission to copy. |
| [SmoothMyVideo](https://github.com/flowreen/SmoothMyVideo) | MIT | Not used. |

DirectView itself is AGPL-3.0; MIT code and weights are compatible with it.
TensorRT, CUDA and ONNX Runtime are not in this repository. The NVIDIA release
zip includes TensorRT's runtime DLLs, redistributed unmodified under NVIDIA's
TensorRT licence (`TensorRT-NOTICE.txt`), with the CUDA runtime linked in;
ONNX Runtime is not included (the release build is TensorRT only).
