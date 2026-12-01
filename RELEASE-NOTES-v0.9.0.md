# PS5 DirectView v0.9.0 (pre-release)

> **Pre-release, superseded by v1.0.0.** This is the first release
> candidate, built on 30 November 2026 as "v1.4.0" (commit e5563cd) and
> renamed v0.9.0 so that **v1.0.0 is the first full release**. v1.0.0 has
> everything here plus the GPU self-check, RIFE running off the render thread,
> the optional audio delay for RIFE, 30 fps detection for the built-in
> interpolator and the code-review fixes. Get v1.0.0 unless you need this exact
> build.

> **NIRE and RIFE have never run on a real NVIDIA GPU.** They are compiled with
> CUDA 13.5 and TensorRT 11.5 and pass their CPU-side tests, but the build
> machines have no GPU, so there are no speed or latency measurements. Both
> start switched off. The log (F9) records what happened if one fails.

## Downloads

| File | For |
|---|---|
| `PS5DirectView-v0.9.0-windows-x64-nvidia.zip` | NVIDIA GTX 16 / RTX 20 or newer (RTX 30, 40, 50), driver R580 or newer. NIRE + RIFE, the TensorRT 11.5 runtime and the models. |
| `PS5DirectView-v0.9.0-windows-x64.zip` | Any other PC. The same app without NIRE and RIFE. |

Each zip has a `.sha256` file next to it. Windows 10 or 11, x64.

## What's in it (new since v0.8.0)

- **RIFE frame generation** in TensorRT: 30 fps to 60, and 60 to 120 on a
  120 Hz+ display, any RIFE 4.x model (4.6 and 4.13 to 4.26, lite and heavy),
  even pacing ("Smooth" or "Low latency"), still HUD kept from the real frames.
- **NIRE upscaler**: DirectView's own NIRE models or any ONNX upscaler, fitted
  to 4K.
- **Models included** (NVIDIA download): a default RIFE model and NIRE upscaler
  picked for your GPU, plus 12 extras to choose by hand (docs/MODELS.md).
- F10 hides the whole overlay; session logs, crash dumps and hang reports
  (F9 opens the folder).
- **Windows only.** The macOS port was removed.

The full list is in the v1.0.0 release notes.
