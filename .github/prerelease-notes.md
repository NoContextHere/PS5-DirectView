**Test build, not a stable release.** Built from commit @COMMIT@ by GitHub Actions. Windows x64 only.

## Which download?

| File | What's in it |
|---|---|
| `PS5DirectView-…-windows-x64-nvidia.zip` | Everything, **with NIRE and RIFE compiled in** (@SDK_VERSIONS@). The TensorRT DLLs are in the zip next to the exe. Packaged for an **RTX 20xx (Turing)** card such as the RTX 2070 Super, with NVIDIA driver **R580 or newer** for the NIRE/RIFE switches. The rest of the app runs without them. |
| `PS5DirectView-…-windows-x64.zip` | Standard build without NIRE/RIFE (the Experimental tab says "not in this build"). Use it if the NVIDIA build won't start. |

Unzip the whole folder somewhere (keep the DLLs next to `PS5DirectView.exe`) and run the exe. Windows SmartScreen may warn because the exe is unsigned: More info → Run anyway.

## What's new since v1.3.0

- Modern settings UI with an **Experimental** tab
- **NIRE** neural upscaler (TensorRT)
- **RIFE** frame generation with any RIFE 4.22–4.26 model, 30 → 60 (and 60 → 120 on 120 Hz+ displays), TensorRT
- Session logs and crash/hang dumps: `%LOCALAPPDATA%\PS5DirectView\logs` and `…\crashes`. F9 opens the logs, Ctrl+F9 toggles verbose logging.
- Code cleanup

## Before NIRE/RIFE can do anything

Both switches start **off** every launch. They need a model file you make on your PC; none is shipped:

- **RIFE**: export the ONNX once with `tools\rife` (in the zip), see `docs\RIFE-FRAME-GENERATION.md` section 7.2. Select the `.onnx` in the Experimental tab; the first run builds a TensorRT engine for your GPU (takes a while, then it's cached).
- **NIRE**: there are no trained weights yet. Train and export with `tools\nire`, see `docs\NIRE.md`.

## Not verified

The GitHub build machines have no GPU. The CUDA/TensorRT code compiles and links here, but it has **never run**. This is the first time it runs on real hardware, so expect bugs. If something breaks, send the newest `.log` from the logs folder and any `crash-*.txt`.
