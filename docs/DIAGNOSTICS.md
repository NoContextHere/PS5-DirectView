# Diagnostics: logs, crash dumps, hang reports

DirectView keeps a log of every session and writes a crash dump if it goes
down, so the first runs on a new PC (RTX 2070 Super, USB HDMI capture card,
NIRE / RIFE) can be diagnosed from files instead of guesswork.

## Where the files are

| What | Where |
|---|---|
| Session logs | `%LOCALAPPDATA%\PS5DirectView\logs\DirectView-<date>_<time>.log` (newest 20 kept) |
| Crash dumps + reports | `%LOCALAPPDATA%\PS5DirectView\crashes\crash-<date>_<time>.dmp` and `.txt` |
| Hang reports | same folder, `hang-<date>_<time>.dmp` and `.txt` |
| GPU self-check reports | `%LOCALAPPDATA%\PS5DirectView\selfcheck\GPU-SelfCheck-<date>_<time>.txt` ([GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)) |

Paste `%LOCALAPPDATA%\PS5DirectView` into the Explorer address bar to get
there. In the app, **F9** opens the log folder with the current log selected.

| Key / option | Effect |
|---|---|
| F9 | open the log folder |
| Ctrl+F9 | verbose logging on/off (remembered) |
| `PS5DirectView.exe --verbose` | verbose for this run |
| `HKCU\Software\PS5DirectView\FullCrashDump` = 1 (DWORD) | full-memory dumps (hundreds of MB, for hard bugs) |

## What a log contains

Each line: local time, seconds since start, level (`E`rror, `W`arning,
`I`nfo, `V`erbose), subsystem, thread id, message.

```
14:02:11.512 +    0.012 I app      [ 9120] PS5 DirectView 1.0.0 (built ...), release
14:02:11.513 +    0.013 I env      [ 9120] GPU 0 (RENDER): NVIDIA GeForce RTX 2070 SUPER [NVIDIA 10DE:1E84 ...] VRAM 8031 MB, driver 32.0.15.xxxx (NVIDIA 5xx.xx)
14:02:11.640 +    0.140 I capture  [ 4410] Device offers 34 native modes (best first):
14:02:11.640 +    0.140 I capture  [ 4410]   [ 0] 1920x1080 @ 60.000 fps MJPG (score ...)
14:02:16.700 +    5.200 I stats    [ 9120] in 59.9 fps 1920x1080 | usb 9.8 ms app 1.21 ms (max 2.9) | gap max 18.1 ms, late 0 | dropped +0 ...
```

**Startup / environment** (`app`, `env`, `render`)
- Version, build options (NIRE / RIFE built in or stub), exe path, command line.
- Windows version and build, CPU, RAM, AC/battery, hardware-accelerated GPU
  scheduling, Game Mode.
- Every GPU: name, PCI ids, VRAM, driver version (NVIDIA style, e.g. 566.36),
  which one DirectView renders on, each display's resolution and refresh rate.
- D3D11 feature level, tearing support (needed for V-Sync off), whether GPU
  decode is available.
- CUDA version the NVIDIA driver supports (TensorRT 11 needs 13.0+), and which
  `nvinfer` / `nvonnxparser` / builder-resource / ONNX Runtime DLLs Windows
  would load, with file versions. Missing DLLs show up here before NIRE/RIFE fail.

**Capture card** (`capture`, `video`)
- All video devices with their auto-pick score, and which one was opened.
- Every mode the card offers (resolution, fps, MJPG/YUY2/NV12), best first.
  Verbose lists them all; otherwise the top 12.
- The capture mode chosen in Settings (or Auto), how many of the card's modes
  match it, and a warning when the card can't do it and Auto is used instead.
- The negotiated mode: what the card sends, what the app receives, stride,
  colour matrix/range, GPU or CPU decoder.
- A capture size change, and NIRE/RIFE restarting to pick the default model
  for the new size.
- Time to open, time to first frame, and whether the driver supplies
  timestamps (without them the "USB ms" figure can't be measured).
- Format changes (the PS5 switching resolution / refresh), GPU-decode
  fallbacks, read errors with readable HRESULT names, stalls over 250 ms,
  unplug / end of stream.

**Every 5 s while video flows** (`stats`; every second with verbose)
- Measured input fps and resolution; USB and app latency, worst app latency.
- Worst gap between frames and how many arrived late (> 1.5x frame time).
- Frames dropped since the last line and in total.
- Render-thread CPU time per stage: YUV convert, upscale (NIRE), frame
  generation (RIFE), Present (and its worst case), whole frame. Whether frames
  arrived on the GPU or were uploaded from the CPU.
- VRAM used by DirectView vs. the budget Windows gives it (warning above 90%),
  process RAM.
- NIRE / RIFE: state, median/p95/p99 GPU time, frames processed/dropped, VRAM.

**NIRE / RIFE / TensorRT** (`exp`, `nire`, `rife`, `trt`, `trtbuild`, `tensorrt`)
- Every Experimental-tab change with all options, how long a stage took to
  start, and why it could not.
- Each state change (off, loading, running, fallback with reason, error).
- TensorRT header vs. runtime DLL version (mismatch is flagged), CUDA runtime
  vs. driver, CUDA device, compute capability, SMs, free VRAM.
- Engine load: sidecar info (which TensorRT/GPU it was built for), engine size,
  activation memory, every input/output tensor with type and shape, load time,
  each shape change.
- Engine builds: ONNX inputs/outputs, profiles, timing-cache hit or miss, each
  build step with elapsed seconds, total build time and engine size.
- TensorRT's own warnings and errors (its info messages with verbose), and
  every `TrtError` raised anywhere in NIRE/RIFE (rate-limited).
- NIRE tiling plan (full frame or tiles, scale, tile size, overlap).

**Other**: Remote Play state changes and chiaki's own messages (`ps5`), audio
status changes, fullscreen, sleep/resume, Present failures with the GPU's
device-removed reason (driver crash / TDR / out of video memory).

## Crash reports

On any crash DirectView writes the `.dmp` and `.txt`, then shows a box with
the folder and offers to open it. The `.txt` is readable without tools:

- what happened (e.g. `EXCEPTION_ACCESS_VIOLATION`, or `Unhandled C++
  exception .?AVTrtError@dvtrt@@: CUDA out of memory`) and on which thread,
- the faulting module and offset, plus function and line when
  `PS5DirectView.pdb` sits next to the exe (Release builds now produce it; the
  CI artifact and release zip include it),
- for access violations: read/write/execute, the address, null-pointer hint,
- registers and the call stack,
- the last ~600 log lines, including ones not yet flushed to the session log,
- every loaded DLL with its path.

The `.dmp` opens in Visual Studio (File > Open, then "Debug with Native
Only") or WinDbg. The recent log lines are embedded in it as a comment stream.

Caught: access violations and other CPU exceptions on any thread, stack
overflow, uncaught C++ exceptions (any thread), `abort()`, pure virtual calls,
CRT invalid-parameter errors, and fatal errors the app catches itself (those
show the usual error box with the report path added).

**Hangs.** If the UI/render thread stops running for 15 s, a `hang-*.dmp` +
`.txt` is written once (with the UI thread's stack at that moment), and the
log notes when it recovers. The app keeps running.

**What can't be caught in-process**: fast-fail terminations (e.g. stack
cookie corruption), being killed from Task Manager, a full driver reset that
takes the process with it, power loss. For these, the next launch logs a
warning that the previous session did not exit cleanly, naming its log file,
whose last lines show what was happening.

## Cost during play

- Lines below the active level cost one atomic load; their arguments are not
  evaluated.
- A logged line is formatted into a stack buffer and copied into a 2 MB
  in-memory ring (no heap, no disk). Measured on a Linux dev box: about 1 µs
  per line with four threads logging at once.
- A low-priority thread writes the ring to disk about 4 times a second;
  warnings and errors are written immediately.
- Nothing is logged per frame in normal operation. Per-frame work is a few
  `QueryPerformanceCounter` calls and min/max updates; the stats line is built
  once every 5 s.
- The crash handler costs nothing until a crash; the watchdog wakes once a
  second.
- A single log file stops taking info/verbose lines past 256 MB.

## Sending logs for help

Zip the newest `.log` from `logs\` and, after a crash, the matching
`crash-*.txt` (and `.dmp` if asked). For NIRE or RIFE speed questions, also
send the report from `PS5DirectView-SelfCheck.exe` (`selfcheck\` next to
`logs\`, see [GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)). Logs contain device names, file paths and
your PS5's LAN address, but no pairing keys or PINs.
