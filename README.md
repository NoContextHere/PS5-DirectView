# PS5 DirectView: No Context Edition

[![Build](https://github.com/NoContextHere/PS5-DirectView/actions/workflows/build-windows.yml/badge.svg)](https://github.com/NoContextHere/PS5-DirectView/actions/workflows/build-windows.yml)

My personal build of [PS5 DirectView](https://github.com/babymonie/PS5-DirectView), the low-latency
Windows viewer for playing a PS5 through a USB HDMI capture card, with mouse and keyboard sent to the
console as a normal controller over input-only Remote Play.

On top of the original app this build adds a modernized settings UI and an **Experimental** tab with two
GPU features I'm working on:

- **NIRE**, a small neural upscaler to 4K: DirectView's own model, any ONNX upscaler, or one you train on
  your own captures.
- **RIFE frame generation** ("No Context FG", any RIFE 4.6 or 4.13 to 4.26 model), running in TensorRT inside
  DirectView itself.
- **Models included** for both, so they work without picking a file: default models per GPU (lighter ones
  for GTX 16 / RTX 20, heavier ones for RTX 30 and RTX 40 / 50) plus 12 extra models to choose from, and
  your own model can become the default ([docs/MODELS.md](docs/MODELS.md)).

> **Read this first.** NIRE and RIFE are experimental. Both are built and unit-tested, but **neither has
> been run on a real GPU yet**, so there are no performance numbers. They're only in the NVIDIA download,
> off by default, and switched off again every time the app starts. Everything else works like the
> original DirectView.

The capture, rendering, Remote Play and input code is the work of the original project (credits at the
bottom). Bug reports about the experimental features belong here, not upstream.

## Download

Get the latest zip from the [Releases page](https://github.com/NoContextHere/PS5-DirectView/releases),
unzip it anywhere and run `PS5DirectView.exe`. Windows 10/11 x64 only.

| Download | For |
|---|---|
| `PS5DirectView-<version>-windows-x64-nvidia.zip` | NVIDIA GTX 16 / RTX 20 or newer (RTX 30, 40, 50), driver R580+. NIRE and RIFE included, with the TensorRT runtime and the models. About 1.2 GB. |
| `PS5DirectView-<version>-windows-x64.zip` | Any other GPU. The same app without NIRE and RIFE. |

## What's new in this build

**Capture mode** (new in v1.0.1)
- Settings > Video & audio > **Capture mode** sets the resolution and frame rate the card sends over USB,
  picked from the modes the card reports (for example 1080p at 120, 60 or 30 fps, or 1440p / 4K on cards
  that offer them). **Auto** keeps DirectView's lowest-latency pick. Applies at once, is remembered, and
  if a card can't do your choice DirectView says so and uses Auto.
- NIRE and RIFE follow a change: a new size gets its own engine (built once, cached), the default models
  are picked again for the new size, and RIFE re-measures the frame rate.

**Modernized UI**
- Settings are split into three tabs: Video & audio, Controller, and Experimental (press **X**).
- The top bar shows live FPS and latency pills.
- The performance overlay (**H**) leads with FPS and total latency, splits capture-card delay from app
  delay, and draws a 60-second latency sparkline.
- The "no signal" screen tells you which step is missing: device, capture, or HDMI signal.
- Kept deliberately light: no animated or blurred UI eating GPU time that the video needs.

**Experimental tab**
- One place for frame generation (the original 30-in-60 shader and RIFE) and NIRE upscaling.
- Each feature has a status card with its state, backend, engine file, and measured median / P95 / P99
  timings, processed and dropped frames, and VRAM use.
- If a feature can't start, the card says why and the switch turns itself off. Nothing silently falls
  back to something else, and nothing is enabled at startup, so a broken engine can't trap the app.
- Builds without the GPU backends say so in the tab instead of showing options that can't work.

### NIRE neural upscaler

NIRE takes the captured frame (for example 1440p or 1080p) and reconstructs a 4K image with a small
neural network running in TensorRT on an NVIDIA GPU. It stays on the GPU the whole way: no CPU
copies, no frame queue. When it's too slow for a frame, the last output is shown again and the frame is
counted as dropped, never queued.

What you need to know:

- **Models ship with it.** With no file chosen, DirectView picks one of its own NIRE x2 models for your
  GPU ([docs/MODELS.md](docs/MODELS.md)). The `models\nire` folder also has four ready-made upscalers from
  OpenModelDB to try. They score better, but cost 1,260 to 2,500 GFLOP per 1080p frame, so expect them
  to keep up only on the fastest cards, if at all.
- For the best result in one game, train your own model on your own captures with the tools in
  `tools/nire/`. That needs **4K captures for training** (a capture device that records 4K, or the PS5's
  own 4K screenshots with HDR off).
- Or bring an existing ONNX upscaler (x1.5, x2 or x4): `tools/nire/import_model.py` measures it, converts it
  to FP16 if you like, and writes the small `.nire.json` that tells DirectView how to feed it. x2/x4 output
  bigger than 4K is resampled to fit.
- Only small models can run in real time on mid-range cards. On an RTX 2070 Super the "tiny" and "small"
  presets have a realistic chance; "base" probably doesn't. Those are estimates, not measurements.
- It's for 4K displays. On a 1440p or 1080p monitor the 4K output is just scaled back down.
- Temporal mode (NIRE-T1) and INT8 aren't built yet.

Full guide (record, check, train, evaluate, export, run): [docs/NIRE.md](docs/NIRE.md).

### RIFE frame generation

RIFE turns 30 fps into 60 fps (from a 30 fps capture, or from a 60 Hz signal carrying a 30 fps game), and
60 into 120 when your display runs at 120 Hz or more. It uses [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
models. The NVIDIA download has RIFE 4.25 lite, 4.25 and 4.25 heavy (one is picked for your GPU when you
don't choose a file) and eight more versions to choose from in `models\rife`; any RIFE 4.6 or 4.13 to 4.26
model exported with `tools/rife` works too. The model is built into a TensorRT engine on your own GPU the
first time you use it at a capture size (cached afterwards). It never runs on the CPU.

What you need to know:

- **It adds delay.** Interpolation needs both real frames before it can make the one between them, so
  every real frame is shown at least half an input interval later: **about 16.7 ms at 30 fps**, on top of
  your capture card's own delay. Pacing "Smooth" (default) spaces frames evenly and adds the RIFE time on
  top; "Low latency" doesn't. Controls still respond at the game's real frame rate. If responsiveness
  matters more than smoothness, leave it off.
- It only does 2x (one generated frame per real frame). 60 fps games are passed through on a 60 Hz display,
  and static pictures always. Scene cuts and late frames show the real image instead of a bad midpoint.
- Still HUD, text and crosshairs are kept from the real frames so they don't wobble.
- RIFE and the original 30-in-60 shader interpolator are mutually exclusive; the shader stays the default.
- Sound arrives before the held-back picture unless you turn on **Delay audio to match** in the RIFE card
  (off by default). It holds the HDMI audio passthrough back by exactly as long as RIFE holds real frames
  (about 17 ms at 30 fps, a little more with Smooth pacing) and follows it while RIFE runs.

Full guide (models, export, build, first run, logs, what to measure): [docs/RIFE-FRAME-GENERATION.md](docs/RIFE-FRAME-GENERATION.md).

### Limits that apply to both

- **SDR only.** Everything after capture is 8-bit SDR. HDR is out of scope for this build on purpose,
  because it costs latency and complexity. Turn HDR off on the PS5.
- **Your capture card sets the resolution, not the PS5.** Many cheap USB cards (MS2109/MS2130 class) only
  output 1080p over USB, even with a 4K signal going in. Settings > Video & audio > Capture mode shows what
  the card sends and every mode it offers; check it before exporting a model for 1440p.
- **NVIDIA only**: GTX 16 / RTX 20 (Turing) or newer, driver R580+. The NVIDIA download brings the
  TensorRT 11.5 runtime with it and has the CUDA runtime built in, so the driver is all you install.
- **Not measured yet.** No inference times, latency or stability numbers exist for either feature until
  someone runs them on real hardware. Treat any number you see as an estimate unless it came from your PC.
- **Check your GPU in one step**: double-click `PS5DirectView-SelfCheck.exe` in the NVIDIA download. It
  builds the TensorRT engines for your card's default NIRE and RIFE models (so the app starts them at once
  afterwards), times them against the 30 and 60 fps budgets, and saves a report to send back
  ([docs/GPU-SELF-CHECK.md](docs/GPU-SELF-CHECK.md)).

## The original features

Everything from DirectView is still here:

**Video**
- Shows the capture card full screen or windowed using Direct3D 11.
- Always draws the newest frame: no frame queue in the app, V-Sync off by default.
- NV12 / YUY2 converted on the GPU.
- Optional audio passthrough from the capture card to any output device.
- Sharpening, colour range (auto / full / limited), V-Sync, FSR 1 EASU upscaling (**F6**) and the
  shader-based 30-in-60 interpolation (**F7**), which finds 30 fps games in a 60 Hz signal on its own. See [FRAME-GENERATION.md](FRAME-GENERATION.md).
- Overlays (stats, crosshair, PNG/JPG image) drawn into the same frame, so they add no delay.
- Reconnects on its own if the card is unplugged or the PS5 restarts.

**Mouse and keyboard to PS5**
- Connects over Remote Play on your local network, but only to send controller input. The video still
  comes from the HDMI card; the PS5 stream is thrown away before it's decrypted or decoded.
- The PS5 sees a normal controller, so games use their normal aim assist.
- Mouse drives the right stick, WASD the left stick, every button can be rebound (two keys per action).
- Aim tuning: sensitivity, vertical sensitivity, deadzone, anti-deadzone, linear or power curve,
  acceleration, smoothing, speed window, recenter time, invert Y.
- **F8** grabs mouse and keyboard; F8 or Esc lets go. Switching windows lets go too.
- Pairing is done once; keys are stored encrypted with Windows DPAPI.
- Auto-reconnect, and it can wake the PS5 from rest mode.

The original author measured about 15–17 ms of USB capture delay and 0.5–1 ms of app delay on their setup
(Ryzen 7 9800X3D, RTX 5080, generic USB 3 card, 1080p60). Most of the delay is the capture card itself.

## Requirements

- Windows 10 or 11, x64
- A UVC capture card that shows up as a normal camera
- For mouse and keyboard: PS5 and PC on the same local network, Remote Play enabled on the PS5
- For NIRE / RIFE: the NVIDIA download and an NVIDIA GTX 16 / RTX 20 or newer with driver R580+
- To build: Visual Studio 2022 ("Desktop development with C++") and CMake 3.23+
- To build NIRE / RIFE: CUDA Toolkit 13.x and TensorRT 11.x for Windows as well; Python 3.10–3.12 for the
  model tools

## Building

The default build is the same as the original app, with the Experimental tab but without the GPU backends:

```bat
build.bat
```

or

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel
build\Release\PS5DirectView.exe
```

With the experimental backends (one or both):

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 ^
      -DDIRECTVIEW_ENABLE_NIRE=ON -DDIRECTVIEW_ENABLE_RIFE=ON ^
      -DTENSORRT_ROOT=C:\SDK\TensorRT-11.x
cmake --build build --config Release
```

Then copy TensorRT's DLLs (`nvinfer_11.dll`, `nvonnxparser_11.dll` and the builder resource DLLs) next to
`PS5DirectView.exe`. The model export and training steps are in the two docs linked above.

Everything the default build needs is in `third_party/` and gets compiled in. Nothing is downloaded during
the build. Releases of this build are on the [Releases page](https://github.com/NoContextHere/PS5-DirectView/releases);
the original app's are on the [upstream releases page](https://github.com/babymonie/PS5-DirectView/releases).

## PS5 settings

- Settings > System > HDMI > Enable HDCP: **Off**, otherwise the card gets a black screen.
- Screen and Video: 1080p with 120 Hz off is the safe start for most cards. **HDR off.** What the card then
  sends to the PC is set in DirectView: Settings > Video & audio > Capture mode (Auto is the safe start).
- For MnK: Settings > System > Remote Play > Enable Remote Play.
- Optional, to wake the console: Power Saving > Features Available in Rest Mode > Stay Connected to the
  Internet, and Enable Turning On PS5 from Network.

## Pairing (one time)

1. Open DirectView and press **P**, or click the controller icon at the top.
2. Click **Find PS5 on this network** and pick your console, or type its IP.
3. Enter your PSN account ID: the 12-character code ending in `=` (or the long number), not your sign-in
   name. chiaki-ng's account ID helper can show it to you.
4. On the PS5 go to Settings > System > Remote Play > **Pair Device** and type the 8-digit code into
   DirectView.
5. Click **Pair with PS5**. It connects right after.

After that it's just Connect (or "connect when DirectView starts") and F8.

## Keys

| Key | |
|---|---|
| F8 | grab / release mouse and keyboard for the PS5 |
| Esc | release (never sent to the PS5) |
| Tab | settings |
| P | controller settings |
| X | Experimental tab |
| F11 / Alt+Enter / double-click | fullscreen |
| H | stats overlay |
| F10 | hide the whole DirectView overlay (bars, stats, crosshair, image); F10 again (or the switch in Settings, Tab) brings it back; remembered between launches |
| C | crosshair |
| M | mute |
| S / R / V | sharpening / colour range / V-Sync |
| F6 / F7 | FSR 1 upscaling / 30-in-60 shader interpolation |
| F5 | rescan capture devices |
| Ctrl+O | play a test video instead of the capture card |
| F9 / Ctrl+F9 | open the log folder / verbose logging on-off |

Default controller mapping:

| Input | PS5 | Input | PS5 |
|---|---|---|---|
| W A S D | left stick | mouse | right stick |
| left click | R2 | right click | L2 |
| Space | Cross | Left Ctrl | Circle |
| R | Square | E | Triangle |
| Q | L1 | F | R1 |
| Left Shift | L3 | V / middle click | R3 |
| arrows, 1-4 | d-pad | Enter | Options |
| Backspace | Create | Tab | Touchpad |
| Home | PS button | hold Left Alt | walk (slower left stick) |

## Tuning aim

A stick controls how fast you turn, but a mouse reports how far it moved, so DirectView measures mouse speed
over the last few milliseconds and turns that into stick deflection.

1. In the game, set stick sensitivity to max and deadzone to min if it has the option.
2. Raise **anti-deadzone** until slow mouse movement just barely starts turning the camera.
3. Set **sensitivity** to taste.
4. Leave smoothing at 0 unless aim feels jittery.

It won't feel like native mouse aim: the game still sees a stick, with its own turn speed cap and
acceleration. That's also why aim assist still works.

## For developers

How a frame gets from the card to the screen, and where NIRE and RIFE plug in:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
src/main.cpp            window, main loop, wiring, Experimental tab lifecycle
src/Capture.*           Media Foundation capture thread + single-frame mailbox
src/Renderer.*          D3D11 / DXGI flip model, GPU colour conversion, Direct2D overlay
src/Ui.*                overlay UI and settings panel (incl. the Experimental tab)
src/Log.*               buffered session log (ring buffer + writer thread)
src/CrashHandler.*      minidumps, crash/hang reports, watchdog
src/Diagnostics.*       startup environment report, VRAM / RAM probes
src/experimental/       stage interfaces, NIRE and RIFE stages, shared TensorRT runtime
src/Audio.*             WASAPI passthrough
src/AudioSync.h         audio delay line + frame-generation audio sync (unit-tested)
src/InputManager.*      input thread: Raw Input, capture/release, key bindings
src/MouseTranslator.*   mouse speed -> right stick maths
src/RemotePlayClient.*  find / wake / pair / connect / reconnect, input-only session
src/SecureStore.*       DPAPI storage for pairing keys
tools/nire/             NIRE dataset checks, training, ONNX export, engine build, benchmarks
tools/models/           how the default models were chosen and trained; builds models/
models/                 default + extra NIRE / RIFE models, manifest.json, LICENSES.md (docs/MODELS.md)
tools/rife/             RIFE 4.x weights download, ONNX export, validation
tests/                  offline tests (input maths, crypto, frame pacing, NIRE tiling, model catalog) + LAN discovery check
third_party/            chiaki-ng protocol core, mbedtls, nanopb, jerasure, FSR 1, RIFE notices
```

CI builds the Release exe and runs the tests on every push and pull request
(`.github/workflows/build-windows.yml`); the NIRE Python tools have their own workflow.
`.github/workflows/release.yml` (run by hand) builds both release zips, the NVIDIA one with CUDA 13 and
TensorRT 11, and attaches them to a draft release that is checked and published by hand.

## Logs and crash reports

Every session is logged to `%LOCALAPPDATA%\PS5DirectView\logs\` (F9 opens it): GPU, driver, CUDA/TensorRT
versions, what the capture card really delivers, NIRE/RIFE engine builds and state changes, per-stage timings,
dropped frames and VRAM every 5 seconds. If DirectView crashes or freezes it writes a minidump and a readable
report to `%LOCALAPPDATA%\PS5DirectView\crashes\` and tells you where. Details in
[docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md).

## Known limits

- Remote Play input only works on your local network.
- Only one Remote Play client at a time, so close PS Remote Play or chiaki first.
- After a session ends the PS5 wants about 10 seconds before accepting a new one; auto-reconnect waits.
- A PS5 login passcode isn't supported; turn it off.
- No rumble, gyro or touchpad position (the touchpad button works).
- Video is 8-bit SDR only.
- Remote Play isn't an official API. A PS5 firmware update can break it until the bundled chiaki-ng code is
  updated (see `third_party/README.md`, `THIRD_PARTY.md` in the zip).

## Fair play

Using a mouse and keyboard through controller emulation can break the rules of some online games; that's on
you to check. There are no macros, recoil scripts, aimbots or anything that plays for you. Frame generation
and upscaling only change what you see on your own screen.

## Credits and licence

This is a fork of **[PS5 DirectView](https://github.com/babymonie/PS5-DirectView) by babymonie**. The
capture pipeline, renderer, Remote Play input client, aim maths and the original UI are their work. This
build adds the UI refresh, the Experimental tab, NIRE and the RIFE integration on top.

- Remote Play protocol code: [chiaki-ng](https://github.com/streetpea/chiaki-ng), built from chiaki by
  Florian Märkl and others, who did the reverse engineering.
- Crypto from Mbed TLS, protobuf from nanopb, FEC from jerasure / gf-complete, FSR 1 from AMD.
- **RIFE**: the RIFE 4.x models and weights are from [Practical-RIFE](https://github.com/hzwer/Practical-RIFE)
  by hzwer (MIT). The IFNet module in `tools/rife/` is adapted from
  [vs-rife](https://github.com/HolyWu/vs-rife) by HolyWu (MIT). Both notices are in
  `third_party/rife/LICENSE` (`docs/RIFE-LICENSE.txt` in the NVIDIA zip). Full list of what was and
  wasn't used: section 11 of [docs/RIFE-FRAME-GENERATION.md](docs/RIFE-FRAME-GENERATION.md).
- **Bundled models** (NVIDIA download, `models\`): RIFE weights by hzwer (MIT); upscalers from
  [OpenModelDB](https://openmodeldb.info) by Helaman (CC-BY-4.0) and zarxrax (WTFPL), converted to FP16
  ONNX; DirectView's own NIRE models, trained on Blender Foundation open films (CC-BY 3.0). Every file
  and its licence is listed in `models/LICENSES.md`.
- **TensorRT**: the NVIDIA download includes NVIDIA's TensorRT 11.5 DLLs, redistributed unmodified under
  the NVIDIA TensorRT licence (see `TensorRT-NOTICE.txt` in the zip); they aren't covered by the AGPL.
  CUDA's runtime is linked in. To build, you install CUDA and TensorRT yourself.

Because chiaki-ng is AGPL-3.0, DirectView and this fork are **AGPL-3.0** too (see `LICENSE`). If you share
builds, share the source with them. MIT-licensed RIFE code and weights are compatible with that.

Not affiliated with Sony, NVIDIA or the RIFE authors. PlayStation, PS5 and Remote Play are trademarks of
Sony Interactive Entertainment.
