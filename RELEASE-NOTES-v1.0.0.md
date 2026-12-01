# PS5 DirectView v1.0.0: No Context Edition

The first full release of this build: a reworked settings UI, the
**Experimental** tab with the **RIFE** frame generator and the **NIRE**
upscaler, ready-to-use models for both, picked for your GPU, a one-click GPU
self-check, plus logs and crash reports. DirectView is now Windows-only.

This edition's version numbers start again at 1.0: it builds on the original
DirectView v1.3.0. The two earlier test builds are kept as pre-releases:
**v0.8.0** (published as v1.4.0-test.1) and **v0.9.0** (the first release
candidate).

> **Please read before trying NIRE or RIFE.** Both are compiled with CUDA 13.5
> and TensorRT 11.5 and pass their CPU-side tests, but **neither has ever run on
> a real NVIDIA GPU**: the build machines have none. There are no speed or
> latency measurements yet. Both start switched off every time, and if one can't
> start, the Experimental tab says why and switches it off again. The log
> (F9) records what happened. The quickest first test is
> `PS5DirectView-SelfCheck.exe` (below): its report, or a log of the run, is the
> most useful bug report there is.

## Downloads

| File | For |
|---|---|
| `PS5DirectView-v1.0.0-windows-x64-nvidia.zip` | NVIDIA GTX 16 / RTX 20 or newer (RTX 30, 40, 50), driver R580 or newer. Everything is included: NIRE + RIFE, the TensorRT 11.5 runtime, the models and the GPU self-check. Unzip and run. |
| `PS5DirectView-v1.0.0-windows-x64.zip` | Any other PC. The same app without NIRE and RIFE (the Experimental tab says so). Small and no GPU requirements. |

Each zip has a `.sha256` file next to it. Windows 10 or 11, x64.

The first time NIRE or RIFE runs a model at a capture size, TensorRT builds an
engine for your GPU, which can take a few minutes. It happens once: the engine
is cached under `%LOCALAPPDATA%\PS5DirectView` and reused after that.

**Check your GPU in one step.** Double-click `PS5DirectView-SelfCheck.exe` in
the NVIDIA download (no PS5 or capture card needed). It builds the engines for
your card's default NIRE and RIFE models, so the app starts them at once
afterwards, checks their output, times them against the 30 and 60 fps budgets
and saves a report to
`%LOCALAPPDATA%\PS5DirectView\selfcheck\GPU-SelfCheck-<date>_<time>.txt`. The
first run takes roughly 5 to 15 minutes (docs/GPU-SELF-CHECK.md).

## What's new since DirectView v1.3.0

**RIFE frame generation** (Experimental tab, X)
- RIFE runs in TensorRT inside DirectView: 30 fps to 60, and 60 to 120 on a
  120 Hz+ display. Frames stay on the GPU the whole way.
- Any RIFE 4.x model the exporter makes: 4.6 and 4.13 to 4.26, lite and heavy.
  `tools/rife` now builds all of them and was checked against vs-rife's own
  networks (identical output for every version).
- Detects which frames of a 60 Hz signal are new on a 30 fps game, paces the
  output evenly ("Smooth") or as early as possible ("Low latency"), keeps still
  HUD and text from the real frames, and shows the real frame on scene cuts.
- RIFE runs on its own GPU worker thread, so the render thread never waits
  for it. If a generated frame isn't ready in time, the real frame goes out
  without it: a slow GPU costs generated frames, never extra delay.
- The 30 fps detection is measured on the capture before NIRE, by the same
  check the built-in interpolator uses, so RIFE does less work per frame and
  needs about 44 MB less video memory at 1440p.
- Optional **Delay audio to match** (RIFE card, off by default) holds the
  HDMI audio back by exactly as long as RIFE holds the picture, so sound
  stays in sync. It follows the delay smoothly while RIFE runs.

**NIRE upscaler** (Experimental tab)
- Upscales the capture to 4K with a small network in TensorRT.
- Runs DirectView's own NIRE models or any ONNX upscaler (x1.5, x2, x4);
  `tools/nire/import_model.py` writes the small file that tells DirectView how
  to feed one. Training tools for your own game are in `tools/nire`.

**Models included** (NVIDIA download, `models\` folder; docs/MODELS.md)
- Picked for your GPU when you don't choose a file: RIFE 4.25 lite on GTX 16,
  RTX 20 and RTX 3050 / 3060, RIFE 4.25 on RTX 3060 Ti to 3090 Ti and RTX
  4060 / 5060, RIFE 4.25 heavy on RTX 4070 / 5070 and up (frames up to 1080p),
  and two upscalers trained by this project on open 4K film footage: NIRE
  small x2 (+1.2 dB over Lanczos on the test frames) on GTX 16, RTX 20 and
  RTX 3050 / 3060, and the bigger NIRE base x2 (a little better again, mostly
  in fine detail) on RTX 2080 Ti, RTX 3060 Ti and up for captures up to
  1080p, and on RTX 4070 / 5070 and up for captures up to 1440p.
- 12 extras to choose by hand in the Experimental tab: RIFE 4.15 lite, 4.6,
  4.17 lite, 4.18, 4.22 lite, 4.22, 4.26 and 4.26 heavy, and four ready-made
  upscalers from OpenModelDB (NomosUni Compact, HFA2k Compact for anime-style
  games, Compact and UltraCompact). The upscaler extras look better on
  capture-card damage but are 17 to 33 times heavier than NIRE small, so they
  will only keep up on fast cards, if at all.
- Your own model can become the default (docs/MODELS.md). An even larger NIRE
  model is included only as a training config (`tools/models/configs`): it is
  too slow to train without a GPU.

**Shared by NIRE and RIFE**
- From the second frame on, each network runs as one recorded CUDA graph
  instead of launching every layer from the CPU, which saves CPU time and the
  gaps between layers. If the GPU or driver refuses, that model falls back to
  the normal way on its own and the log says why; setting the environment
  variable `DIRECTVIEW_TRT_CUDA_GRAPH=0` turns it off.
- All RIFE models share one TensorRT timing cache, so engine builds after the
  first one are faster. A damaged timing cache is replaced instead of ignored.
- An unexpected NIRE error now switches NIRE off with a message (like RIFE)
  instead of closing DirectView.

**GPU self-check** (NVIDIA download)
- `PS5DirectView-SelfCheck.exe` builds, checks and times the default NIRE and
  RIFE models on your GPU and writes a report (see Downloads above). It also
  checks that the CUDA graph gives the same picture as a normal run, and
  `--no-cuda-graph` times it without.

**Everything else**
- The shader-based 30-in-60 interpolator (F7) now finds 30 fps games in a
  60 Hz signal on its own: it generates frames only while the game really runs
  at 30, and passes 60 fps games, a 60 fps HUD and still pictures through
  untouched. The Experimental tab shows what it is doing.
- Settings split into Video & audio, Controller and Experimental tabs, FPS and
  latency pills in the top bar, a clearer performance overlay (H) and a
  "no signal" screen that says which step is missing.
- F10 hides the whole DirectView overlay for a clean picture.
- Session logs, crash dumps and hang reports in `%LOCALAPPDATA%\PS5DirectView`
  (F9 opens the folder, Ctrl+F9 turns on verbose logging).
- The Experimental tab only offers what your build can run.
- A full clean-up of dead and duplicated code, including one shared UTF-8
  converter and one shared JSON reader instead of several copies (model files
  are now read more strictly, with a clear reason when one is wrong).
- Both downloads include every guide in `docs\`.
- Works when your Windows user name (and so `%LOCALAPPDATA%`) or a model's
  folder has characters outside your system's language, such as Polish or
  Cyrillic letters on an English Windows.
- An unexpected audio error ends that audio pass and retries after a second
  instead of closing DirectView.
- **Windows only.** The macOS port could not be built or tested any more and
  has been removed. DirectView v1.3.0 is the last version with it here; the
  original DirectView by babymonie still has its own macOS port.

## Good to know

- RIFE adds delay: about 16.7 ms on a 30 fps game, on top of the capture card.
  Controls still respond at the game's own frame rate. Leave it off when
  responsiveness matters more than smoothness. Turn on **Delay audio to match**
  if the sound runs ahead of the picture.
- Everything is SDR. Turn HDR off on the PS5.
- Many USB capture cards deliver 1080p over USB even with a 4K signal going in.
  NIRE and RIFE work on whatever the card really sends.
- Not built yet: temporal NIRE (NIRE-T1) and INT8 engines.
- The shader-based 30-in-60 interpolator (F7) and FSR 1 (F6) from DirectView v1.3.0 work
  on any GPU, as before. RIFE and F7 can't be on at the same time.

## Licences

DirectView is AGPL-3.0. The bundled models keep their own licences, listed in
`models\LICENSES.md`: RIFE weights by hzwer (MIT), upscalers by Helaman
(CC-BY-4.0) and zarxrax (WTFPL) from OpenModelDB, converted to FP16 ONNX, and
DirectView's own NIRE models. The TensorRT DLLs in the NVIDIA download are
NVIDIA's, redistributed unmodified under the NVIDIA TensorRT licence
(`TensorRT-NOTICE.txt`).
