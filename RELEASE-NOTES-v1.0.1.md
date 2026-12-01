# PS5 DirectView v1.0.1: No Context Edition

A hotfix on top of v1.0.0: you can now choose the **resolution and frame rate
your capture card sends**. Everything else is the same as v1.0.0.

## Downloads

| File | For |
|---|---|
| `PS5DirectView-v1.0.1-windows-x64-nvidia.zip` | NVIDIA GTX 16 / RTX 20 or newer (RTX 30, 40, 50), driver R580 or newer. Everything is included: NIRE + RIFE, the TensorRT 11.5 runtime, the models and the GPU self-check. Unzip and run. |
| `PS5DirectView-v1.0.1-windows-x64.zip` | Any other PC. The same app without NIRE and RIFE. |

Each zip has a `.sha256` file next to it. Windows 10 or 11, x64. Unzip over
v1.0.0 or into a new folder: your settings and cached TensorRT engines are kept.

## New: capture mode

Settings (Tab) > **Video & audio** > **Capture mode**. Click the row to see the
modes your card offers.

- **Resolution** and **frame rate** are picked from the modes the card itself
  reports (for example 3840×2160, 2560×1440, 1920×1080, 1280×720 and 120, 60,
  50 or 30 fps). The frame rates shown are the ones the chosen resolution
  offers. **Auto** is what DirectView did before: the lowest-latency mode, which
  is the highest frame rate at 1080p, uncompressed when the card can.
- A change applies at once. Only the picture restarts, for a moment; the HDMI
  audio keeps playing.
- Your choice is remembered between launches. If a card doesn't offer it (for
  example after you switch cards), DirectView says so in the same place and uses
  Auto. It never switches silently. If a mode the card lists shows no picture,
  the "no signal" screen reminds you to set Capture mode back to Auto.
- This is what the card sends over USB. The PS5's own output is still set on
  the PS5 (Settings > Screen and Video); the card scales and drops frames to
  match the mode you pick.

**With NIRE and RIFE**
- A new resolution gets its own TensorRT engine the first time (a few minutes,
  frames pass through meanwhile), then it is cached like before.
- When NIRE or RIFE runs on the default model for your GPU, it picks that model
  again for the new size, so a bigger capture gets the lighter model the
  defaults call for. A model file you chose yourself stays.
- After a change RIFE measures the frame rate again and the 30 fps detection
  starts over. RIFE works with 24, 25 and 30 fps modes (it doubles every frame),
  and with 50/60 and 100/120 fps modes (it finds 30 fps games inside them). The
  built-in 30-in-60 interpolator (F7) needs a 59.94 or 60 fps mode. If the mode
  you pick doesn't suit the frame generator you have on, the Capture mode
  section says so.

## Good to know

- The mode picker was built and tested without a capture card attached: its
  logic has its own unit tests (`CaptureModeTests`) and the app builds, but
  nobody has clicked through it with a real card yet. The log (F9) lists every
  mode the card offers and which one was used.
- Cheap MS2109/MS2130-class cards often list modes above 1080p that they only
  reach by scaling, or at low frame rates. Higher numbers aren't always better:
  check the FPS and latency pills after a change.
- Everything in the v1.0.0 notes still applies, including that NIRE and RIFE
  have not run on a real NVIDIA GPU yet.
