# FSR spatial upscaling and motion interpolation

This experimental build adds FSR 1 EASU spatial upscaling and an independent
image-based motion interpolator. Neither changes PS5 game simulation or rendering.

## Controls

F6 toggles FSR 1 EASU (also in Settings, Tab > Video & audio). F7 toggles the
30-in-60 motion interpolation (also in the Experimental tab, X). The interpolation
starts off each launch.

Use interpolation for 30 fps games carried in a 59.94/60 Hz capture feed. Leave the
console/capture output at 60 Hz. It detects the game's frame rate on its own (see
below), so leaving it on for a 60 fps game is harmless: those frames pass through. A 60 Hz output already has room
for 30 real frames plus 30 generated frames; 90 Hz is unnecessary. For 90 unique
presentations per second from 30 real frames, two generated frames per real frame
would be required. This build inserts one midpoint per pair, not two.

## How it works and limits

### 30 fps detection

A 60 Hz signal from a 30 fps game carries every game frame twice. Each captured
frame is compared with the one before it (mean luma change on an 8-pixel grid,
measured on the GPU and read back a few frames later without stalling). The same
detector RIFE uses (`src/FramePhase.h`) keeps a running average for odd and even
capture frames and decides:

| What it sees | What the interpolator does |
|---|---|
| Only every other capture frame changes (30 fps game) | Generates a midpoint in front of each new game frame: 60 unique frames per second |
| Every capture frame changes (60 fps game, or an animated 60 fps HUD) | Passes every frame through untouched |
| Nothing moves, or the first ~8 frames after a start/reset | Passes frames through |

It follows the game: a 30 fps cutscene in a 60 fps game is picked up within about
a quarter of a second, and a hitch that moves the new frames to the other parity is
followed within a few frames. Until then a midpoint can land on a repeated frame,
where it simply equals the real picture. The Experimental tab shows the current
state under the switch, and the log records each change.

### Motion interpolation

For each new game frame it estimates
bidirectional image motion on a 16-pixel grid with a +/-32-pixel search and
one-pixel refinement, between the previous capture frame (the repeat of the last
game frame) and the new one. It warps the two real images towards their midpoint and
rejects locally inconsistent matches, using the current image there. The next
capture tick (the repeat) presents the real frame. All image processing stays on the GPU
(Direct3D 11). A missing capture frame means no midpoint for that pair;
capture formats outside 59-61 fps pass through. The capture FPS counter still
counts received video frames, not unique game frames or generated frames.

It does not handle 120 Hz capture, 25-in-50 or unsteady frame rates between 30 and
60 fps (those count as 60 and pass through). A 30 fps game with an animated 60 fps
HUD also counts as 60 and passes through. The detection thresholds are starting
values shared with RIFE; tune them with real footage. The interpolation timeline adds approximately 16.7 ms relative to immediate
presentation of each newly sampled real frame, plus GPU processing and display
queues. The two source game frames are about 33.3 ms apart. Audio is unchanged
and is not delayed to compensate. Controls retain the game's original 30 fps
response. This does not meet an 8 ms total latency target.

Fast turns, occlusion, particles, small text and scene cuts can produce artifacts
or fall back to real frames. Local confidence rejection is not a global cut
detector. Use the off switch when responsiveness matters more than smoothness.
This initial implementation is block matching, not a neural RIFE model or vendor
optical-flow hardware integration. Live GTA footage and sustained 1080p GPU
performance still need validation on the target device.

FSR 1 EASU activates only when both dimensions of the letterboxed image exceed
the capture resolution. At native size or when downscaling the original scaling
path remains active. The port preserves AMD's 12-tap EASU kernel with native
32-bit reciprocal/rsqrt operations and float constants. It uses EASU alone,
without RCAS; the existing sharpening control applies to the non-EASU path.
This is spatial upscaling, not FSR 2/3/4 temporal reconstruction or frame generation.

DLSS Super Resolution/Frame Generation and temporal FSR expect engine resources
such as depth and motion vectors, unavailable in an HDMI capture. No DLSS option is
advertised or implemented. Any Direct3D 11 GPU can run this image-based
interpolator; it does not need NVIDIA hardware. For AI frame generation on NVIDIA
cards see RIFE in docs/RIFE-FRAME-GENERATION.md.

## Build and validation

Build with the CMake / Visual Studio instructions in README.md. No additional
runtime SDKs or downloads are required. The AMD reference headers and license notice are under
third_party/fsr1; the adapted EASU kernels are embedded in the renderer sources.

Targets FrameGenerationTests (portable) and RendererFrameGenerationTests
(Windows) exercise 30 fps detection (odd and even parity, late readbacks, 60 fps and
static pass-through, hitches, drops, upload failures, restarts), synthetic GPU
midpoint position, FSR presentation, and disabling the feature. InputTests checks the existing
input path. Windows shaders also compile at runtime.

Windows release build, shader compilation and synthetic D3D11 tests were run.

Reference: https://github.com/GPUOpen-Effects/FidelityFX-FSR
