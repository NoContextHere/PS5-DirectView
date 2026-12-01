# PS5 DirectView v1.0.2: No Context Edition

A hotfix on top of v1.0.1: **RIFE frame generation could crash the app** a few
seconds to a few minutes after it started making frames. Everything else is the
same as v1.0.1.

## Downloads

| File | For |
|---|---|
| `PS5DirectView-v1.0.2-windows-x64-nvidia.zip` | NVIDIA GTX 16 / RTX 20 or newer (RTX 30, 40, 50), driver R580 or newer. Everything is included: NIRE + RIFE, the TensorRT 11.5 runtime, the models and the GPU self-check. Unzip and run. |
| `PS5DirectView-v1.0.2-windows-x64.zip` | Any other PC. The same app without NIRE and RIFE. |

Each zip has a `.sha256` file next to it. Windows 10 or 11, x64. Unzip over
v1.0.1 or into a new folder: your settings and cached TensorRT engines are kept.

## Fixed: crash with RIFE on

What you saw: with RIFE on, the app closed with a crash report saying
`Present failed (HRESULT 0x887A0005)`. In the log:
`Map D3D11 textures for CUDA: cudaErrorUnknown`, then
`DXGI_ERROR_DEVICE_HUNG (GPU took too long: TDR)`. It showed up two seconds
after a newly chosen RIFE model finished loading, but it could happen with any
model, whenever RIFE was making frames.

Why: since RIFE moved its GPU work off the render thread, a worker thread hands
the frames to CUDA (`cudaGraphicsMapResources` / `Unmap`) while the render
thread keeps drawing and presenting. The NVIDIA driver uses Direct3D's
immediate context inside those calls without taking Direct3D's lock, so now and
then both threads changed it at once, the context was corrupted and Windows
reset the GPU.

The fix: every hand-off between Direct3D and CUDA (register, unregister, map,
unmap) now holds Direct3D's own lock, for RIFE and NIRE alike. A new test
(`D3D11InteropLockTests`) checks that the lock blocks Direct3D calls from other
threads and fails the build if any code calls the CUDA hand-off functions
without it.

## Good to know

- The fix was built and tested without an NVIDIA GPU (the lock test runs on
  Windows' software renderer). It needs a run on your own PC to confirm: turn
  RIFE on, switch models a few times and leave it running for several minutes.
- From the v1.0.1 logs on an RTX 2070 SUPER with a 2560×1440 30 fps capture:
  - NIRE small x2 took about 10 ms per frame (p99 under 15 ms), well inside a
    30 fps frame.
  - RIFE took about 37 ms per frame (4.25 Lite and 4.22 Lite alike). A 30 to
    60 fps midpoint has to be ready in about 15 ms, so at 1440p every
    generated frame came too late and none was shown: the log says
    `0 generated, 900 late`. On this card RIFE needs a smaller capture size to
    add frames.
- A GPU reset from any cause still closes the app with a crash report; it
  doesn't recover by itself yet.
