# GPU self-check

`PS5DirectView-SelfCheck.exe` is one command that tells you, on your own PC,
whether NIRE and RIFE work and how fast they are. It ships in the NVIDIA
download next to `PS5DirectView.exe`. No PS5, capture card or game is needed.

## Run it

Double-click `PS5DirectView-SelfCheck.exe` in the DirectView folder, or from a
terminal in that folder:

```
PS5DirectView-SelfCheck.exe
```

Close games, videos and anything else that uses the GPU first. The first run
builds the TensorRT engines and takes roughly 5 to 15 minutes; a counter shows
it is still working. Later runs reuse the engines and take a minute or two.

When it finishes it prints a summary, saves the report to

```
%LOCALAPPDATA%\PS5DirectView\selfcheck\GPU-SelfCheck-<date>_<time>.txt
```

and opens that folder with the file selected. **Send that file back.** It
lists your GPU, driver, Windows version and file paths; it has no passwords,
keys, PS5 details or anything from your games.

## What it does

For the default models DirectView picks for your GPU (the same
`models\manifest.json` rules, [MODELS.md](MODELS.md)) it tests:

| Test | Model on an RTX 2070 Super | Why this size |
|---|---|---|
| NIRE, 1080p capture | NIRE small x2 | a 1080p capture card, upscaled to 4K |
| NIRE, 1440p capture | NIRE small x2 | a 1440p capture, upscaled and fitted to 4K |
| RIFE, 1080p frames | RIFE 4.25 lite | RIFE on a 1080p capture, NIRE off |
| RIFE, 1440p frames | RIFE 4.25 lite | RIFE on a 1440p capture, NIRE off |
| RIFE, 4K frames | RIFE 4.25 lite | RIFE on NIRE's 3840x2160 output, both on |

Other cards get their own class's models; a GPU older than Turing gets none,
with the reason.

For each one it:

1. **Builds the TensorRT engine** with the same code and settings as
   DirectView, into DirectView's own engine cache
   (`%LOCALAPPDATA%\PS5DirectView\nire\engines` and `...\rife`). So after a
   self-check, switching NIRE or RIFE on in DirectView starts at once instead
   of building first. An engine that is already cached is only loaded; add
   `--rebuild` to build it again (the build time in the report is only the
   real first-time number when nothing was cached).
2. **Checks the output.** NIRE upscales a smooth test picture and the result
   is compared with the same picture drawn at the output size; RIFE gets the
   test picture as both frames and must return it unchanged. A model that
   produces garbage, NaNs or swapped channels shows up as `LOOKS WRONG`.
   The same input is then run a second time, which DirectView replays as a
   CUDA graph: the result has to match the first run, or the test fails. The
   report notes how the runs were launched.
3. **Times it**: 30 warm-up runs, then 300 timed runs one at a time (GPU time
   from CUDA events, exactly the network as DirectView runs it per frame),
   plus 100 runs queued back to back. GPU clocks, temperature and power are
   read halfway through.
4. **Compares the times with what DirectView needs:**
   * NIRE runs once per captured frame and never queues: its P95 has to fit in
     one frame interval, 16.7 ms at 60 fps and 33.3 ms at 30 fps, or
     DirectView repeats frames.
   * RIFE shows a generated frame only if it is ready within 90% of half the
     input interval (the pacer's rule): 15.0 ms for 30 -> 60 fps, 7.5 ms for
     60 -> 120 fps, judged on P90. The report also says what share of runs
     would have been late.
   * With both stages on, NIRE on the capture plus RIFE on the 4K result is
     added up per input frame.

The times are the networks alone. DirectView's pack and unpack kernels,
capture and display add a little on top; the stats overlay (H) in DirectView
shows the whole stage once it runs on a real signal.

## Options

| Option | What it does |
|---|---|
| `--iterations N` | timed runs per test (default 300) |
| `--warmup N` | untimed runs first (default 30) |
| `--rebuild` | build every engine again even if DirectView has it cached |
| `--all-models` | also test every extra model in `models\` (each needs its own engine: much longer) |
| `--size WxH` | the frame size for `--all-models` (default 1920x1080; `2560x1440` for a 1440p capture) |
| `--device N` | CUDA device to test (default: the GPU driving the main display, like DirectView) |
| `--no-pause` | don't wait for Enter at the end |
| `--no-open` | don't open the report folder |
| `--no-cuda-graph` | launch every run with plain `enqueueV3`, like `DIRECTVIEW_TRT_CUDA_GRAPH=0` in DirectView (run once with and once without to compare) |

Exit code: 0 all tests ran, 1 at least one failed, 2 no usable NVIDIA GPU or
driver, 64 bad command line.

## Reading the report

The top lists the versions (DirectView, TensorRT, CUDA, driver) and the GPU,
then the summary table and a line per budget, e.g.

```
RIFE, 1440p frames (NIRE off):
    30 -> 60 fps    OK (P90 9.81 of 15.0 ms)
    60 -> 120 fps   too slow (P90 9.81 of 7.5 ms, 100% of runs over)
```

`Details` has, per test, the model and why it was picked, the engine file,
its build and load time, the GPU memory it took, the output check, all
percentiles, and the GPU state. The DirectView log of the run (TensorRT
warnings and errors included) is at the end.

If a test fails, the reason is in its `FAILED` line and the log below it. The
usual ones: a driver older than R580, another program holding most of the GPU
memory, or DirectView's window being on a non-NVIDIA GPU (a laptop's
integrated GPU), which the report warns about at the top.

## Code

`src/experimental/selfcheck/GpuSelfCheck.cpp` (the GPU side) and
`SelfCheckReport.h` (what to test, statistics, budgets, report text; unit
tested by `tests/SelfCheckTests.cpp` without a GPU). Engines are built through
the same functions the stages use: `nire::BuildEngine` / `CachedEnginePath`
(`src/experimental/nire/NireEngineCache.h`) and `rife::BuildTensorRtEngine` /
`EngineCachePath` (`RifeBackend.h`), and RIFE runs on the app's own TensorRT
backend. Built only when both `DIRECTVIEW_ENABLE_NIRE` and
`DIRECTVIEW_ENABLE_RIFE` are on.
