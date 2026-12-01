# NIRE: Neural Image Reconstruction Engine (experimental)

NIRE is an optional neural upscaler for DirectView. It takes the captured frame
(for example 2560x1440) and reconstructs a 3840x2160 image with a small
neural network running in TensorRT on an NVIDIA GPU: DirectView's own default
model, a ready-made upscaler, or one you train on your own game. It sits in the
renderer's upscale hook (see [ARCHITECTURE.md](ARCHITECTURE.md)), is off by
default, and is switched on in the **Experimental** tab.

This document covers what is built, what is not, what is realistic on an
RTX 2070 Super, and the full workflow from captures to a running engine.

## Status

| Part | State |
|---|---|
| NIRE-SR1 model (single frame, spatial only) | Built (`tools/nire/nire/model.py`) |
| Synthetic degradation, datasets, session-based split | Built |
| Dataset quality control | Built (`check_dataset.py`) |
| Training: Charbonnier + SSIM + edge, optional perceptual, AMP, accumulation, clipping, resume, VRAM logging | Built (`train.py`) |
| Training: re-parameterised blocks (folded into plain 3x3 convs at export) and an average of the weights (EMA) | Built; the gain on game footage is not measured yet |
| ONNX export FP16/FP32 + ONNX Runtime check | Built (`export_onnx.py`) |
| Any ONNX upscaler, not just NIRE's own: x1.5/x2/x4, RGB or BGR, 0..1 / 0..255 / -1..1, input sizes in multiples of 2-64 | Built: model sidecar schema 2, `import_model.py` measures it for you |
| Output size: model native, or fitted into 3840x2160 with an antialiased resample (e.g. x2 on 1440p) | Built, fused into the output kernel |
| Engine cache per GPU and TensorRT version, rebuilt in the background when the capture size changes | Built (`%LOCALAPPDATA%\PS5DirectView\nire\engines`) |
| Default model per GPU when none is chosen | Built: NIRE models trained on open 4K film footage ship in `models\` ([MODELS.md](MODELS.md)) |
| TensorRT engine build (Python and in-app from `.onnx`), version/GPU sidecar | Built |
| PyTorch vs TensorRT numerical validation | Built (`validate_engine.py`), needs a GPU |
| Benchmarks with median / P95 / P99, preset sweep | Built (`benchmark.py`), needs a GPU |
| Quality evaluation vs bilinear/bicubic on unseen sessions | Built (`evaluate.py`) |
| In-app stage: CUDA/D3D11 interop, no CPU copies, at most one frame on the GPU, tiling, timings, drop count | Built (`src/experimental/nire/`) |
| Trained weights | Shipped in the NVIDIA download (`models\nire`): NIRE small x2 (the default on light cards and on bigger captures) and NIRE base x2 (the default on medium and heavy cards), plus four ready-made upscalers from OpenModelDB to pick by hand ([MODELS.md](MODELS.md), "Extra models"). A model trained on your own game's captures can still do better. |
| RTX 2070 Super benchmark numbers | **Not measured yet.** Needs your PC: `PS5DirectView-SelfCheck.exe` builds and times the default models and writes a report ([GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)). |
| NIRE-T1 (temporal) | Not built. Design notes below. |
| INT8 | Not built. Notes below. |
| HDR | Out of scope by decision: NIRE stays 8-bit SDR end to end, which keeps the path short. Dataset QC rejects HDR frames so they never reach training. |

What is tested: 55 Python tests (model shapes, untrained model is exactly
bilinear, re-parameterised blocks fold exactly, tiled output equals full-frame
output in float64, losses, degradation, every QC check, `import_model.py` on
hand-built models with known answers, and a CPU train -> resume -> FP32/FP16
ONNX export -> ONNX Runtime check); the C++ tests (JSON and sidecar parsing,
engine cache names, tiling, and a CPU run of the exact per-pixel resample code
the GPU uses, which checks that tiles + resampling give the same image as one
full-frame pass and write every output pixel exactly once). The NVIDIA release
build compiles the whole stage, D3D11 interop included, with MSVC and nvcc 13.5
against TensorRT 11.5 (kernels for `sm_75`, `sm_86`, `sm_89`, `sm_120`) and runs
those C++ tests on Windows. Nothing has run on a GPU yet, so the first real run
on your PC is the first end-to-end test. On a synthetic test
set a "small" model reached +1.9 dB PSNR over bilinear after 1,000 CPU steps,
which shows the pipeline learns; it says nothing about game footage.

## Reality check

Read this before buying anything or recording hours of footage.

**1. Speed on an RTX 2070 Super.** The original target was 1440p -> 4K in
8-15 ms of inference. That is only plausible for a *small* network. Analytic
cost per frame (`python tools/nire/estimate_cost.py`):

| Preset | 1440p -> 4K | 1080p -> 4K | Parameters |
|---|---|---|---|
| tiny (16 ch, 2 blocks) | 27 GFLOP | 19 GFLOP | 15 k |
| small (32 ch, 3 blocks) | 123 GFLOP | 75 GFLOP | 67 k |
| base (48 ch, 4 blocks) | 337 GFLOP | 199 GFLOP | 183 k |

The network runs its body at half the input resolution (pixel unshuffle) so
x1.5 needs no wasted 2x pass. "tiny" and "small" have a realistic chance of
fitting the budget in FP16; "base" probably does not. Large published SR
models (ESRGAN/SwinIR class, thousands of GFLOP) are impossible in real time
on this GPU. These are estimates, not measurements: run `benchmark.py
--presets tiny,small,base` on the 2070 Super before training anything big.

**2. Capture card.** Cheap USB cards (MS2109/MS2130) deliver at most 1080p,
even with a 4K signal in. 1440p input needs a card that actually outputs
1440p. With a 1080p card use the x2 config (`configs/sr1_small_1080p_to_4k.yaml`).

**3. Display.** The output is 4K. On a 1440p or 1080p monitor DirectView just
scales it back down, which costs time and gains little. NIRE is for 4K displays.

**4. Latency and frame rate.** NIRE is in the frame path, so its whole
processing time is added to every frame. At 60 fps capture the budget is
16.7 ms per frame; when NIRE is slower, frames are dropped (and counted in the
tab), never queued. The 30 fps target means about half of a 60 Hz signal is
dropped. Games in a 30 fps mode lose nothing.

**5. Training targets are not ground truth.** The PS5 outputs one resolution at
a time, so the same instant can't be captured at 1440p and 4K. NIRE takes 4K
captures as the target and synthesises the lower-resolution input
(`nire/degrade.py`). PS5 "4K" is usually not native 4K either (checkerboard,
TAAU, FSR, PSSR), so the model learns to reproduce the console's own 4K
output, not a true native image.

**6. You need 4K captures for training.** Either a capture device that records
4K (for the targets only; DirectView's own card can stay 1080p/1440p), or the
PS5's own screenshots (Create button) with the console set to 4K and HDR off,
which are lossless 3840x2160 PNGs.

**7. No GAN.** Adversarial training invents texture and flickers between
frames. It is deliberately left out; add it only if an A/B on unseen footage
shows a measurable gain with no new artefacts.

## Software stack

Checked against NVIDIA's documentation and headers in November 2026:

| Component | Use | Why |
|---|---|---|
| NVIDIA driver | R580 or newer | Required by CUDA 13.x |
| CUDA Toolkit | 13.x (Windows, with Visual Studio integration) | TensorRT 11.4/11.5 is built against CUDA 13.4+ |
| TensorRT | 11.x SDK zip for Windows | Supports compute capability 7.5 (Turing / RTX 2070 Super) |
| Python | 3.10-3.12 | PyTorch wheels |
| PyTorch | A CUDA build your driver supports (pytorch.org) | Turing is supported by current builds |
| ONNX / onnxscript / ONNX Runtime | From `requirements.txt` | Export + CPU check |
| `tensorrt` Python wheel | Same major.minor as the SDK | `build_engine.py`, `validate_engine.py` |

Run `python tools/nire/check_env.py` to see what is installed and what is wrong.

Two TensorRT 11 facts the tools are built around:

- **Every network is strongly typed.** There is no FP16 builder flag any more;
  the precision of the ONNX file is the precision of the engine. Export with
  `--precision fp16` (default) for an FP16 engine.
- **Engines are tied to the TensorRT version and the GPU.** Every engine gets a
  `.json` sidecar with both; DirectView checks it and tells you to rebuild
  instead of failing with an opaque error.

## Workflow

All commands run from `tools/nire/`.

### 1. Record

- PS5: Settings > Screen and Video > Video Output: 4K, **HDR off**, RGB range
  **full** (or set the card to the matching range).
- One folder per capture session and game. Different places, times of day and
  scenes in different sessions, because validation is done on whole sessions
  the model never saw.

```
dataset/gta6/2026-11-29_city_night/000001.png
dataset/gta6/2026-11-30_desert_day/000001.png
```

From a lossless 4K recording, extract a few frames per second (more is mostly
duplicates):

```
ffmpeg -i city_night.mkv -vf "fps=2" -pix_fmt rgb24 dataset/gta6/2026-11-29_city_night/%06d.png
```

Several thousand varied frames per game is a reasonable start.

### 2. Check

```
python check_dataset.py --config configs/sr1_small_1440p_to_4k.yaml --report qc.json
```

It fails on: unreadable files, wrong or mixed sizes, sizes not divisible by
the scale, 16-bit or non-RGB images, HDR-tagged PNGs (cICP PQ/HLG),
misaligned LR/HR pairs (paired layout only) and validation frames that
duplicate training frames. It warns on: non-sRGB ICC profiles, frames that
look limited-range (16-235), heavy white clipping that suggests an HDR->SDR
tone-map, and exact or near-duplicate frames (pause menus, static scenes).
The pixel checks are heuristics and say so.

### 3. Train

```
python train.py --config configs/sr1_small_1440p_to_4k.yaml
python train.py --config configs/sr1_small_1440p_to_4k.yaml --resume
```

Defaults are sized for 8 GB: FP16 autocast (Turing has no BF16), 128 px LR
patches, 32 patches per step, gradient clipping, cosine schedule. If you run
out of memory, lower `train.batch_frames` or `data.lr_patch` and raise
`train.accumulate`; the script saves `last.pth` and exits cleanly. Close
DirectView while training. `log.csv` records loss parts and peak VRAM;
`best.pth` is chosen by PSNR on the held-out sessions, reported next to plain
bilinear so you can see the actual gain. For bigger experiments on another
GPU (cloud or a friend's PC), copy the dataset and run the same command; the
result is still deployable on the 2070 Super as long as you keep the preset.

Two things in the configs make a small model better without making it
slower in DirectView:

- `model.rep: true` trains every 3x3 conv as a 3x3 + 1x1 (+ identity) block.
  The extra branches make training easier; `export_onnx.py` folds them into
  one plain 3x3 conv, so the exported model has exactly the cost of the plain
  preset. This is the RepVGG / ECBSR technique used by most fast SR models.
- `train.ema: 0.999` keeps a running average of the weights. Validation,
  `best.pth` and exports use the average, which is usually a little better and
  steadier than the last step's weights; `--resume` continues the raw weights.

Neither has been measured on game footage yet; compare against
`--set model.rep=false --set train.ema=0` with `evaluate.py` if in doubt.

Loss weights (`loss:` in the config): `charbonnier_weight` 1.0, `ssim_weight`
0.2, `edge_weight` 0.1, perceptual 0. These are starting points, not tuned
values. To study them, train short runs that differ in one weight
(`--set loss.edge_weight=0.3 --set train.out=checkpoints/edge03`) and compare
with `evaluate.py` and the saved crops. Record what you find here:

| Run | Weights | PSNR / SSIM (unseen) | Notes (sharpness, ringing, shimmer) |
|---|---|---|---|
| | | | |

### 4. Evaluate

```
python evaluate.py --checkpoint checkpoints/gta6/best.pth --data dataset --game gta6 --save-crops crops/
```

Per-session PSNR/SSIM for NIRE, bicubic and bilinear on held-out sessions,
plus side-by-side crops (bicubic | NIRE | target). Look at the crops: a PSNR
gain with new shimmer or invented detail is not a win.

### 5. Export and build

```
python export_onnx.py --checkpoint checkpoints/gta6/best.pth --output exports/gta6.onnx
python build_engine.py --onnx exports/gta6.onnx --engine exports/gta6.engine --input-size 2560x1440
python validate_engine.py --checkpoint checkpoints/gta6/best.pth --engine exports/gta6.engine \
    --frames dataset/gta6/2026-11-30_desert_day
python benchmark.py --engine exports/gta6.engine --input-size 2560x1440
```

`export_onnx.py` refuses untrained checkpoints (an untrained NIRE is exactly
bilinear, by design) unless `--allow-untrained` is passed for pipeline tests.
It writes `<name>.nire.json` next to the model (see "Model sidecar" below);
`--name` sets the name DirectView shows. The precision of the ONNX file is the
precision of the engine (TensorRT 11 is strongly typed), so `--precision fp16`
(the default) is the fast one.

You can skip `build_engine.py`: select the `.onnx` in DirectView and it builds
an engine for your GPU on first use (a few minutes; frames pass through
unchanged meanwhile). Engines are cached in
`%LOCALAPPDATA%\PS5DirectView\nire\engines`, named after the model, GPU,
TensorRT version and input size, and keyed on the model file's size and date,
so a re-exported model or a driver/TensorRT update gets a fresh engine instead
of a stale one. The cache works for models in read-only folders too. Each
capture size gets its own engine: switching from 1080p to 1440p builds a new
one in the background while frames pass through. Only one engine builds at a
time (NIRE and RIFE share the builder), and they share one timing cache per GPU,
which makes later builds faster.

### 5b. Use a model you didn't train

Any ONNX super-resolution model with one image input (1 x 3 x H x W) can run in
NIRE, for example an x2 or x4 "compact" model from the community. Run it
through `import_model.py` first:

```
python import_model.py --onnx 2x_compact.onnx --output models/2x_compact_fp16.onnx --fp16 \
    --name "Compact x2" --license CC-BY-4.0 --source-url https://example.com/model
```

On the CPU, with no GPU needed, it measures the scale, the input multiple the
model needs (models that pixel-unshuffle by 4 need sizes in multiples of 4),
the value range (0..1, 0..255 or -1..1, by checking which one reproduces a
smooth test image) and the receptive radius (from an impulse response, for
seam-free tiles). With `--fp16` it converts the weights to FP16 and checks the
difference. It then writes the sidecar. Colour order can't be measured: pass
`--color-order bgr` for models trained on OpenCV images. Models that make the
image smaller, have more than one input, or don't reproduce a smooth image in
any range are refused with the reason.

Keep the cost in mind (Reality check, point 1). On an RTX 2070 Super, stay
with "compact"-sized models (a few hundred GFLOP per 1440p frame at most);
ESRGAN-sized models are for much faster GPUs, and even there not in real time
at 4K. A model that needs more than the frame budget makes DirectView repeat
frames.

### 6. Run in DirectView

Open **Experimental > NIRE**, pick the `.engine` or `.onnx`, and switch it on.
The NVIDIA download has NIRE built in, with the TensorRT DLLs next to the exe.
To build DirectView with NIRE yourself instead:

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DDIRECTVIEW_ENABLE_NIRE=ON -DTENSORRT_ROOT=C:/TensorRT-11.x
cmake --build build --config Release
```

and copy TensorRT's DLLs (`nvinfer_11.dll`, `nvonnxparser_11.dll` and the
`nvinfer_builder_resource*.dll` files from `TensorRT/bin`) next to
`PS5DirectView.exe`. The CUDA runtime is linked statically.
With no model picked, DirectView uses the default model for your GPU if one is
installed, and says so if none is.

**Output size**: "Fit 4K" (default) shows the model's output as is when it is
4K or smaller, and resamples it down to fit 3840x2160 when it is bigger (an x2
model on 1440p makes 5120x2880). The resample is an antialiased tent filter
fused into the output kernel, so it costs no extra pass or buffer. "Model
native" keeps the full output size (DirectView then scales it for the window).

The card shows the model (name, scale, output size, and padding if any), state,
backend, stage time (median/P95/P99), inference time, frames processed and
dropped, and VRAM.

## Inference path

Per frame, on the render thread (`src/experimental/nire/NireStage.cpp`):

1. The renderer converts the capture to BGRA8 (`rgbTexture_`), as before.
2. NIRE maps that texture and its 4K output texture into CUDA
   (`cudaGraphicsMapResources` orders this after the D3D11 work, no CPU wait).
3. A kernel packs BGRA8 into the engine's NCHW input buffer (FP16 or FP32, as
   the model file says), in the model's channel order and value range. When
   the model needs sizes in multiples of 4 or 8, the input is padded by
   repeating the edge pixels (models handle that far better than black).
4. The engine runs (context, buffers and weights created once). The first
   run after a size change is a plain `enqueueV3`; from then on it is
   captured once as a CUDA graph and replayed with a single launch, which
   saves CPU launch work and the gaps between kernels. If the graph can't be
   captured, the log says why and plain `enqueueV3` is used instead. Set the
   environment variable `DIRECTVIEW_TRT_CUDA_GRAPH=0` to turn graphs off.
5. A kernel writes the result into the output texture, cropping the padding
   and resampling to the output size if needed; unmapping orders it before the
   present pass.

No CPU copies, no disk, no frame queue. Buffers are allocated once per shape
and reused. Timings use CUDA events that are read back later, so measuring
adds no sync point. At most one NIRE frame is on the GPU at a time: if the
previous one isn't finished when a new capture arrives, DirectView shows the
last output again instead of queueing work (which would add latency every
frame). Those repeats count as dropped, next to the capture sequence gaps.

Three numbers, measured separately:

- **Inference**: the engine alone (tab detail line, `benchmark.py`).
- **NIRE processing**: map + pack + inference + unpack (tab "stage" timings).
- **Capture-to-display**: DirectView's existing overlay (card timestamp to
  receive, receive to present). NIRE's time shows up in the second number.

### Tiling

Off by default. Tiles are fixed-size squares with overlap; edge tiles shift
inward instead of shrinking, and only the centre of each tile is kept. When
the overlap is at least the model's receptive radius (written into the
`.nire.json`), tiled output is identical to full-frame output, which is
tested, including with the output resample. DirectView raises a too-small overlap automatically and says so.
"Auto" uses tiles only when the full frame does not fit (out of memory or
outside the engine's shape profile); "On" always tiles. Benchmark both with
`benchmark.py --tile 512` before turning it on; for these small models full
frame is expected to be faster.

### Out of memory

Engine load checks free VRAM first. A failed allocation, while loading or
running, stops the stage with a message (or, with tiling on Auto, switches to
tiles) and frames pass through. DirectView keeps running.

## Model sidecar

Every model can have `<model>.nire.json` next to it (for a `.engine`, the
engine's own `.json` is read if there is no `.nire.json`). `export_onnx.py`
and `import_model.py` write it. All fields are optional; unknown ones are
ignored, so files from newer tools still load.

| Field | Meaning | Default |
|---|---|---|
| `schema` | 2 (schema 1, from older NIRE exports, still loads) | |
| `kind` | `"upscaler"`; anything else is refused | upscaler |
| `name` | Shown in DirectView | file name |
| `arch` | Informational, e.g. `nire-sr1` | |
| `scale` | Checked against the engine's real shapes, which win | measured |
| `input_multiple` | Input width/height must be a multiple of this; DirectView pads | 1 |
| `receptive_radius` | Input pixels one pixel's influence reaches; the minimum tile overlap | 32 |
| `color_order` | `"rgb"` or `"bgr"` | rgb |
| `input_range`, `output_range` | Tensor values for black and white, e.g. `[0, 255]` or `[-1, 1]` | `[0, 1]` |
| `precision` | Informational; the file's real precision decides | |
| `trained` | `false` shows a warning (an untrained NIRE is bilinear) | |
| `license`, `source_url` | Where the weights come from | |

Model folders: models are found wherever you pick them. With no model picked,
`NireDefaultModelPath` (`src/experimental/nire/NireDefaultModel.cpp`) picks the
default for your GPU class and capture size from `models\manifest.json` next
to the exe (or your own manifest in `%LOCALAPPDATA%\PS5DirectView\models`).
Which file each GPU gets, why, and how to make your own model the default:
[MODELS.md](MODELS.md).

## Not built yet

**NIRE-T1 (temporal).** Planned only after SR1 is trained and measured. Design:
one previous output frame (never future frames), a lightweight flow or
feature alignment, a per-pixel confidence that falls with motion error,
occlusion and scene-cut detection that discards history, and a fallback to the
SR1 result when confidence is low. It must stay optional, and SR1 must never
depend on it. The Experimental tab has no switch for it until it is built. Any warp should run in FP32
(FP16 grid coordinates are only about 0.6 px accurate at 2560 wide).

**INT8.** TensorRT 11 uses explicit quantization (Q/DQ nodes in the ONNX, for
example from NVIDIA Model Optimizer) instead of the old calibrator API. Turing
does have INT8 tensor cores, but for models this small the gain over FP16 is
not guaranteed and quantization can band smooth gradients. Benchmark FP16
first; try INT8 only if FP16 misses the budget.

**HDR.** Dropped by decision. NIRE is 8-bit SDR end to end (BGRA8 in, BGRA8 out) with no tone-mapping or colour-space conversion in the frame path. Capture and train with HDR off on the PS5.
