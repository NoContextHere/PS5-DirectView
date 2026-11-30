# Default models per GPU

DirectView ships a default upscaler (NIRE) and a default frame-generation
model (RIFE) for every NVIDIA GPU that TensorRT 11 supports, so both work
without picking a file. Lighter models go to older and smaller cards (GTX 16,
RTX 20, small RTX 30), heavier ones to RTX 30 and RTX 40 / 50. A file you pick
in **Experimental** always wins over the default.

> **What is measured and what is not.** Quality below is measured on open
> test footage on a CPU, with the exact files that ship. Speed is not: there
> was no GPU to time them on. The cost column (GFLOP per frame) is a guide to
> how heavy a model is, not milliseconds. The classes are set so each model
> has room to spare on its cards, but only your PC can confirm it: see
> "Check it on your PC" at the end.

## What your GPU gets

| GPU class | Cards | Upscaler (capture up to 1080p / 1440p) | Frame generation (frames up to 1080p / 1440p / above) |
|---|---|---|---|
| light | GTX 16, RTX 20 (2060-2080 Super), RTX 3050 / 3060, any card under 6 GB | NIRE small / NIRE small | RIFE 4.25 lite / 4.25 lite / 4.25 at half-size flow |
| medium | RTX 2080 Ti, RTX 3060 Ti-3090 Ti, RTX 4060 / 4060 Ti, RTX 5060 / 5060 Ti | NIRE base / NIRE small | RIFE 4.25 / 4.25 / 4.25 at half-size flow |
| heavy | RTX 4070 and up, RTX 5070 and up, newer | NIRE large / NIRE base | RIFE 4.25 heavy / 4.25 / 4.25 at half-size flow |
| not supported | GTX 10 and older (before Turing) | none, with the reason | none, with the reason |

* The **upscaler** looks at the capture size. All three are x2 models; on a
  1440p capture DirectView fits the 2880p result to 3840x2160. A capture wider
  than 2560 pixels (4K) is not upscaled by default.
* **Frame generation** looks at the frame RIFE gets, which is the upscaled
  frame when NIRE is on. Above 1440p it estimates motion at half size (flow
  scale 0.5), the setting RIFE's authors recommend for 4K.
* The RTX 2070 Super (8 GB) is **light**: NIRE small and RIFE 4.25 lite. Both
  stages at once (1080p -> 4K, then RIFE on the 4K frame) is a lot of work for
  that card; switch on one stage first and watch the HUD timings.

How the class is decided (`src/experimental/ModelCatalog.h`): the generation
comes from the CUDA compute capability (7.5 = Turing, 8.6 = Ampere, 8.9 = Ada,
12.0 = Blackwell), then small chips move down one class by SM count
(RTX 30 under 30 SMs, RTX 40 / 50 under 40 SMs), an RTX 2080 Ti / TITAN RTX
(64+ SMs) moves up to medium, and any card with less than 6 GB stays light.
The log line `Default upscaler:` / `Default RIFE model:` names the class and
the file that was chosen.

## How the frame-generation models were picked

Every RIFE 4.x model that had public weights was scored on 21 moving 60 fps
triplets from Big Buck Bunny (CC-BY 3.0): RIFE makes the middle frame from the
first and last, and the result is compared with the real middle frame (PSNR,
SSIM). FP32 on a CPU, 1920x1080, `tools/models/eval_fg.py`.

{{FG_TABLE}}

What the table says:

* At 1080p every model is within about 0.6 dB of the others on average and
  the medians are almost equal; they differ on the hard frames (fast motion),
  where the heavier models make fewer mistakes. The cost differs six-fold, so
  the picks follow the cost: **4.25 lite** (47 GFLOP) for light cards,
  **4.25** (93 GFLOP, better on fast motion) for medium, **4.25 heavy**
  (294 GFLOP, best of the exportable models) for heavy cards up to 1080p.
* Half-size flow (0.5) is clearly worse at 1080p for every model, so it is
  only used above 1440p. On the same triplets scaled to 4K size (motion in
  pixels doubled) {{FG_4K}}
* "Beats blend" counts are low because the footage is a compressed video:
  on nearly still shots a 50/50 blend of two frames averages away the encoder
  noise and scores well. The mean and the fast-motion shots are what matter.
* 4.15 lite scored highest on average, but the exporter (`tools/rife`) only
  builds 4.22-4.26 networks. It is a candidate if it gets added there.
* 4.26 was the original target; 4.25 scores the same or a little better at the
  same cost, so 4.25 ships.

## How the upscalers were made

**Ready-made models first.** `omdb_scan.py` lists every 2x model on
OpenModelDB that DirectView may redistribute (permissive licence, no
NonCommercial / NoDerivatives / unknown licence) and is light enough to be
plausible in real time. All 26 were scored on 33 crops of lossless 4K film
frames (Sintel, Tears of Steel: Xiph.org's archive; plus Big Buck Bunny 4K),
scaled down to half size the way a capture is, once clean and once with
capture-card damage (4:2:0 colour + JPEG q90, like a cheap MJPEG card).
PSNR / SSIM on luma, GMSD, LPIPS (perceptual, lower is better):

{{SR_READYMADE}}

None of them is usable as a default: the ones small enough for a light card
(SuperUltraCompact, 185 GFLOP) are worse than a plain Lanczos resize, and the
ones that beat Lanczos (SPAN 48, Compact) cost 1,700-2,500 GFLOP per 1080p
frame, ten times the budget of even a heavy card at 60 fps.

**So DirectView trains its own.** The NIRE network (`tools/nire`) runs its
body at half the input resolution and adds its result on top of a bilinear
upscale, which keeps it cheap. Three sizes were trained on a CPU
(`tools/models/configs/default_*_x2.yaml`) from 329 crops of 200 *other*
Sintel and Tears of Steel 4K frames (`make_trainset.py`; never a test frame or
anything within 300 frames of one), with random capture damage: area /
bilinear / bicubic downscaling, 4:2:0 colour, light blur and noise, and JPEG
on a quarter of the samples.

{{SR_TRAINED}}

{{SR_VERDICT}}

## Your own default

DirectView reads `%LOCALAPPDATA%\PS5DirectView\models\manifest.json` before
the shipped `models\manifest.json` next to the exe. To make your own model
the default for your GPU class:

1. Copy the shipped `manifest.json` into `%LOCALAPPDATA%\PS5DirectView\models\`.
2. Put your model next to it, e.g. `nire\my-upscaler.onnx` with its
   `.nire.json` (`tools/nire/import_model.py` writes one for any ONNX
   upscaler) or `rife\my-rife.onnx` with its `.onnx.json`
   (`tools/rife/export_onnx.py`).
3. Point the first rule of that kind at it, e.g.
   `{"match": ["light"], "file": "nire/my-upscaler.onnx"}`.

Rules are tried top to bottom; the first one whose `match` fits your GPU
(class `light` / `medium` / `heavy`, family `gtx16` / `rtx20` / `rtx30` /
`rtx40` / `rtx50` / `newer`, or `any`), whose `max_long_side` fits the frame
and whose file exists wins. If your manifest has no rule for a kind, or is
broken, the shipped one is used and the log says why.

To change what ships, edit `tools/models/defaults.json` and rebuild the pack
(`tools/models/README.md`).

## Check it on your PC

The defaults are a starting point that should run on every card of its
class. To see what yours really does:

1. Leave the model field empty in **Experimental**, switch NIRE or RIFE on and
   look at the log (`%LOCALAPPDATA%\PS5DirectView\logs`): it names the class
   and the file chosen.
2. Watch the HUD timings (F9). If the upscaler or RIFE takes longer than a
   frame, DirectView repeats frames instead of stalling; pick a lighter file
   from `models\` in the Experimental tab (e.g. `nire_small_x2.onnx` or
   `rife_v4.25-lite_s1.0_fp16.onnx`).
3. `tools/nire/benchmark.py` and docs/RIFE-FRAME-GENERATION.md section 7 time
   the models on your GPU.

## Licences

The RIFE weights are Practical-RIFE's (hzwer), MIT. The NIRE weights were
trained by this project on Blender Foundation films (CC-BY 3.0) and are
under DirectView's own licence (AGPL-3.0). `models\LICENSES.md` lists every
file with its source.
