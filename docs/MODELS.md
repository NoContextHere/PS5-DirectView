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
> has room to spare on its cards, but only your PC can confirm it: run
> `PS5DirectView-SelfCheck.exe` ([GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)) and
> see "Check it on your PC" at the end.

## What your GPU gets

| GPU class | Cards | Upscaler (capture up to 1080p / 1440p) | Frame generation (frames up to 1080p / 1440p / above) |
|---|---|---|---|
| light | GTX 16, RTX 20 (2060-2080 Super), RTX 3050 / 3060, any card under 6 GB | NIRE small / NIRE small | RIFE 4.25 lite / 4.25 lite / 4.25 lite |
| medium | RTX 2080 Ti, RTX 3060 Ti-3090 Ti, RTX 4060 / 4060 Ti, RTX 5060 / 5060 Ti | NIRE base / NIRE small | RIFE 4.25 / 4.25 / 4.25 lite |
| heavy | RTX 4070 and up, RTX 5070 and up, newer | NIRE base / NIRE base | RIFE 4.25 heavy / 4.25 / 4.25 |
| not supported | GTX 10 and older (before Turing) | none, with the reason | none, with the reason |

* The **upscaler** looks at the capture size. It is an x2 model; on a 1440p
  capture DirectView fits the 2880p result to 3840x2160. A capture wider than
  2560 pixels (4K) is not upscaled by default. Medium cards get the bigger
  NIRE base on captures up to 1080p and NIRE small above that; heavy cards
  get NIRE base up to 1440p (base costs 2.6 times small).
* **Frame generation** looks at the frame RIFE gets, which is the upscaled
  frame when NIRE is on, and steps down a model as frames get bigger (a 4K
  frame costs four times a 1080p one). All defaults estimate motion at full
  size (flow scale 1.0); see below for why not 0.5.
* The RTX 2070 Super (8 GB) is **light**: NIRE small and RIFE 4.25 lite. Both
  stages at once (1080p -> 4K, then RIFE on the 4K frame) is a lot of work for
  that card; switch on one stage first and watch the stage timings in the
  stats overlay (H).

How the class is decided (`src/experimental/ModelCatalog.h`): the generation
comes from the CUDA compute capability (7.5 = Turing, 8.6 = Ampere, 8.9 = Ada,
12.0 = Blackwell), then small chips move down one class by SM count
(RTX 30 under 30 SMs, RTX 40 / 50 under 40 SMs), an RTX 2080 Ti / TITAN RTX
(64+ SMs) moves up to medium, and any card with less than 6 GB stays light.
The log line `Default upscaler:` / `Default RIFE model:` names the class and
the file that was chosen.

## How the frame-generation models were picked

Ten RIFE 4.x versions with public weights (4.6 to 4.26) were scored on 21
moving 60 fps triplets from Big Buck Bunny (CC-BY 3.0): RIFE makes the middle
frame from the first and last, and the result is compared with the real
middle frame (PSNR, SSIM). FP32 on a CPU, 1920x1080, `tools/models/eval_fg.py`.

| Model | Flow scale | PSNR mean | PSNR median | SSIM | Beats blend | GFLOP @1080p | Params |
|---|---|---|---|---|---|---|---|
| rife-v4.15.lite | 1.0 | 35.21 | 36.80 | 0.9677 | 7/21 | 110 | 2.6 M |
| rife-v4.25.heavy | 1.0 | 35.01 | 36.89 | 0.9675 | 8/21 | 294 | 21.7 M |
| rife-v4.25 | 1.0 | 34.90 | 36.92 | 0.9657 | 7/21 | 93 | 5.7 M |
| rife-v4.26 | 1.0 | 34.80 | 36.83 | 0.9657 | 7/21 | 93 | 5.7 M |
| rife-v4.25.lite | 1.0 | 34.60 | 36.92 | 0.9683 | 8/21 | 47 | 5.6 M |
| rife-v4.6 | 1.0 | 34.56 | 36.97 | 0.9644 | 7/21 | 175 | 5.3 M |
| rife-v4.22 | 1.0 | 34.42 | 36.76 | 0.9680 | 6/21 | 241 | 9.3 M |
| rife-v4.26.heavy | 1.0 | 34.35 | 36.87 | 0.9650 | 7/21 | 106 | 5.7 M |
| rife-v4.6 | 0.5 | 34.25 | 36.94 | 0.9609 | 7/21 | 44 | 5.3 M |
| rife-v4.22.lite | 1.0 | 34.24 | 36.86 | 0.9664 | 7/21 | 106 | 4.9 M |
| rife-v4.17.lite | 1.0 | 34.19 | 36.87 | 0.9632 | 7/21 | 110 | 2.6 M |
| blend |  | 33.24 | 31.82 | 0.9572 | 0/21 | 0 |  |
| rife-v4.15.lite | 0.5 | 32.94 | 34.32 | 0.9614 | 6/21 | 37 | 2.6 M |
| rife-v4.22.lite | 0.5 | 31.78 | 32.55 | 0.9445 | 6/21 | 36 | 4.9 M |
| rife-v4.25.lite | 0.5 | 31.55 | 33.13 | 0.9341 | 5/21 | 26 | 5.6 M |
| rife-v4.25 | 0.5 | 31.40 | 31.88 | 0.9450 | 6/21 | 35 | 5.7 M |
| rife-v4.26 | 0.5 | 31.29 | 31.34 | 0.9436 | 6/21 | 35 | 5.7 M |
| rife-v4.22 | 0.5 | 31.29 | 30.06 | 0.9401 | 6/21 | 97 | 9.3 M |
| rife-v4.26.heavy | 0.5 | 30.86 | 29.57 | 0.9339 | 6/21 | 43 | 5.7 M |
| rife-v4.25.heavy | 0.5 | 30.81 | 30.70 | 0.9376 | 6/21 | 88 | 21.7 M |
| rife-v4.17.lite | 0.5 | 30.66 | 29.89 | 0.9375 | 5/21 | 37 | 2.6 M |

What the table says:

* At 1080p every model is within about 0.6 dB of the others on average and
  the medians are almost equal; they differ on the hard frames (fast motion),
  where the heavier models make fewer mistakes. The cost differs six-fold, so
  the picks follow the cost: **4.25 lite** (47 GFLOP) for light cards,
  **4.25** (93 GFLOP, better on fast motion) for medium, **4.25 heavy**
  (294 GFLOP, best of the exportable models) for heavy cards up to 1080p.
* Half-size flow (scale 0.5, which RIFE's authors suggest for 4K) is clearly
  worse at 1080p for every model. To check 4K, the shipped files ran on the
  triplets scaled to twice the size (motion in pixels doubled), 1024x1024
  crops: 4.25 lite 41.32 dB, 4.25 41.51, 4.25 heavy 41.51, 4.25 at half-size
  flow 37.73, a 50/50 blend 39.30. Half-size flow lost there too, so no
  default uses it. Above 1440p the defaults step down to a lighter model
  instead (4.25 lite at 4K costs about as much as 4.25 at half-size flow).
  Real 4K footage with very fast pans may behave differently; you can still
  export a 0.5 model yourself (`tools/rife/export_onnx.py --scale 0.5`).
* "Beats blend" counts are low because the footage is a compressed video:
  on nearly still shots a 50/50 blend of two frames averages away the encoder
  noise and scores well. The mean and the fast-motion shots are what matter.
* 4.15 lite scored highest on average, but only by 0.3 dB over 4.25 on 21
  triplets (the medians are equal), at 2.3 times the cost of 4.25 lite. It
  ships as an extra you can pick, together with the other versions in the
  table (see "Extra models" below).
* 4.26 was the original target; 4.25 scores the same or a little better at the
  same cost, so 4.25 ships.

## How the upscalers were made

**Ready-made models first.** `omdb_scan.py` lists every 2x model on
OpenModelDB that DirectView may redistribute (permissive licence, no
NonCommercial / NoDerivatives / unknown licence) and is light enough to be
plausible in real time. All 25 were scored on 33 crops of lossless 4K film
frames (Sintel, Tears of Steel: Xiph.org's archive; plus Big Buck Bunny 4K),
scaled down to half size the way a capture is, once clean and once with
capture-card damage (4:2:0 colour + JPEG q90, like a cheap MJPEG card).
PSNR / SSIM on luma, GMSD, LPIPS (perceptual, lower is better):

| Model | Arch | PSNR clean | PSNR card | SSIM | GMSD | LPIPS card | GFLOP 1080p->4K | Params |
|---|---|---|---|---|---|---|---|---|
| lanczos | filter | 38.75 | 37.25 | 0.9466 | 0.0605 | 0.1736 | 0 |  |
| bicubic | filter | 38.26 | 37.02 | 0.9430 | 0.0633 | 0.1639 | 0 |  |
| 2x-spanx2-ch48 | SPAN | 39.50 | 36.94 | 0.9571 | 0.0503 | 0.1280 | 1722 | 2221 k |
| 2x-HFA2k-compact-multijpg | Compact | 38.11 | 36.76 | 0.9494 | 0.0496 | 0.1242 | 2482 | 601 k |
| 2x-NomosUni-compact-multijpg | Compact | 38.80 | 36.75 | 0.9452 | 0.0497 | 0.0931 | 2482 | 601 k |
| 2x-Compact-Pretrain | Compact | 37.70 | 36.61 | 0.9445 | 0.0559 | 0.1067 | 2482 | 601 k |
| 2x-UltraCompact-Pretrain | Compact | 37.58 | 36.53 | 0.9433 | 0.0560 | 0.1193 | 1259 | 305 k |
| bilinear | filter | 36.74 | 36.20 | 0.9267 | 0.0752 | 0.1893 | 0 |  |
| 2x-HFA2kAVCCompact | Compact | 36.22 | 35.42 | 0.9357 | 0.0570 | 0.1256 | 2482 | 601 k |
| 2x-HFA2kAVCOmniSR | OmniSR | 36.91 | 35.41 | 0.9436 | 0.0517 | 0.1179 | 3512 | 785 k |
| 2x-SuperUltraCompact-Pretrain | Compact | 34.96 | 34.63 | 0.9132 | 0.0894 | 0.1723 | 185 | 45 k |
| 2x-DigitalFlim-SuperUltraCompact | Compact | 34.96 | 34.63 | 0.9132 | 0.0894 | 0.1723 | 185 | 45 k |
| 2x-NomosUni-span-multijpg-ldl | SPAN | 36.51 | 34.62 | 0.9422 | 0.0478 | 0.1013 | 1722 | 2221 k |
| 2x-Futsuu-Anime | Compact | 34.19 | 33.71 | 0.9226 | 0.0836 | 0.1810 | 2482 | 601 k |
| 2x-NomosUni-span-multijpg | SPAN | 34.56 | 33.16 | 0.9379 | 0.0491 | 0.1085 | 1722 | 2221 k |
| 2x-ModernSpanimationV1 | SPAN | 32.95 | 32.62 | 0.9162 | 0.0787 | 0.1449 | 3063 | 3940 k |
| 2x-HFA2kCompact | Compact | 32.94 | 32.52 | 0.8963 | 0.0911 | 0.1780 | 2482 | 601 k |
| 2x-MLP-StarSample-V1-0 | Compact | 32.71 | 32.48 | 0.8999 | 0.0779 | 0.1635 | 2482 | 601 k |
| 2x-AoMR-mosr | MoSR | 32.42 | 32.13 | 0.8899 | 0.0802 | 0.1278 | 17640 | 4264 k |
| 2x-HFA2k-LUDVAE-compact | Compact | 33.14 | 32.03 | 0.9018 | 0.0862 | 0.1926 | 2482 | 601 k |
| 2x-NomosUni-compact-otf-medium | Compact | 32.65 | 31.88 | 0.8812 | 0.0994 | 0.1758 | 2482 | 601 k |
| 2x-HFA2OmniSR | OmniSR | 32.22 | 31.82 | 0.8771 | 0.0840 | 0.1805 | 3512 | 785 k |
| 2x-ParimgCompact | Compact | 31.65 | 31.63 | 0.8865 | 0.0872 | 0.2181 | 2482 | 601 k |
| 2x-Text2HD-v-1 | PLKSR | 31.62 | 31.02 | 0.8635 | 0.0921 | 0.2257 | 30506 | 7369 k |
| 2x-realesrganv2-animevideo-xsx2 | Compact | 29.81 | 29.70 | 0.8912 | 0.1021 | 0.2227 | 2482 | 601 k |
| 2x-HFA2k-LUDVAE-SPAN | SPAN | 30.69 | 29.51 | 0.8501 | 0.0758 | 0.1860 | 1722 | 2221 k |
| 2x-HFA2kSPAN | SPAN | 28.30 | 27.85 | 0.8356 | 0.0938 | 0.2193 | 1722 | 2221 k |
| 2x-VHS2HD | PLKSR | 27.91 | 27.58 | 0.8564 | 0.0980 | 0.2330 | 30506 | 7369 k |

None of them is usable as a default: the ones small enough for a light card
(SuperUltraCompact, 185 GFLOP) are worse than a plain Lanczos resize, and the
ones that beat Lanczos (SPAN 48, Compact) cost 1,700-2,500 GFLOP per 1080p
frame, 20-30 times NIRE small; docs/NIRE.md ("Reality check") explains why
models that size are not real time at 4K even on much faster cards than an
RTX 2070 Super.

**So DirectView trains its own.** The NIRE network (`tools/nire`) runs its
body at half the input resolution and adds its result on top of a bilinear
upscale, which keeps it cheap. NIRE small (32 channels, 3 blocks) was trained
on a CPU (`tools/models/configs/default_small_x2.yaml`, 12,000 steps) from
329 crops of 200 *other* Sintel and Tears of Steel 4K frames
(`make_trainset.py`; never a test frame or anything within 300 frames of
one), with random capture damage: area /
bilinear / bicubic downscaling, 4:2:0 colour, light blur and noise, and JPEG
on a quarter of the samples. NIRE base (48 channels, 4 blocks,
`default_base_x2.yaml`, 8,000 steps, best checkpoint at 7,000) was trained the
same way on the same frames. A "large" config (64 channels, 6 blocks,
`default_large_x2.yaml`) is included but not trained: on a CPU it would take
days, so it is left for anyone with a GPU to train.

Scored on the same 33 test crops as the ready-made models above, run in ONNX
Runtime exactly as shipped (FP16 file):

| Model | PSNR clean | PSNR card | SSIM | GMSD | LPIPS clean | LPIPS card | GFLOP 1080p->4K | GFLOP 1440p |
|---|---|---|---|---|---|---|---|---|
| **NIRE base (shipped, medium / heavy)** | **40.08** | **38.09** | **0.9563** | **0.0474** | 0.0728 | 0.1347 | 199 | 354 |
| **NIRE small (shipped, light; medium at 1440p)** | 39.99 | 38.05 | 0.9546 | 0.0502 | 0.0779 | 0.1420 | 75 | 134 |
| Lanczos | 38.75 | 37.25 | 0.9466 | 0.0605 | 0.1126 | 0.1736 | 0 | 0 |
| bicubic | 38.26 | 37.02 | 0.9430 | 0.0633 | 0.1046 | 0.1639 | 0 | 0 |
| bilinear | 36.74 | 36.20 | 0.9267 | 0.0752 | 0.1419 | 0.1893 | 0 | 0 |
| best ready-made (2x-spanx2-ch48) | 39.50 | 36.94 | 0.9571 | 0.0503 | 0.0427 | 0.1280 | 1722 | 3061 |

NIRE small beats Lanczos on every measure: +1.2 dB on clean captures, +0.8 dB
with card damage, and clearly better on the perceptual ones (GMSD, LPIPS). It
also beats the best ready-made model on PSNR at 1/23 of its cost. SPAN 48
still scores better on LPIPS (perceptual), clearly so on clean input: it was
trained to restore texture and spends 23 times the compute on it. Models like
that are worth picking by hand on a fast card, not as defaults. This one
breaks down when exported to FP16 (7.5 dB in the export check), so four other
ready-made models ship as extras instead (see "Extra models").

NIRE base is better than NIRE small on every measure: by a small margin on
PSNR (+0.09 dB clean, +0.04 dB with card damage) and a clearer one on the
perceptual measures (GMSD about 6% lower, LPIPS 5-7% lower), so mostly in fine
detail. It costs 2.6 times as much, which is why only medium and heavy cards
get it, and medium cards only on captures up to 1080p.

FSR 1 (DirectView's built-in non-neural upscaler) is a sharpened
Lanczos-class filter; it was not scored separately here.

Limits of this test: the crops come from films, not games, and are scaled
down from real 4K the way a perfect capture would be. A PS5 renders at its
own resolution with its own anti-aliasing and sharpening, so the gain on your
games may be smaller or larger. Training on your own captures
(docs/NIRE.md) is how to get a model tuned to them.

## Extra models

The NVIDIA download also ships models that no rule picks, for you to try by
hand: in **Experimental**, click the file button next to NIRE or RIFE (it
opens in `models\nire` or `models\rife`) and choose one. They are listed in
`manifest.json` (marked `"extra": true`) and in `LICENSES.md` like the
defaults.

**Frame generation** (scores from the table above, flow scale 1.0):

| File in `models\rife` | Model | GFLOP @1080p | PSNR mean | Why it is there |
|---|---|---|---|---|
| `rife_v4.15-lite_s1.0_fp16.onnx` | RIFE 4.15 lite | 110 | 35.21 | best average score here |
| `rife_v4.6_s1.0_fp16.onnx` | RIFE 4.6 | 175 | 34.56 | older design without the feature encoder, widely used in other tools |
| `rife_v4.17-lite_s1.0_fp16.onnx` | RIFE 4.17 lite | 110 | 34.19 | to compare on your games |
| `rife_v4.18_s1.0_fp16.onnx` | RIFE 4.18 | 232 | 34.36 | to compare on your games |
| `rife_v4.22-lite_s1.0_fp16.onnx` | RIFE 4.22 lite | 106 | 34.24 | to compare on your games |
| `rife_v4.22_s1.0_fp16.onnx` | RIFE 4.22 | 241 | 34.42 | to compare on your games |
| `rife_v4.26_s1.0_fp16.onnx` | RIFE 4.26 | 93 | 34.80 | Practical-RIFE's general recommendation |
| `rife_v4.26-heavy_s1.0_fp16.onnx` | RIFE 4.26 heavy | 106 | 34.35 | to compare on your games |

All of them beat the blend in `check_pack.py` as shipped (FP16 files). The
defaults are `rife_v4.25-lite`, `rife_v4.25` and `rife_v4.25-heavy` in the
same folder. Any other RIFE 4.6 or 4.13 to 4.26 model can be exported with
`tools/rife/export_onnx.py`.

**Upscalers**, ready-made models from OpenModelDB, scored on the same 33 crops
as above (LPIPS is perceptual: lower is better):

| File in `models\nire` | Model | Licence | GFLOP 1080p->4K | PSNR clean / card | LPIPS clean / card |
|---|---|---|---|---|---|
| `2x-NomosUni-compact-multijpg.onnx` | NomosUni Compact multijpg, by Helaman | CC-BY-4.0 | 2,482 | 38.80 / 36.75 | 0.060 / 0.093 |
| `2x-Compact-Pretrain.onnx` | Compact pretrain, by zarxrax | WTFPL | 2,482 | 37.70 / 36.61 | 0.069 / 0.107 |
| `2x-UltraCompact-Pretrain.onnx` | UltraCompact pretrain, by zarxrax | WTFPL | 1,259 | 37.58 / 36.53 | 0.077 / 0.119 |
| `2x-HFA2k-compact-multijpg.onnx` | HFA2k Compact multijpg (anime), by Helaman | CC-BY-4.0 | 2,482 | 38.11 / 36.76 | 0.079 / 0.124 |
| (default) `nire_base_x2.onnx` | NIRE base | AGPL-3.0 | 199 | 40.08 / 38.09 | 0.073 / 0.135 |
| (default) `nire_small_x2.onnx` | NIRE small | AGPL-3.0 | 75 | 39.99 / 38.05 | 0.078 / 0.142 |
| (for comparison) Lanczos | | | 0 | 38.75 / 37.25 | 0.113 / 0.174 |

With capture-card damage all four beat NIRE small and Lanczos on LPIPS,
NomosUni Compact by the most; on clean frames only NomosUni Compact and
Compact pretrain are clearly ahead of NIRE small, and NIRE base and small
keep the best PSNR. They cost 17 to 33 times as much as NIRE small. Expect them to keep up only on the fastest cards, if at all,
and watch the stage timings (H): when a frame takes too long, DirectView
shows the last one again. HFA2k is trained on anime, so it suits anime-style
and cel-shaded games more than this film footage. NomosUni SPAN multijpg ldl
scores best on clean LPIPS but was left out: it trades PSNR for generated
detail and falls below bilinear on PSNR, which `check_pack.py` treats as a
broken file.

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

0. Run `PS5DirectView-SelfCheck.exe` from the DirectView folder (double-click
   it). It builds the engines for your card's default models, times them
   against what DirectView needs at 30 and 60 fps, and writes a report you can
   send back ([GPU-SELF-CHECK.md](GPU-SELF-CHECK.md)). The engines it builds
   are DirectView's own, so NIRE and RIFE start straight away afterwards.
1. Leave the model field empty in **Experimental**, switch NIRE or RIFE on and
   look at the log (F9 opens `%LOCALAPPDATA%\PS5DirectView\logs`): it names
   the class and the file chosen.
2. Watch the stage timings in the stats overlay (H). If the upscaler or RIFE
   takes longer than a frame, DirectView repeats frames instead of stalling;
   pick a lighter file from `models\` in the Experimental tab (e.g.
   `rife_v4.25-lite_s1.0_fp16.onnx`).
3. `tools/nire/benchmark.py` and docs/RIFE-FRAME-GENERATION.md section 7 time
   the models on your GPU.

## Licences

The RIFE weights are Practical-RIFE's (hzwer), MIT. The NIRE weights were
trained by this project on Blender Foundation films (CC-BY 3.0) and are
under DirectView's own licence (AGPL-3.0). The extra upscalers are by
Helaman (CC-BY-4.0) and zarxrax (WTFPL) from OpenModelDB, converted to FP16
ONNX by `tools/models/export_sr.py`. `models\LICENSES.md` lists every file
with its source.
