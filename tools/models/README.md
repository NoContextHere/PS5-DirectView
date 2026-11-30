# Default models: research and pack

DirectView ships a default upscaler (NIRE stage) and a default frame-generation
model (RIFE stage) for each class of NVIDIA GPU, so both work out of the box.
This folder is how they were chosen and how the shipped `models\` folder is
built. Results and the reasoning are in [docs/MODELS.md](../../docs/MODELS.md).

| Script | What it does |
|---|---|
| `omdb_scan.py` | Lists [OpenModelDB](https://openmodeldb.info) 2x upscalers that are light enough for real time and licensed for redistribution in an AGPL app (no NonCommercial/NoDerivatives, no missing licence). |
| `sources.json` | Fixed downloads: RIFE 4.x weights (MIT, vs-rife mirror), CC-BY 3.0 Blender footage (Big Buck Bunny 60 fps, Tears of Steel and Sintel 4K stills from Xiph). |
| `fetch.py` | Downloads everything, checks published SHA-256s, writes `fetch-report.json`. |
| `make_testset.py` | Cuts the fixed benchmark: 60 fps triplets for frame generation, 4K crops (clean and capture-card-like) for upscaling. |
| `eval_fg.py` | PSNR/SSIM of every RIFE version and flow scale against the real middle frame, GFLOP and CPU time. |
| `eval_sr.py` | PSNR/SSIM/GMSD/LPIPS of every upscaler against real 4K pixels, GFLOP and CPU time. |
| `make_trainset.py` | Cuts the training set for the default NIRE upscalers from other Sintel / Tears of Steel 4K frames, never the benchmark frames or anything within 300 frames of them. |
| `configs/default_*_x2.yaml` | `tools/nire/train.py` configs of the shipped NIRE upscalers. |
| `checkpoints/` | The trained NIRE checkpoints the shipped ONNX files are exported from (weights only). |
| `export_sr.py` | Turns a ready-made upscaler checkpoint (e.g. from OpenModelDB) into a dynamic-size FP16 ONNX plus `.nire.json` (measured receptive radius and input multiple; checked against PyTorch). |
| `build_pack.py` | Builds `models\` from `defaults.json`: exports, sidecars, `manifest.json` (the per-GPU rules), `LICENSES.md`. |
| `check_pack.py` | Runs every shipped ONNX file in ONNX Runtime exactly as built and checks hashes, sidecars and rules. |
| `defaults.json` | The decision: which files ship and the rule order. Edit this to change a default. |
| `summarize.py` | Markdown tables of the results for docs/MODELS.md. |

The `Models` GitHub workflow (run by hand) only downloads: the weights, the
footage and the training set live on hosts that are not reachable from every
machine, so it puts them on the draft release `models-staging`. Training,
export and checks run anywhere on a CPU. Nothing in the app or its releases
depends on that workflow. GPU timings have to come from a real card (see
docs/MODELS.md).

To rebuild the pack after changing `defaults.json`:

```
python tools/nire/train.py --config tools/models/configs/default_small_x2.yaml --device cpu --set data.root=<trainset>/dataset --set train.out=tools/models/checkpoints/ck_small   # only to retrain
python tools/nire/train.py --config tools/models/configs/default_base_x2.yaml --device cpu --set data.root=<trainset>/dataset --set train.out=tools/models/checkpoints/ck_base     # only to retrain
python tools/models/build_pack.py --rife-weights <dir with flownet_v4.*.pkl> --out . --reuse   # --reuse keeps files already in models/; without it also pass --sr-weights <fetch.py output>
python tools/models/check_pack.py --models models --testset <testset>
```

## Your own default

DirectView reads `%LOCALAPPDATA%\PS5DirectView\models\manifest.json` before
the shipped one. Copy the shipped manifest there, put your model next to it
(for example `nire\my-model.onnx` with its `.nire.json`) and point a rule at
it; it becomes the default for that GPU class. Picking a file in the
Experimental tab still overrides any default.
