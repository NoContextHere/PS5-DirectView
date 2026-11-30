#!/usr/bin/env python3
"""Benchmark 2x upscalers for DirectView's capture -> 4K job.

    python eval_sr.py --models sr/ --testset testset/ --out sr-results.json [--crops crops/]

Each model upscales the 512x512 crops cut by make_testset.py (a 4K frame scaled
down the way a capture card does it, clean and with card-like 4:2:0 + JPEG
damage) and is compared with the real 4K pixels: PSNR and SSIM on luma,
GMSD (gradient similarity, lower is better) and, when the AlexNet weights are
available, LPIPS (perceptual, lower is better). Cost is GFLOP for one
1920x1080 -> 3840x2160 frame (PyTorch FLOP counter) plus CPU time per crop.
Bilinear, bicubic and Lanczos are the baselines (FSR 1 EASU, DirectView's
built-in upscaler, is a sharpened Lanczos-class filter).

Weights load through spandrel (MIT), so any architecture it knows works.
ONNX files run through ONNX Runtime on the CPU exactly as shipped (FP16 files
included), using their "<stem>.nire.json" sidecar for padding, value range and
colour order, so a finished default model is scored the way DirectView runs it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def luma(x: torch.Tensor) -> torch.Tensor:  # BT.601 Y in [0, 1], like the SR literature
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None].double()


def psnr_y(a: torch.Tensor, b: torch.Tensor, border: int = 4) -> float:
    ya, yb = luma(a)[..., border:-border, border:-border], luma(b)[..., border:-border, border:-border]
    mse = float(((ya - yb) ** 2).mean())
    return 99.0 if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim_y(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = luma(a), luma(b)
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2)).double()
    w = ((g / g.sum())[:, None] * (g / g.sum())[None, :])[None, None]
    mx, my = F.conv2d(x, w), F.conv2d(y, w)
    sxx, syy, sxy = F.conv2d(x * x, w) - mx ** 2, F.conv2d(y * y, w) - my ** 2, F.conv2d(x * y, w) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean())


def gmsd(a: torch.Tensor, b: torch.Tensor) -> float:
    # Xue et al. 2014, on luma scaled to 0..255 as in the paper.
    x, y = luma(a) * 255, luma(b) * 255
    k = torch.tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=torch.float64) / 3
    def mag(z):
        return torch.sqrt(F.conv2d(z, k[None, None]) ** 2 + F.conv2d(z, k.t()[None, None]) ** 2)
    ma, mb = mag(x), mag(y)
    c = 170.0
    q = (2 * ma * mb + c) / (ma ** 2 + mb ** 2 + c)
    return float(q.std())


class Lpips:
    def __init__(self):
        self.fn = None
        try:
            import lpips  # BSD-2; needs torchvision's AlexNet weights in the torch hub cache
            self.fn = lpips.LPIPS(net="alex", verbose=False).eval()
        except Exception as e:  # noqa: BLE001
            print(f"note: LPIPS unavailable ({type(e).__name__}: {e}); reporting PSNR/SSIM/GMSD only")

    @torch.inference_mode()
    def __call__(self, a, b):
        return None if self.fn is None else float(self.fn(a * 2 - 1, b * 2 - 1).mean())


def baselines():
    def pil(mode):
        def run(x):
            img = Image.fromarray((x[0].permute(1, 2, 0).numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8))
            return to_tensor(img.resize((img.width * 2, img.height * 2), mode))
        return run
    return {"bilinear": pil(Image.BILINEAR), "bicubic": pil(Image.BICUBIC), "lanczos": pil(Image.LANCZOS)}


def gflops_1080p(model) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.rand(1, 3, 270, 480)
    with FlopCounterMode(display=False) as fc, torch.inference_mode():
        model(x)
    return fc.get_total_flops() * 16 / 1e9  # convolutions scale with pixel count


def onnx_runner(path: Path):
    """Run an exported upscaler like NIRE does: pad to input_multiple, map ranges, crop."""
    import onnxruntime as ort

    side = path.with_suffix(".nire.json")
    meta = json.loads(side.read_text()) if side.exists() else {}
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    fp16 = "float16" in inp.type
    mult = int(meta.get("input_multiple", 1) or 1)
    lo_in, hi_in = meta.get("input_range", [0, 1])
    lo_out, hi_out = meta.get("output_range", [0, 1])
    bgr = meta.get("color_order", "rgb") == "bgr"

    def run(x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        ph, pw = (-h) % mult, (-w) % mult
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x
        if bgr:
            xp = xp.flip(1)
        feed = (xp * (hi_in - lo_in) + lo_in).numpy().astype(np.float16 if fp16 else np.float32)
        y = torch.from_numpy(sess.run(None, {inp.name: feed})[0].astype(np.float32))
        y = (y - lo_out) / (hi_out - lo_out)
        if bgr:
            y = y.flip(1)
        s = y.shape[-1] / xp.shape[-1]
        return y[..., : round(h * s), : round(w * s)]

    gf = meta.get("gflops_1080p_to_4k")
    if gf is None and meta.get("model_config"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nire"))
        from nire.model import ModelConfig, estimate_cost
        gf = estimate_cost(ModelConfig.from_dict(meta["model_config"]), 1920, 1080)["gflops"]
    extra = {"architecture": meta.get("arch", "onnx"), "gflops_1080p": float(gf) if gf is not None else float("nan"),
             "precision": "fp16" if fp16 else "fp32", "file": path.name}
    return run, extra, float(meta.get("scale", 2) or 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="folder of .pth/.safetensors/.onnx candidates")
    ap.add_argument("--testset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated model ids")
    ap.add_argument("--crops", default="", help="save side-by-side crops of every model here")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: only every n-th model, starting at i (baselines in shard 0)")
    args = ap.parse_args()

    from spandrel import ModelLoader
    sr_dir = Path(args.testset) / "sr"
    names = sorted({p.name.removesuffix("_hr.png") for p in sr_dir.glob("*_hr.png")})
    if args.limit:
        names = names[: args.limit]
    data = [(n, to_tensor(Image.open(sr_dir / f"{n}_hr.png").convert("RGB")),
             to_tensor(Image.open(sr_dir / f"{n}_lr.png").convert("RGB")),
             to_tensor(Image.open(sr_dir / f"{n}_lr_card.png").convert("RGB"))) for n in names]
    print(f"{len(data)} test crops")
    lp = Lpips()
    results = {"crops": names, "models": []}
    if args.crops:
        Path(args.crops).mkdir(parents=True, exist_ok=True)

    def score(model_id, run, extra):
        m = {"psnr": [], "ssim": [], "gmsd": [], "lpips": [], "psnr_card": [], "lpips_card": []}
        secs = []
        for n, hr, lr, card in data:
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = run(lr).clamp(0, 1)
            secs.append(time.perf_counter() - t0)
            with torch.inference_mode():
                out_card = run(card).clamp(0, 1)
            m["psnr"].append(psnr_y(out, hr)); m["ssim"].append(ssim_y(out, hr)); m["gmsd"].append(gmsd(out, hr))
            m["lpips"].append(lp(out, hr)); m["psnr_card"].append(psnr_y(out_card, hr)); m["lpips_card"].append(lp(out_card, hr))
            if args.crops and n == names[0]:
                Image.fromarray((out_card[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(
                    Path(args.crops) / f"{n}__{model_id}.png")
        entry = {"id": model_id, **extra, "cpu_ms_512": 1000 * float(np.median(secs))}
        for k, v in m.items():
            vals = [x for x in v if x is not None]
            entry[k] = float(np.mean(vals)) if vals else None
        results["models"].append(entry)
        lp_txt = f"LPIPS {entry['lpips']:.4f}/{entry['lpips_card']:.4f}" if entry["lpips"] is not None else ""
        print(f"{model_id:<44} PSNR {entry['psnr']:6.2f}/{entry['psnr_card']:6.2f} SSIM {entry['ssim']:.4f} "
              f"GMSD {entry['gmsd']:.4f} {lp_txt} {extra.get('gflops_1080p', 0):8.1f} GFLOP "
              f"{entry['cpu_ms_512']:7.1f} ms", flush=True)
        Path(args.out).write_text(json.dumps(results, indent=2))

    shard, shards = (int(v) for v in args.shard.split("/"))
    if shard == 0:
        for name, fn in baselines().items():
            score(name, fn, {"architecture": "filter", "gflops_1080p": 0.0})

    only = set(filter(None, args.only.split(",")))
    files = [p for p in sorted(Path(args.models).iterdir()) if p.suffix.lower() in (".pth", ".pt", ".safetensors", ".ckpt")]
    for path in files[shard::shards]:
        model_id = path.stem
        if only and model_id not in only:
            continue
        try:
            desc = ModelLoader().load_from_file(str(path))
        except Exception as e:  # noqa: BLE001
            print(f"skip {model_id}: spandrel can't load it ({type(e).__name__}: {str(e)[:120]})")
            continue
        if desc.scale != 2 or desc.input_channels != 3 or desc.output_channels != 3:
            print(f"skip {model_id}: scale {desc.scale}, channels {desc.input_channels}->{desc.output_channels}")
            continue
        model = desc.model.eval().float()
        try:
            gf = gflops_1080p(model)
        except Exception as e:  # noqa: BLE001
            gf = float("nan")
            print(f"note: FLOP count failed for {model_id}: {e}")
        params = sum(p.numel() for p in model.parameters())
        score(model_id, lambda x, mdl=model: mdl(x),
              {"architecture": desc.architecture.id, "size": list(desc.tags), "params": params, "gflops_1080p": gf,
               "file": path.name})

    onnx_files = [p for p in sorted(Path(args.models).iterdir()) if p.suffix.lower() == ".onnx"]
    for path in onnx_files[shard::shards]:
        if only and path.stem not in only:
            continue
        run, extra, scale = onnx_runner(path)
        if scale != 2:
            print(f"skip {path.stem}: scale {scale}")
            continue
        score(path.stem, run, extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
