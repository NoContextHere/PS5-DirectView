#!/usr/bin/env python3
"""Benchmark RIFE 4.x variants for DirectView's 30 -> 60 job.

    python eval_fg.py --weights rife/ --arch vsrife_pkg/ --testset testset/ --out fg-results.json

For each triplet (frames 0, 1, 2 of 60 fps footage) the model gets 0 and 2 and
predicts 1 at t = 0.5, which is exactly what DirectView does to a 30 fps game.
Reports PSNR / SSIM against the real frame 1, compute cost (GFLOP per
generated 1080p frame, counted by PyTorch's FLOP counter) and CPU time.
"Blend" (average of 0 and 2) is the baseline every model has to beat.

--arch is a folder holding vs-rife 5.7.0's IFNet_HDv3_v4_*.py and warplayer.py
(MIT, from the vsrife wheel on PyPI); they are imported as a package.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# version -> (module, uses Head, modulo); mirrors vs-rife 5.7.0's table
VERSIONS = {
    "4.6": ("IFNet_HDv3_v4_6", False, 32),
    "4.15.lite": ("IFNet_HDv3_v4_15_lite", True, 32),
    "4.17.lite": ("IFNet_HDv3_v4_17_lite", True, 32),
    "4.22.lite": ("IFNet_HDv3_v4_22_lite", True, 32),
    "4.22": ("IFNet_HDv3_v4_22", True, 32),
    "4.25.lite": ("IFNet_HDv3_v4_25_lite", True, 128),
    "4.25": ("IFNet_HDv3_v4_25", True, 64),
    "4.25.heavy": ("IFNet_HDv3_v4_25_heavy", True, 64),
    "4.26": ("IFNet_HDv3_v4_26", True, 64),
    "4.26.heavy": ("IFNet_HDv3_v4_26_heavy", True, 64),
}


def load(version: str, weights: Path, scale: float):
    mod_name, has_head, modulo = VERSIONS[version]
    mod = importlib.import_module(f"rifearch.{mod_name}")
    sd = torch.load(weights / f"flownet_v{version}.pkl", map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in sd.items() if "module." in k} or sd
    net = mod.IFNet(scale, False)
    net.load_state_dict(sd, strict=False)
    net.eval()
    head = None
    if has_head:
        head = mod.Head()
        head.load_state_dict({k.replace("encode.", ""): v for k, v in sd.items() if k.startswith("encode.")})
        head.eval()
    return net, head, max(modulo, int(modulo / scale))


def to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim_y(a: np.ndarray, b: np.ndarray) -> float:
    # SSIM on luma, 11x11 Gaussian window (Wang et al. 2004 constants), separable float32 filter.
    def luma(x):
        return torch.from_numpy(0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None, None].float()
    x, y = luma(a), luma(b)
    g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    gh, gv = g.view(1, 1, 1, 11), g.view(1, 1, 11, 1)

    def blur(z):
        return F.conv2d(F.conv2d(z, gh), gv)
    mu_x, mu_y = blur(x), blur(y)
    sxx = blur(x * x) - mu_x ** 2
    syy = blur(y * y) - mu_y ** 2
    sxy = blur(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


@torch.inference_mode()
def interpolate(net, head, mult: int, i0: torch.Tensor, i1: torch.Tensor) -> torch.Tensor:
    _, _, h, w = i0.shape
    ph, pw = math.ceil(h / mult) * mult, math.ceil(w / mult) * mult
    pad = (0, pw - w, 0, ph - h)
    # DirectView pads by repeating the edge (RifePackPair), so do the same here.
    a, b = F.pad(i0, pad, mode="replicate"), F.pad(i1, pad, mode="replicate")
    div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0])
    gx = torch.linspace(-1.0, 1.0, pw).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
    gy = torch.linspace(-1.0, 1.0, ph).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
    grid = torch.cat([gx, gy], 1)
    t = torch.full([1, 1, ph, pw], 0.5)
    if head is not None:
        out = net(a, b, t, div, grid, head(a), head(b))
    else:
        out = net(a, b, t, div, grid)
    return out[:, :, :h, :w].clamp(0, 1)


class Lpips:
    """LPIPS (AlexNet), lower is better; skipped when the AlexNet weights are not in the torch hub cache."""

    def __init__(self):
        self.fn = None
        try:
            import lpips  # BSD-2
            self.fn = lpips.LPIPS(net="alex", verbose=False).eval()
        except Exception as e:  # noqa: BLE001
            print(f"note: LPIPS unavailable ({type(e).__name__}); reporting PSNR/SSIM only")

    @torch.inference_mode()
    def __call__(self, a: torch.Tensor, b: torch.Tensor):
        return None if self.fn is None else float(self.fn(a * 2 - 1, b * 2 - 1).mean())


def gflops(net, head, mult: int, h: int, w: int) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.rand(1, 3, h, w)
    with FlopCounterMode(display=False) as fc:
        interpolate(net, head, mult, x, x)
    # The encoder runs once per real frame in DirectView's loop (two calls
    # here), but the stage today encodes both frames of every pair, so count both.
    return fc.get_total_flops() / 1e9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--testset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--versions", default=",".join(VERSIONS))
    ap.add_argument("--scales", default="1.0,0.5")
    ap.add_argument("--limit", type=int, default=0, help="only the first N triplets (smoke test)")
    ap.add_argument("--save-examples", default="", help="folder for side-by-side crops of the worst triplet")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.arch).resolve().parent))
    pkg = Path(args.arch).resolve().name
    if pkg != "rifearch":
        raise SystemExit("--arch must be a folder named 'rifearch' (with an __init__.py)")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    triplets = sorted(p for p in (Path(args.testset) / "fg").iterdir() if p.is_dir())
    if args.limit:
        triplets = triplets[: args.limit]
    frames = []
    for t in triplets:
        f = [to_tensor(Image.open(t / f"{k}.png").convert("RGB")) for k in range(3)]
        motion = float((f[0] - f[2]).abs().mean()) * 255
        frames.append((t.name, f, motion))
    # A pair with no motion says nothing; a pair across a scene cut is not interpolated by DirectView.
    usable = [x for x in frames if 0.5 < x[2] < 38.0]
    print(f"{len(usable)} of {len(frames)} triplets usable (others static or scene cuts)")

    results = {"triplets": [x[0] for x in usable], "models": []}
    lp = Lpips()
    blend_out = [((x[1][0] + x[1][2]) / 2) for x in usable]
    blend = [psnr(o[0].numpy(), x[1][1][0].numpy()) for o, x in zip(blend_out, usable)]
    blend_ssim = [ssim_y(o[0].numpy(), x[1][1][0].numpy()) for o, x in zip(blend_out, usable)]
    blend_lp = [lp(o, x[1][1]) for o, x in zip(blend_out, usable)]
    results["models"].append({"id": "blend", "scale": None, "psnr": float(np.mean(blend)),
                              "ssim": float(np.mean(blend_ssim)), "per_triplet_psnr": blend, "gflops_1080p": 0.0,
                              "lpips": None if blend_lp[0] is None else float(np.mean(blend_lp)),
                              "per_triplet_lpips": blend_lp})
    print(f"{'blend (baseline)':<22} PSNR {np.mean(blend):6.2f}  SSIM {np.mean(blend_ssim):.4f}")

    for version in args.versions.split(","):
        if not (Path(args.weights) / f"flownet_v{version}.pkl").exists():
            print(f"skip {version}: no weights")
            continue
        for scale in (float(s) for s in args.scales.split(",")):
            net, head, mult = load(version, Path(args.weights), scale)
            gf = gflops(net, head, mult, 1080, 1920)
            ps, ss, lps, secs = [], [], [], []
            for name, f, _ in usable:
                t0 = time.perf_counter()
                out = interpolate(net, head, mult, f[0], f[2])
                secs.append(time.perf_counter() - t0)
                o, gt = out[0].numpy(), f[1][0].numpy()
                ps.append(psnr(o, gt))
                ss.append(ssim_y(o, gt))
                lps.append(lp(out, f[1]))
            entry = {"id": f"rife-v{version}", "version": version, "scale": scale, "pad_multiple": mult,
                     "psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "psnr_min": float(np.min(ps)),
                     "gflops_1080p": gf, "cpu_ms_1080p": 1000 * float(np.median(secs)),
                     "params": sum(p.numel() for p in net.parameters()) + (sum(p.numel() for p in head.parameters()) if head else 0),
                     "per_triplet_psnr": ps, "per_triplet_lpips": lps,
                     "lpips": None if lps[0] is None else float(np.mean(lps))}
            results["models"].append(entry)
            lp_txt = f"LPIPS {entry['lpips']:.4f}  " if entry["lpips"] is not None else ""
            print(f"rife-v{version:<11} s{scale:<4} PSNR {entry['psnr']:6.2f}  SSIM {entry['ssim']:.4f}  {lp_txt}"
                  f"min {entry['psnr_min']:5.2f}  {gf:7.1f} GFLOP  CPU {entry['cpu_ms_1080p']:7.0f} ms  "
                  f"{entry['params'] / 1e6:.2f} M params")
            Path(args.out).write_text(json.dumps(results, indent=2))
    Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
