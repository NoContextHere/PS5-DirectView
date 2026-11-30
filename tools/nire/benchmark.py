#!/usr/bin/env python3
"""Measure NIRE inference speed on this GPU. Reports median / P95 / P99, never averages alone.

    python benchmark.py --engine exports/gta6_2070s.engine --input-size 2560x1440
    python benchmark.py --checkpoint checkpoints/gta6/best.pth --input-size 2560x1440 --tile 512
    python benchmark.py --presets tiny,small,base --input-size 2560x1440 --scale 1.5   # speed sweep

The preset sweep uses untrained weights. Speed does not depend on weight
values, so it answers "which model size fits the budget"; it says nothing
about quality (train the candidate and run evaluate.py for that).

What is measured, separately:
  inference   the network only (PyTorch or TensorRT), GPU time via CUDA events
  pre/post    uint8 -> float16 NCHW and back, standing in for DirectView's pack/unpack kernels
  total       pre + inference + post
This is *not* capture-to-display latency; DirectView's overlay measures that
(card timestamp -> receive -> present) on the real pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.checkpoint import load_checkpoint  # noqa: E402
from nire.model import ModelConfig, build_model, deploy_model, estimate_cost  # noqa: E402
from nire.tiling import tiled_forward  # noqa: E402


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "min": float(a.min()), "max": float(a.max()), "n": len(ms)}


def run(fn, x_u8, iters: int, warmup: int) -> dict:
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    pre, inf, post = [], [], []
    for i in range(warmup + iters):
        e0, e1, e2, e3 = ev(), ev(), ev(), ev()
        e0.record()
        x = x_u8.permute(2, 0, 1)[None].half().div_(255)
        e1.record()
        y = fn(x)
        e2.record()
        out = (y.float().clamp_(0, 1) * 255).round_().to(torch.uint8)
        e3.record()
        torch.cuda.synchronize()
        del out
        if i >= warmup:
            pre.append(e0.elapsed_time(e1))
            inf.append(e1.elapsed_time(e2))
            post.append(e2.elapsed_time(e3))
    total = [a + b + c for a, b, c in zip(pre, inf, post)]
    return {"inference_ms": stats(inf), "prepost_ms": stats([a + c for a, c in zip(pre, post)]),
            "total_ms": stats(total), "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--engine")
    src.add_argument("--checkpoint")
    src.add_argument("--presets", help="comma-separated presets (untrained, speed only)")
    ap.add_argument("--scale", default="1.5", help="for --presets: 1.5 or 2")
    ap.add_argument("--input-size", default="2560x1440")
    ap.add_argument("--tile", type=int, default=0, help="tile size (PyTorch only); 0 = full frame")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16", help="PyTorch only")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--budget-ms", type=float, default=15.0, help="inference budget to compare against")
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("error: benchmarks need a CUDA GPU", file=sys.stderr)
        return 2
    torch.backends.cudnn.benchmark = True
    w, _, h = args.input_size.partition("x")
    w, h = int(w), int(h)
    x_u8 = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8, device="cuda")
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    gpu = torch.cuda.get_device_name()
    results = []

    def torch_fn(model, cfg):
        model = model.to("cuda", dtype).eval()
        r = cfg.receptive_radius()

        @torch.no_grad()
        def f(x):
            x = x.to(dtype)
            if args.tile:
                return tiled_forward(model, x, args.tile, r, cfg.unshuffle, cfg.shuffle)
            return model(x)
        return f

    if args.engine:
        from nire.trt_utils import TrtRunner
        runner = TrtRunner(args.engine)
        results.append({"name": Path(args.engine).name, "backend": "tensorrt", **run(runner, x_u8, args.iters, args.warmup)})
    elif args.checkpoint:
        model, cfg, _ = load_checkpoint(args.checkpoint, allow_untrained=True)
        model = deploy_model(model)  # time the network that actually ships (rep blocks folded)
        results.append({"name": Path(args.checkpoint).name, "backend": f"pytorch-{args.precision}",
                        "tile": args.tile, **run(torch_fn(model, cfg), x_u8, args.iters, args.warmup)})
    else:
        for preset in args.presets.split(","):
            cfg = ModelConfig.from_names(preset.strip(), args.scale)
            torch.cuda.reset_peak_memory_stats()
            r = run(torch_fn(build_model(cfg), cfg), x_u8, args.iters, args.warmup)
            results.append({"name": preset, "backend": f"pytorch-{args.precision}", "tile": args.tile,
                            "estimated_gflops": estimate_cost(cfg, w, h)["gflops"], **r})

    print(f"GPU: {gpu}, input {w}x{h}, {args.iters} iterations after {args.warmup} warm-up")
    print(f"{'model':<24}{'backend':<16}{'infer med':>10}{'p95':>8}{'p99':>8}{'pre/post':>10}{'total p99':>11}{'VRAM MB':>9}")
    for r in results:
        i = r["inference_ms"]
        verdict = "within" if i["p99"] <= args.budget_ms else "OVER"
        print(f"{r['name']:<24}{r['backend']:<16}{i['median']:>10.2f}{i['p95']:>8.2f}{i['p99']:>8.2f}"
              f"{r['prepost_ms']['median']:>10.2f}{r['total_ms']['p99']:>11.2f}{r['peak_vram_mb']:>9.0f}  "
              f"{verdict} {args.budget_ms:g} ms")
    if args.json:
        Path(args.json).write_text(json.dumps({"gpu": gpu, "input": [w, h], "results": results}, indent=2))
    print("PyTorch timings are an upper bound; build a TensorRT engine and benchmark that for deployment numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
