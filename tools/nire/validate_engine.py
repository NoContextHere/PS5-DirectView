#!/usr/bin/env python3
"""Check that a TensorRT engine reproduces the PyTorch model.

    python validate_engine.py --checkpoint checkpoints/gta6/best.pth --engine exports/gta6_2070s.engine \
        --frames dataset/gta6/2026-11-29_night --count 8

Compares PyTorch FP32 against the engine on real frames (degraded the same way
as validation) or random input, and fails (exit 1) when the difference is
larger than FP16 rounding explains.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.checkpoint import load_checkpoint  # noqa: E402
from nire.data import IMAGE_EXTS, load_rgb  # noqa: E402
from nire.degrade import DegradeConfig, degrade  # noqa: E402
from nire.metrics import psnr  # noqa: E402
from nire.trt_utils import TrtRunner  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--frames", help="folder of HR frames; random input when omitted")
    ap.add_argument("--input-size", default="2560x1440", help="WxH used for random input")
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--min-psnr", type=float, default=45.0, help="engine vs PyTorch, dB (8-bit rounded)")
    ap.add_argument("--allow-untrained", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("error: needs a CUDA GPU", file=sys.stderr)
        return 2
    model, cfg, _ = load_checkpoint(args.checkpoint, "cuda", args.allow_untrained)
    runner = TrtRunner(args.engine)
    print(f"engine input {runner.inputs[0]} {runner.dtypes[runner.inputs[0]]}, output {runner.dtypes[runner.outputs[0]]}")

    inputs = []
    if args.frames:
        files = sorted(p for p in Path(args.frames).iterdir() if p.suffix.lower() in IMAGE_EXTS)[: args.count]
        for p in files:
            hr = load_rgb(p)
            h, w = hr.shape[-2:]
            h, w = h // cfg.shuffle * cfg.shuffle, w // cfg.shuffle * cfg.shuffle
            inputs.append(degrade(hr[:, :h, :w], (h * cfg.unshuffle // cfg.shuffle, w * cfg.unshuffle // cfg.shuffle),
                                  DegradeConfig(), random.Random(p.name))[None])
    else:
        w, _, h = args.input_size.partition("x")
        inputs = [torch.rand(1, 3, int(h), int(w)) for _ in range(args.count)]

    worst = float("inf")
    for i, x in enumerate(inputs):
        x = x.cuda()
        with torch.no_grad():
            ref = model(x)
            got = runner(x).float()
        torch.cuda.synchronize()
        if got.shape != ref.shape:
            print(f"error: engine output {tuple(got.shape)} != PyTorch {tuple(ref.shape)}", file=sys.stderr)
            return 1
        diff = (got - ref).abs()
        p = psnr(got.clamp(0, 1), ref.clamp(0, 1))
        worst = min(worst, p)
        print(f"[{i}] {tuple(x.shape[-2:])}: max abs {diff.max().item():.2e}, mean {diff.mean().item():.2e}, "
              f"PSNR vs PyTorch {p:.1f} dB")
    ok = worst >= args.min_psnr
    print(f"{'PASS' if ok else 'FAIL'}: worst PSNR {worst:.1f} dB (limit {args.min_psnr} dB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
