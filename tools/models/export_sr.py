#!/usr/bin/env python3
"""Convert a 2x upscaler checkpoint (.pth / .safetensors) into a DirectView
upscaler: an ONNX file with dynamic height/width plus its "<stem>.nire.json".

    python export_sr.py --checkpoint sr/2x-NomosUni-span-multijpg.pth --output pack/nire/x.onnx \
        --name "NomosUni SPAN 2x" --license CC-BY-4.0 --source-url https://openmodeldb.info/models/...

The ONNX contract is NIRE's: input "input" [1,3,H,W] RGB in 0..1, output
"output" [1,3,2H,2W]. TensorRT 11 builds strongly typed networks, so
--precision fp16 (default) gives an FP16 engine. The receptive radius (for
seamless tiling) and the input multiple are measured, not guessed, and the
FP16 export is checked against the FP32 PyTorch model with ONNX Runtime.
Any architecture spandrel (MIT) can load works.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch


def load(checkpoint: str):
    from spandrel import ModelLoader
    desc = ModelLoader().load_from_file(checkpoint)
    if desc.input_channels != 3 or desc.output_channels != 3:
        raise SystemExit(f"{checkpoint}: needs RGB in and out, has {desc.input_channels}->{desc.output_channels}")
    return desc


@torch.inference_mode()
def input_multiple(model) -> int:
    for m in (1, 2, 4, 8, 16, 32, 64):
        try:
            h, w = 37 * m, 41 * m
            y = model(torch.rand(1, 3, h, w))
            if y.shape[-2] == 2 * h and y.shape[-1] == 2 * w:
                if m == 1 or all(model(torch.rand(1, 3, h + m * k, w)).shape[-2] == 2 * (h + m * k) for k in (1, 2)):
                    return m
        except Exception:  # noqa: BLE001 - shape errors mean "needs a bigger multiple"
            continue
    raise SystemExit("could not find an input size the model accepts")


@torch.inference_mode()
def receptive_radius(model, mult: int) -> int:
    """Furthest input pixel (in input pixels) that changes the output of a given pixel."""
    n = 96 * mult + 1
    base = torch.full((1, 3, n, n), 0.5)
    bumped = base.clone()
    c = n // 2
    bumped[..., c, c] = 1.0
    d = (model(bumped) - model(base)).abs().amax(dim=1)[0]
    ys, xs = torch.nonzero(d > 1e-5, as_tuple=True)
    if len(ys) == 0:
        return 0
    # Output pixel (y, x) sits at input (y/2, x/2).
    r = max(float((ys.float() / 2 - c).abs().max()), float((xs.float() / 2 - c).abs().max()))
    return int(np.ceil(r)) + 1


def gflops_1080p(model) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.inference_mode():
        model(torch.rand(1, 3, 270, 480))
    return fc.get_total_flops() * 16 / 1e9


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--license", required=True)
    ap.add_argument("--source-url", required=True)
    ap.add_argument("--author", default="")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    desc = load(args.checkpoint)
    if desc.scale != 2:
        raise SystemExit(f"{args.checkpoint}: scale {desc.scale}, DirectView's defaults are 2x models")
    model = desc.model.eval().float()
    mult = input_multiple(model)
    radius = receptive_radius(model, mult)
    gf = gflops_1080p(model)
    params = sum(p.numel() for p in model.parameters())

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    export_model = copy.deepcopy(model).to(dtype)  # keep the FP32 model for the check below
    x = torch.rand(1, 3, 64 * mult, 64 * mult, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(export_model, (x,), str(out), input_names=["input"], output_names=["output"],
                          opset_version=args.opset, dynamo=False,
                          dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}})

    # Check the exported file at two sizes against FP32 PyTorch.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = 0.0
    psnrs = []
    for h, w in ((72 * mult, 128 * mult), (54 * mult, 96 * mult)):
        xi = torch.rand(1, 3, h, w)
        with torch.inference_mode():
            ref = model(xi).clamp(0, 1).numpy()
        got = sess.run(["output"], {"input": xi.numpy().astype(np.float16 if dtype == torch.float16 else np.float32)})[0]
        got = np.clip(got.astype(np.float32), 0, 1)
        if got.shape != ref.shape:
            raise SystemExit(f"ONNX output {got.shape} != PyTorch {ref.shape}")
        err = float(np.abs(got - ref).max())
        worst = max(worst, err)
        mse = float(np.mean((got - ref) ** 2))
        psnrs.append(99.0 if mse == 0 else 10 * np.log10(1 / mse))
    limit = 0.05 if dtype == torch.float16 else 1e-3
    print(f"{out.name}: ONNX vs PyTorch FP32 max abs {worst:.4f}, PSNR {min(psnrs):.1f} dB (limit {limit})")
    if worst > limit or min(psnrs) < 40:
        raise SystemExit("the export does not match PyTorch closely enough")

    meta = {
        "schema": 2, "kind": "upscaler", "name": args.name, "arch": desc.architecture.id.lower(),
        "scale": 2, "input_multiple": mult, "receptive_radius": radius, "color_order": "rgb",
        "input_range": [0, 1], "output_range": [0, 1], "precision": args.precision, "trained": True,
        "license": args.license, "source_url": args.source_url, "author": args.author,
        "params": params, "gflops_1080p_to_4k": round(gf, 1),
        "source_checkpoint": Path(args.checkpoint).name, "source_sha256": sha256(Path(args.checkpoint)),
        "onnx_sha256": sha256(out), "onnx_check": {"max_abs": worst, "psnr_db": round(min(psnrs), 1)},
    }
    out.with_suffix(".nire.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size >> 10} KB) and {out.with_suffix('.nire.json').name}: "
          f"{params / 1e3:.0f}k params, {gf:.0f} GFLOP per 1080p->4K frame, radius {radius}, multiple {mult}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
