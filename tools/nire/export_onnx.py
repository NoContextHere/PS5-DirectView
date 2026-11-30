#!/usr/bin/env python3
"""Export a trained NIRE checkpoint to ONNX for TensorRT.

    python export_onnx.py --checkpoint checkpoints/gta6/best.pth --output exports/gta6.onnx
    python export_onnx.py ... --precision fp32
    python export_onnx.py ... --input-size 2560x1440        # fixed shape instead of dynamic

TensorRT 11 builds strongly typed networks, so the ONNX precision *is* the
engine precision: --precision fp16 (default) gives an FP16 engine.
I/O tensors are named "input" (1x3xHxW, RGB in [0,1]) and "output".
The export is checked against PyTorch with ONNX Runtime when it is installed.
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


def parse_size(s: str) -> tuple[int, int]:
    w, _, h = s.lower().partition("x")
    return int(w), int(h)


def export(model, cfg, output: Path, precision: str, size: tuple[int, int] | None, opset: int) -> None:
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = model.to(dtype)
    w, h = size or (256, 144)
    cfg.output_size(w, h)  # validates divisibility
    x = torch.rand(1, 3, h, w, dtype=dtype)
    kwargs = dict(input_names=["input"], output_names=["output"], opset_version=opset)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        dyn = None
        if size is None:
            u = cfg.unshuffle
            hh = torch.export.Dim("h_cells", min=8, max=4096 // u)
            ww = torch.export.Dim("w_cells", min=8, max=8192 // u)
            dyn = ({2: hh * u, 3: ww * u},) if u > 1 else ({2: hh, 3: ww},)
        torch.onnx.export(model, (x,), str(output), dynamo=True, dynamic_shapes=dyn, **kwargs)
    except Exception as e:  # noqa: BLE001 - fall back to the TorchScript exporter
        print(f"note: dynamo exporter failed ({type(e).__name__}); using the TorchScript exporter", file=sys.stderr)
        dyn_axes = None if size else {"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}}
        torch.onnx.export(model, (x,), str(output), dynamo=False, dynamic_axes=dyn_axes, **kwargs)


def verify(model, cfg, onnx_path: Path, precision: str, size: tuple[int, int] | None) -> dict:
    try:
        import onnxruntime as ort
    except ImportError:
        print("note: onnxruntime not installed; skipping numerical check", file=sys.stderr)
        return {}
    w, h = size or (320, 180)
    x = torch.rand(1, 3, h, w)
    with torch.no_grad():
        ref = model.float()(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = x.numpy().astype(np.float16 if precision == "fp16" else np.float32)
    got = sess.run(["output"], {"input": feed})[0].astype(np.float32)
    if got.shape != ref.shape:
        raise RuntimeError(f"ONNX output shape {got.shape} != PyTorch {ref.shape}")
    err = np.abs(got - ref)
    mse = float(np.mean((np.clip(got, 0, 1) - np.clip(ref, 0, 1)) ** 2))
    result = {"max_abs": float(err.max()), "mean_abs": float(err.mean()),
              "psnr_vs_pytorch_fp32": float("inf") if mse == 0 else float(10 * np.log10(1 / mse))}
    limit = 2e-2 if precision == "fp16" else 1e-4
    status = "ok" if result["max_abs"] <= limit else "FAILED"
    print(f"ONNX Runtime vs PyTorch FP32: max abs {result['max_abs']:.2e}, mean {result['mean_abs']:.2e}, "
          f"PSNR {result['psnr_vs_pytorch_fp32']:.1f} dB [{status}, limit {limit:g}]")
    if status != "ok":
        raise RuntimeError("exported model does not match PyTorch")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--input-size", type=parse_size, default=None, help="WxH for a fixed-shape model")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--allow-untrained", action="store_true", help="export an untrained (bilinear) checkpoint")
    args = ap.parse_args()

    model, cfg, ck = load_checkpoint(args.checkpoint, allow_untrained=args.allow_untrained)
    out = Path(args.output)
    export(model, cfg, out, args.precision, args.input_size, args.opset)
    model, cfg, ck = load_checkpoint(args.checkpoint, allow_untrained=args.allow_untrained)  # fresh FP32 copy
    check = verify(model, cfg, out, args.precision, args.input_size)
    meta = {"model_config": cfg.to_dict(), "scale": cfg.scale, "precision": args.precision,
            "input_size": list(args.input_size) if args.input_size else None, "input_multiple": cfg.lr_multiple(),
            "receptive_radius": cfg.receptive_radius(), "trained": bool(ck.get("trained", False)),
            "step": ck.get("step"), "val_metrics": ck.get("metrics", {}), "onnx_check": check}
    out.with_suffix(".nire.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} and {out.with_suffix('.nire.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
