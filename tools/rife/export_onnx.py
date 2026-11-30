"""Export RIFE v4.26 (t = 0.5 midpoint) to ONNX for DirectView's RIFE engine.

Usage (on the PC that will run DirectView, or any PC with Python):

    python download_weights.py                 # fetches flownet_v4.26.pkl
    python export_onnx.py --checkpoint models/flownet_v4.26.pkl \
        --width 2560 --height 1440 --scale 1.0 --output models/rife_v4.26_2560x1440_s1.0.onnx

The ONNX graph has fixed shapes: inputs img0, img1 [1,3,Hp,Wp] float32 RGB
(or float16) in [0,1], output "mid" [1,3,Hp,Wp] of the same type. Hp/Wp are the capture size rounded up
to the padding multiple RIFE needs (64 at scale 1.0, 128 at 0.5). DirectView
pads on the GPU by edge replication and crops the result.

TensorRT 11 builds strongly typed networks, so the engine precision is the
ONNX precision: --precision fp16 (default) gives FP16 inputs, weights and
convolutions, with the warp (GridSample) kept in FP32 through explicit casts.
--precision fp32 is the reference / fallback. DirectView builds the TensorRT
engine from the ONNX on the user's own GPU (engines are tied to the GPU
architecture and TensorRT version, so they are never shipped prebuilt).
A JSON sidecar records what was exported so DirectView can refuse a file
that does not match the capture size or is not RIFE v4.26.
"""

import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ifnet_v4_26 import RifeMidpoint, load_ifnet, IFNet, pad_multiple  # noqa: E402

MODEL_ID = "rife-v4.26"
OPSET = 17  # GridSample needs >= 16; TensorRT 10 parses opset 17 graphs.


def padded(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(checkpoint, width, height, scale, random_weights=False, fp16=False):
    if random_weights:
        torch.manual_seed(0)
        net = IFNet(scale=scale).eval()  # tests only: never used for real output
    else:
        net = load_ifnet(checkpoint, scale=scale)
    m = pad_multiple(scale)
    pw, ph = padded(width, m), padded(height, m)
    model = RifeMidpoint(net, ph, pw).eval()
    if fp16:
        model.net.half()  # ramps / flow_div buffers stay FP32 for the warp
    return model, pw, ph


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="flownet_v4.26.pkl")
    p.add_argument("--width", type=int, default=2560, help="capture width (default 2560)")
    p.add_argument("--height", type=int, default=1440, help="capture height (default 1440)")
    p.add_argument("--scale", type=float, default=1.0, choices=[1.0, 0.5],
                   help="RIFE flow scale; 0.5 is faster and recommended by upstream for 4K")
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="TensorRT 11 engines take their precision from the ONNX file. fp16 "
                        "(default) is the fast path; the warp stays FP32 either way.")
    p.add_argument("--output", required=True)
    p.add_argument("--random-weights", action="store_true",
                   help="TESTING ONLY: export untrained weights to check the toolchain. "
                        "DirectView refuses these files.")
    a = p.parse_args(argv)
    if not a.random_weights and not a.checkpoint:
        p.error("--checkpoint is required (run download_weights.py first)")

    fp16 = a.precision == "fp16"
    model, pw, ph = build(a.checkpoint, a.width, a.height, a.scale, a.random_weights, fp16)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    dt = torch.float16 if fp16 else torch.float32
    x0 = torch.rand(1, 3, ph, pw).to(dt)
    x1 = torch.rand(1, 3, ph, pw).to(dt)
    with torch.no_grad():
        torch.onnx.export(model, (x0, x1), a.output, input_names=["img0", "img1"],
                          output_names=["mid"], opset_version=OPSET, do_constant_folding=False,
                          dynamo=False)

    meta = {
        "model": MODEL_ID if not a.random_weights else "untrained-test-only",
        "timestep": 0.5,
        "scale": a.scale,
        "capture": [a.width, a.height],
        "padded": [pw, ph],
        "precision": a.precision,
        "layout": f"NCHW RGB {'float16' if fp16 else 'float32'} [0,1]",
        "inputs": ["img0", "img1"],
        "output": "mid",
        "opset": OPSET,
        "checkpoint_sha256": sha256(a.checkpoint) if a.checkpoint else None,
        "onnx_sha256": sha256(a.output),
        "torch": torch.__version__,
    }
    with open(a.output + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {a.output} ({pw}x{ph}, scale {a.scale}) and {a.output}.json")


if __name__ == "__main__":
    main()
