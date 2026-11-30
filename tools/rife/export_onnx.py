"""Export a RIFE 4.x model to ONNX for DirectView's RIFE frame generation.

Usage (any PC with Python 3.10+; no GPU needed):

    python download_weights.py --model 4.26
    python export_onnx.py --model 4.26 --checkpoint models/flownet_v4.26.pkl \
        --precision fp16 --scale 1.0 --output models/rife_v4.26_s1.0_fp16.onnx

--model: 4.6, 4.13 to 4.26, plus 4.15-lite, 4.16-lite, 4.17-lite, 4.22-lite,
4.25-lite, 4.25-heavy and 4.26-heavy (vs-rife spellings such as 4.25.lite are
accepted too; ifnet.ARCHS is the full list).

One file works at any capture size: height and width are dynamic in the
graph. DirectView pads the capture on the GPU (edge replication) to a
multiple of the model's pad multiple (recorded in the sidecar) and builds a
TensorRT engine for that exact size on the user's own GPU the first time it
sees it, then caches it.

Graph: inputs img0, img1 [1,3,H,W] RGB in [0,1] and timestep [1,1,1,1]
(the position between the frames, 0.5 for 2x), output "mid" [1,3,H,W]. All
in FP16 with --precision fp16 (default) or FP32 with --precision fp32.
TensorRT 11 builds strongly typed networks, so the engine precision is the
ONNX precision; the warp (GridSample) is always FP32 inside the graph.

A "<output>.json" sidecar records what was exported. DirectView refuses a
file without one, a file exported with --random-weights, or a model it does
not know, and says why.
"""

import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ifnet import (ARCHS, IFNet, RifeInterpolator, canonical_version, load_ifnet,  # noqa: E402
                   model_id, pad_multiple)

SIDECAR_FORMAT = 2
OPSET = 17  # GridSample needs >= 16; TensorRT 10/11 parse opset 17 graphs.


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(version, checkpoint, scale, random_weights=False, fp16=False, timestep_input=True):
    """Returns the export module (eval mode) for this version/scale/precision."""
    version = canonical_version(version)
    if random_weights:
        torch.manual_seed(0)
        net = IFNet(version, scale=scale).eval()  # tests only: never used for real output
    else:
        net = load_ifnet(checkpoint, version, scale=scale)
    model = RifeInterpolator(net, timestep_input=timestep_input).eval()
    if fp16:
        model.half()  # the warp casts to FP32 internally (see ifnet._warp)
    return model


def sidecar(version, scale, precision, random_weights, checkpoint, output):
    version = canonical_version(version)
    fp16 = precision == "fp16"
    return {
        "format": SIDECAR_FORMAT,
        "model": model_id(version) if not random_weights else "untrained-test-only",
        "architecture": version,
        "display_name": ARCHS[version]["name"],
        "precision": precision,
        "scale": scale,
        "dynamic": True,
        "pad_multiple": pad_multiple(version, scale),
        "timestep_input": "timestep",
        "inputs": ["img0", "img1", "timestep"],
        "output": "mid",
        "layout": f"NCHW RGB {'float16' if fp16 else 'float32'} [0,1]",
        "opset": OPSET,
        "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
        "onnx_sha256": sha256(output),
        "torch": torch.__version__,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="4.26", help=f"RIFE version: {', '.join(ARCHS)} (default 4.26)")
    p.add_argument("--checkpoint", help="flownet_v<version>.pkl (download_weights.py)")
    p.add_argument("--scale", type=float, default=1.0, choices=[1.0, 0.5],
                   help="RIFE flow scale baked into the file: 1.0 quality, 0.5 faster (upstream "
                        "recommends 0.5 for 4K)")
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="TensorRT 11 engines take their precision from the ONNX file. fp16 "
                        "(default) is the fast path; the warp stays FP32 either way.")
    p.add_argument("--output", required=True)
    p.add_argument("--random-weights", action="store_true",
                   help="TESTING ONLY: export untrained weights to check the toolchain. "
                        "DirectView refuses these files.")
    a = p.parse_args(argv)
    try:
        version = canonical_version(a.model)
    except ValueError as e:
        p.error(str(e))
    if not a.random_weights and not a.checkpoint:
        p.error("--checkpoint is required (run download_weights.py first)")

    fp16 = a.precision == "fp16"
    model = build(version, a.checkpoint, a.scale, a.random_weights, fp16)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    dt = torch.float16 if fp16 else torch.float32
    # Trace at a small non-square size; H and W are dynamic in the result.
    m = pad_multiple(version, a.scale)
    h, w = 2 * m, 3 * m
    x0 = torch.rand(1, 3, h, w).to(dt)
    x1 = torch.rand(1, 3, h, w).to(dt)
    t = torch.full((1, 1, 1, 1), 0.5).to(dt)
    dynamic = {"img0": {2: "height", 3: "width"}, "img1": {2: "height", 3: "width"},
               "mid": {2: "height", 3: "width"}}
    with torch.no_grad():
        torch.onnx.export(model, (x0, x1, t), a.output, input_names=["img0", "img1", "timestep"],
                          output_names=["mid"], dynamic_axes=dynamic, opset_version=OPSET,
                          do_constant_folding=True, dynamo=False)

    meta = sidecar(version, a.scale, a.precision, a.random_weights, a.checkpoint, a.output)
    with open(a.output + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {a.output} ({meta['display_name']}, {a.precision}, flow scale {a.scale}, any size that is "
          f"a multiple of {meta['pad_multiple']} after padding) and {a.output}.json")


if __name__ == "__main__":
    main()
