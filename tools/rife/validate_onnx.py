"""Compare an exported RIFE ONNX file against the PyTorch reference.

    python validate_onnx.py --checkpoint models/flownet_v4.26.pkl \
        --onnx models/rife_v4.26_s1.0_fp16.onnx [--frames a.png b.png] [--provider CUDAExecutionProvider]

The RIFE version, flow scale and precision are read from the ONNX sidecar.
Without --frames it uses synthetic pairs (a textured image and the same image
shifted by a few pixels) at two different sizes, which also proves that the
file really accepts any size. With real captures it writes mid_torch.png /
mid_onnx.png for a visual diff.

Reports max/mean absolute difference and PSNR between the two outputs. The
reference is always the FP32 PyTorch model, so an FP16 export is judged
against full precision. This checks the export, not interpolation quality.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_onnx import build  # noqa: E402
from ifnet import canonical_version  # noqa: E402


def padded(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def synthetic(w, h, shift=6, seed=1):
    rng = np.random.default_rng(seed)
    base = rng.random((3, h // 8 + 2, w // 8 + 2), dtype=np.float32)
    big = torch.nn.functional.interpolate(torch.from_numpy(base)[None], size=(h + 16, w + 16),
                                          mode="bicubic", align_corners=False).clamp(0, 1)
    a = big[:, :, 8:8 + h, 8:8 + w]
    b = big[:, :, 8:8 + h, 8 + shift:8 + shift + w]
    return a.contiguous(), b.contiguous()


def load_png(path):
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(im).permute(2, 0, 1)[None].contiguous()


def pad_to(x, m):
    h, w = x.shape[2:]
    return torch.nn.functional.pad(x, (0, padded(w, m) - w, 0, padded(h, m) - h), mode="replicate")


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(1.0 / mse)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--random-weights", action="store_true", help="tests only")
    p.add_argument("--onnx", required=True)
    p.add_argument("--frames", nargs=2)
    p.add_argument("--provider", default="CPUExecutionProvider")
    p.add_argument("--sizes", default="320x180,200x120",
                   help="synthetic test sizes (before padding), default 320x180,200x120")
    p.add_argument("--tolerance-psnr", type=float, default=None,
                   help="default 50 dB for fp32 exports, 35 dB for fp16")
    a = p.parse_args(argv)

    import onnxruntime as ort
    with open(a.onnx + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format", 1) < 2:
        sys.exit("This sidecar is from the old fixed-size exporter. Re-export with the current export_onnx.py.")
    version = canonical_version(meta.get("architecture") or meta["model"])
    fp16 = meta.get("precision") == "fp16"
    m = int(meta["pad_multiple"])
    model = build(version, a.checkpoint, meta["scale"], a.random_weights, fp16=False)
    sess = ort.InferenceSession(a.onnx, providers=[a.provider])
    dt = np.float16 if fp16 else np.float32

    if a.frames:
        pairs = [tuple(load_png(f) for f in a.frames)]
    else:
        pairs = []
        for i, s in enumerate(a.sizes.split(",")):
            w, h = (int(v) for v in s.lower().split("x"))
            pairs.append(synthetic(w, h, seed=1 + i))

    results, ok = [], True
    tol = a.tolerance_psnr if a.tolerance_psnr is not None else (35.0 if fp16 else 50.0)
    for x0, x1 in pairs:
        h, w = x0.shape[2:]
        p0, p1 = pad_to(x0, m), pad_to(x1, m)
        t = torch.full((1, 1, 1, 1), 0.5)
        with torch.no_grad():
            ref = model(p0, p1, t).numpy()
        out = sess.run(["mid"], {"img0": p0.numpy().astype(dt), "img1": p1.numpy().astype(dt),
                                 "timestep": t.numpy().astype(dt)})[0].astype(np.float32)
        if out.shape != ref.shape:
            sys.exit(f"ONNX output shape {out.shape} != reference {ref.shape}")
        diff = np.abs(ref - out)
        r = {"size": f"{w}x{h}", "padded": f"{p0.shape[3]}x{p0.shape[2]}", "max_abs": float(diff.max()),
             "mean_abs": float(diff.mean()), "psnr_db": psnr(ref, out),
             # A midpoint must differ from both endpoints on a moving pair;
             # if it equals one, the graph is not interpolating.
             "psnr_vs_img0_db": psnr(out, p0.numpy())}
        ok &= r["psnr_db"] >= tol
        results.append(r)
        if a.frames:
            from PIL import Image
            for name, arr in (("mid_torch.png", ref), ("mid_onnx.png", out)):
                img = (np.clip(arr[0].transpose(1, 2, 0)[:h, :w], 0, 1) * 255 + 0.5).astype(np.uint8)
                Image.fromarray(img).save(name)
    print(json.dumps({"model": meta["model"], "provider": sess.get_providers()[0], "results": results}, indent=2))
    print("PASS" if ok else f"FAIL: PSNR below {tol} dB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
