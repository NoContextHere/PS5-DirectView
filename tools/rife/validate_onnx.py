"""Compare the exported ONNX graph against the PyTorch RIFE v4.26 reference.

    python validate_onnx.py --checkpoint models/flownet_v4.26.pkl \
        --onnx models/rife_v4.26_2560x1440_s1.0.onnx [--frames a.png b.png] [--provider CUDAExecutionProvider]

Without --frames it uses a synthetic pair (a textured image and the same image
shifted by a few pixels), so the check runs anywhere. With real captures it
also writes mid_torch.png / mid_onnx.png for a visual diff.

Reports max/mean absolute difference and PSNR between the two outputs. This
checks the export, not interpolation quality; FP16 TensorRT is checked
in-app (see docs/RIFE-FRAME-GENERATION.md, "Validating TensorRT").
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


def synthetic(pw, ph, shift=6):
    rng = np.random.default_rng(1)
    base = rng.random((3, ph // 8 + 2, pw // 8 + 2), dtype=np.float32)
    big = torch.nn.functional.interpolate(torch.from_numpy(base)[None], size=(ph + 16, pw + 16),
                                          mode="bicubic", align_corners=False).clamp(0, 1)
    a = big[:, :, 8:8 + ph, 8:8 + pw]
    b = big[:, :, 8:8 + ph, 8 + shift:8 + shift + pw]
    return a.contiguous(), b.contiguous()


def load_png(path, pw, ph):
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(im).permute(2, 0, 1)[None]
    h, w = t.shape[2:]
    return torch.nn.functional.pad(t, (0, pw - w, 0, ph - h), mode="replicate")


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
    p.add_argument("--tolerance-psnr", type=float, default=None,
                   help="default 50 dB for fp32 exports, 35 dB for fp16")
    a = p.parse_args(argv)

    import onnxruntime as ort
    meta = json.load(open(a.onnx + ".json", encoding="utf-8"))
    cw, ch = meta["capture"]
    fp16 = meta.get("precision") == "fp16"
    # Reference is always the FP32 PyTorch model: an FP16 export is judged
    # against full precision, which is what users would otherwise get.
    model, pw, ph = build(a.checkpoint, cw, ch, meta["scale"], a.random_weights)
    if [pw, ph] != meta["padded"]:
        sys.exit(f"ONNX was exported for {meta['padded']}, reference built {pw}x{ph}")

    if a.frames:
        x0, x1 = (load_png(f, pw, ph) for f in a.frames)
    else:
        x0, x1 = synthetic(pw, ph)
    with torch.no_grad():
        ref = model(x0, x1).numpy()
    sess = ort.InferenceSession(a.onnx, providers=[a.provider])
    dt = np.float16 if fp16 else np.float32
    out = sess.run(["mid"], {"img0": x0.numpy().astype(dt), "img1": x1.numpy().astype(dt)})[0]
    out = out.astype(np.float32)

    diff = np.abs(ref - out)
    result = {"provider": sess.get_providers()[0], "max_abs": float(diff.max()),
              "mean_abs": float(diff.mean()), "psnr_db": psnr(ref, out)}
    # A midpoint must differ from both endpoints on a moving pair; if it
    # equals one, the graph is not interpolating.
    result["psnr_vs_img0_db"] = psnr(out, x0.numpy())
    print(json.dumps(result, indent=2))

    if a.frames:
        from PIL import Image
        for name, arr in (("mid_torch.png", ref), ("mid_onnx.png", out)):
            img = (np.clip(arr[0].transpose(1, 2, 0)[:ch, :cw], 0, 1) * 255 + 0.5).astype(np.uint8)
            Image.fromarray(img).save(name)
    tol = a.tolerance_psnr if a.tolerance_psnr is not None else (35.0 if fp16 else 50.0)
    ok = result["psnr_db"] >= tol
    print("PASS" if ok else f"FAIL: PSNR below {tol} dB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
