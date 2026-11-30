#!/usr/bin/env python3
"""Prepare any ONNX upscaler for DirectView's NIRE stage and write its .nire.json.

    python import_model.py --onnx 2x_compact.onnx
    python import_model.py --onnx 2x_compact.onnx --output models/2x_compact_fp16.onnx --fp16 \
        --name "Compact x2" --license "CC-BY-4.0" --source-url https://example.com/model
    python import_model.py --onnx model.onnx --color-order bgr     # trained on OpenCV (BGR) images

Everything runs on the CPU with ONNX Runtime; no GPU or TensorRT needed:
  1. checks the graph: one image input (1 x 3 x H x W), an image output, FP32 or FP16;
  2. measures the scale and the input multiple the model needs (it tries sizes
     that are multiples of 1, 2, 4, ... until one works);
  3. finds the value range it expects (0..1, 0..255 or -1..1) by checking which
     one reproduces a smooth test image;
  4. measures the receptive radius (how far one input pixel's influence
     reaches), which DirectView uses for seam-free tiles;
  5. with --fp16, converts the weights to FP16 and checks the result. TensorRT 11
     builds an engine in the precision the file has, so FP16 files run faster;
  6. writes "<output stem>.nire.json" (schema 2, docs/NIRE.md) next to the model.

Colour order (RGB/BGR) can't be measured; most PyTorch models are RGB, models
trained with OpenCV are often BGR. The measurements are checks, not proofs: run
the model in DirectView and look at it before you trust it.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

RANGES = {"0..1": (0.0, 1.0), "0..255": (0.0, 255.0), "-1..1": (-1.0, 1.0)}
MULTIPLES = (1, 2, 4, 8, 16, 32, 64)


class ImportError_(RuntimeError):
    """A problem the user has to fix; printed without a traceback."""


# ------------------------------------------------------------------ ONNX helpers


def load_graph(path: Path):
    import onnx

    model = onnx.load(str(path))
    init = {i.name for i in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in init]
    if len(inputs) != 1:
        raise ImportError_(f"the model has {len(inputs)} inputs; DirectView's upscaler stage feeds exactly one image")
    if not model.graph.output:
        raise ImportError_("the model has no outputs")

    def dims(value_info):
        out = []
        for d in value_info.type.tensor_type.shape.dim:
            out.append(d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None)
        return out

    inp, outp = inputs[0], model.graph.output[0]
    in_dims, out_dims = dims(inp), dims(outp)
    if len(in_dims) != 4 or len(out_dims) != 4:
        raise ImportError_(f"expected 4-D image tensors (N x C x H x W); got input {in_dims} and output {out_dims}")
    if in_dims[1] not in (None, 3):
        raise ImportError_(f"the input has {in_dims[1]} channels; DirectView feeds 3 (RGB or BGR)")
    if in_dims[0] not in (None, 1):
        raise ImportError_(f"the input batch is fixed at {in_dims[0]}; DirectView feeds one frame at a time")
    elem = inp.type.tensor_type.elem_type
    if elem not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
        raise ImportError_("the input must be float32 or float16; integer-input models are not supported")
    fixed = (in_dims[3], in_dims[2]) if in_dims[2] and in_dims[3] else None
    return model, inp.name, "fp16" if elem == onnx.TensorProto.FLOAT16 else "fp32", fixed


def session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 4  # the probes fail on purpose; keep ORT quiet
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def run(sess, x: np.ndarray, precision: str) -> np.ndarray:
    name = sess.get_inputs()[0].name
    feed = x.astype(np.float16 if precision == "fp16" else np.float32)
    return sess.run(None, {name: feed})[0].astype(np.float32)


# ------------------------------------------------------------------ test images


def smooth_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Low-frequency colour image in [0.1, 0.9]: any decent upscaler reproduces it closely."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    chans = []
    for c in range(3):
        fx, fy, ph = rng.uniform(0.5, 1.5), rng.uniform(0.5, 1.5), rng.uniform(0, 2 * np.pi)
        v = 0.5 + 0.2 * np.sin(2 * np.pi * fx * x / w + ph) * np.cos(2 * np.pi * fy * y / h) + 0.15 * (x / w - 0.5) * (c - 1)
        chans.append(v)
    return np.clip(np.stack(chans)[None], 0.1, 0.9).astype(np.float32)


def bilinear(img: np.ndarray, oh: int, ow: int) -> np.ndarray:
    """1 x C x H x W bilinear resize, align_corners=False (same as PyTorch/ONNX Resize defaults)."""
    _, _, h, w = img.shape

    def axis(n_out, n_in):
        src = (np.arange(n_out, dtype=np.float64) + 0.5) * n_in / n_out - 0.5
        src = np.clip(src, 0, n_in - 1)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, n_in - 1)
        return lo, hi, (src - lo).astype(np.float32)

    y0, y1, fy = axis(oh, h)
    x0, x1, fx = axis(ow, w)
    top = img[:, :, y0][:, :, :, x0] * (1 - fx) + img[:, :, y0][:, :, :, x1] * fx
    bot = img[:, :, y1][:, :, :, x0] * (1 - fx) + img[:, :, y1][:, :, :, x1] * fx
    return top * (1 - fy[:, None]) + bot * fy[:, None]


def psnr(a: np.ndarray, b: np.ndarray, border: int) -> float:
    if border:
        a = a[..., border:-border, border:-border]
        b = b[..., border:-border, border:-border]
    mse = float(np.mean((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


# ------------------------------------------------------------------ probes


def probe_scale(sess, precision: str, fixed):
    """Returns (scale as Fraction, input multiple). Uses the 0..1 range; the scale doesn't depend on it."""
    if fixed:
        w, h = fixed
        y = run(sess, smooth_image(h, w), precision)
        s = Fraction(y.shape[3], w)
        if Fraction(y.shape[2], h) != s:
            raise ImportError_(f"output {y.shape[3]}x{y.shape[2]} is not a uniform upscale of the fixed input {w}x{h}")
        return s, 1
    errors = []
    for m in MULTIPLES:
        w = h = 128 + m  # an odd multiple of m: a model that needs 2m fails here
        try:
            y = run(sess, smooth_image(h, w), precision)
        except Exception as e:  # noqa: BLE001 - ORT raises plain exceptions for shape errors
            errors.append(f"{w}x{h}: {str(e).splitlines()[0][:120]}")
            continue
        if y.ndim != 4 or y.shape[1] < 3:
            raise ImportError_(f"output shape {y.shape} is not an image (expected 1 x 3 x H x W)")
        sx, sy = Fraction(y.shape[3], w), Fraction(y.shape[2], h)
        if sx != sy:
            errors.append(f"{w}x{h}: non-uniform output {y.shape[3]}x{y.shape[2]}")
            continue
        # Confirm with a second size of the same multiple (catches models that crop or pad oddly).
        w2, h2 = w + 2 * m, h + 4 * m
        y2 = run(sess, smooth_image(h2, w2), precision)
        if Fraction(y2.shape[3], w2) != sx or Fraction(y2.shape[2], h2) != sx:
            errors.append(f"{w2}x{h2}: scale changed to {y2.shape[3]}/{w2}")
            continue
        if sx < 1:
            raise ImportError_(f"the model makes images smaller (x{float(sx):g}); NIRE needs an upscaler")
        # Fractional scales need the input to be a multiple of the denominator as well.
        return sx, int(np.lcm(m, sx.denominator))
    raise ImportError_("no input size worked. Tried multiples " + ", ".join(map(str, MULTIPLES)) + ":\n  " +
                       "\n  ".join(errors))


def probe_ranges(sess, precision: str, scale: Fraction, multiple: int, fixed, want_in, want_out):
    """Picks the input/output value range that best reproduces a smooth image. Returns (in, out, table)."""
    if fixed:
        w, h = fixed
    else:
        w, h = (96 + multiple - 1) // multiple * multiple, (64 + multiple - 1) // multiple * multiple
    img = smooth_image(h, w, seed=1)
    oh, ow = int(h * scale), int(w * scale)
    ref = bilinear(img, oh, ow)
    border = max(2, int(4 * scale))
    table = {}
    for in_name, (ib, iw) in RANGES.items():
        if want_in and in_name != want_in:
            continue
        y = run(sess, img * (iw - ib) + ib, precision)
        for out_name, (ob, ow_) in RANGES.items():
            if want_out and out_name != want_out:
                continue
            table[(in_name, out_name)] = psnr((y[:, :3] - ob) / (ow_ - ob), ref, border)
    best = max(table, key=table.get)
    return best[0], best[1], table


def probe_radius(sess, precision: str, scale: Fraction, multiple: int, fixed, rng_in, rng_out) -> tuple[int, bool]:
    """Receptive radius in input pixels from an impulse response. Returns (radius, reaches_the_edge)."""
    ib, iw = RANGES[rng_in]
    ob, ow_ = RANGES[rng_out]
    sizes = [fixed[0]] if fixed else [96, 192, 384]
    radius, edge = 0, True
    for size in sizes:
        s = size if fixed else (size + multiple - 1) // multiple * multiple
        hgt = fixed[1] if fixed else s
        flat = np.full((1, 3, hgt, s), 0.5, np.float32)
        bump = flat.copy()
        cy, cx = hgt // 2, s // 2
        bump[:, :, cy, cx] = 0.9
        a = (run(sess, flat * (iw - ib) + ib, precision)[:, :3] - ob) / (ow_ - ob)
        b = (run(sess, bump * (iw - ib) + ib, precision)[:, :3] - ob) / (ow_ - ob)
        changed = np.argwhere(np.abs(b - a).max(axis=(0, 1)) > 2e-3)
        if not len(changed):
            return 1, False
        ys = (changed[:, 0] + 0.5) / float(scale) - 0.5
        xs = (changed[:, 1] + 0.5) / float(scale) - 0.5
        radius = int(math.ceil(max(np.abs(ys - cy).max(), np.abs(xs - cx).max()))) + 2
        out_h, out_w = a.shape[2], a.shape[3]
        edge = changed[:, 0].min() == 0 or changed[:, 1].min() == 0 or \
            changed[:, 0].max() == out_h - 1 or changed[:, 1].max() == out_w - 1
        if not edge:
            break
    return radius, edge


def to_fp16(src: Path, dst: Path) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(src))
    # keep_io_types=False: FP16 input/output too, so TensorRT 11 (strongly typed) builds a pure FP16 engine.
    model16 = convert_float_to_float16(model, keep_io_types=False)
    onnx.save(model16, str(dst))


# ------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="the model to import")
    ap.add_argument("--output", default=None, help="write the (converted) model here; default: next to --onnx")
    ap.add_argument("--fp16", action="store_true", help="convert FP32 weights to FP16 (faster engine, checked)")
    ap.add_argument("--name", default=None, help="name shown in DirectView (default: file name)")
    ap.add_argument("--color-order", choices=["rgb", "bgr"], default="rgb")
    ap.add_argument("--input-range", choices=list(RANGES), default=None, help="skip detection and use this")
    ap.add_argument("--output-range", choices=list(RANGES), default=None, help="skip detection and use this")
    ap.add_argument("--license", default=None, help="licence of the weights, e.g. CC-BY-4.0")
    ap.add_argument("--source-url", default=None, help="where the weights come from")
    ap.add_argument("--min-psnr", type=float, default=28.0,
                    help="smooth-image check: below this the model is refused (dB vs bilinear)")
    args = ap.parse_args(argv)

    try:
        src = Path(args.onnx)
        if not src.exists():
            raise ImportError_(f"{src} not found")
        dst = Path(args.output) if args.output else src
        if dst.suffix.lower() != ".onnx":
            raise ImportError_("--output must end in .onnx")

        _, in_name, precision, fixed = load_graph(src)
        print(f"{src.name}: input '{in_name}' {precision}" + (f", fixed size {fixed[0]}x{fixed[1]}" if fixed else ", dynamic size"))
        sess = session(src)
        scale, multiple = probe_scale(sess, precision, fixed)
        print(f"  scale x{float(scale):g} ({scale.numerator}/{scale.denominator}), input multiple {multiple}")
        rin, rout, table = probe_ranges(sess, precision, scale, multiple, fixed, args.input_range, args.output_range)
        for (i, o), p in sorted(table.items(), key=lambda kv: -kv[1]):
            print(f"  range in {i:<6} out {o:<6}: {p:5.1f} dB vs bilinear on a smooth image")
        best = table[(rin, rout)]
        if best < args.min_psnr:
            raise ImportError_(f"no value range reproduces a smooth image (best {best:.1f} dB < {args.min_psnr} dB). "
                               "Is this an image upscaler? Pass --input-range/--output-range if you know them.")
        print(f"  -> input range {rin}, output range {rout}")
        close = [k for k, p in table.items() if k != (rin, rout) and p >= best - 1.0]
        if close:
            print("  note: " + ", ".join(f"in {i} / out {o}" for i, o in close) + " works about as well on this test. "
                  "A nearly linear model can't tell; if colours look washed out or too dark in DirectView, "
                  "re-run with --input-range/--output-range.")
        radius, edge = probe_radius(sess, precision, scale, multiple, fixed, rin, rout)
        print(f"  receptive radius about {radius} input px" + (" (reaches the test image's edge: tiles may show seams)" if edge else ""))

        if args.fp16 and precision == "fp32":
            if dst.resolve() == src.resolve():
                raise ImportError_("--fp16 needs --output (a new file for the converted model)")
            to_fp16(src, dst)
            sess16 = session(dst)
            img = smooth_image(64 if not fixed else fixed[1], 64 if not fixed else fixed[0], seed=2)
            if not fixed:
                img = img[:, :, : 64 // multiple * multiple or multiple, : 64 // multiple * multiple or multiple]
            ib, iw = RANGES[rin]
            ob, ow_ = RANGES[rout]
            y32 = (run(sess, img * (iw - ib) + ib, "fp32") - ob) / (ow_ - ob)
            y16 = (run(sess16, img * (iw - ib) + ib, "fp16") - ob) / (ow_ - ob)
            err = float(np.abs(np.clip(y32, 0, 1) - np.clip(y16, 0, 1)).max())
            print(f"  FP16 conversion: max difference {err:.4f} (0..1 units)")
            if err > 2e-2:
                raise ImportError_(f"the FP16 version differs too much from FP32 (max {err:.4f}); keep FP32")
            precision = "fp16"
        elif dst.resolve() != src.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

        meta = {
            "schema": 2,
            "kind": "upscaler",
            "name": args.name or dst.stem,
            "scale": float(scale),
            "input_multiple": multiple,
            "receptive_radius": radius,
            "color_order": args.color_order,
            "input_range": list(RANGES[rin]),
            "output_range": list(RANGES[rout]),
            "precision": precision,
            "trained": True,
            "fixed_input_size": list(fixed) if fixed else None,
            "imported_from": src.name,
            "probe": {"smooth_image_psnr_db": round(best, 2), "receptive_field_reaches_edge": bool(edge)},
        }
        if args.license:
            meta["license"] = args.license
        if args.source_url:
            meta["source_url"] = args.source_url
        sidecar = dst.with_suffix(".nire.json")
        sidecar.write_text(json.dumps(meta, indent=2))
        print(f"wrote {sidecar}" + (f" and {dst}" if dst.resolve() != src.resolve() else ""))
        if fixed:
            print("note: fixed input size. DirectView can only run it on a matching capture or as square tiles; "
                  "re-export it with dynamic height/width if you can.")
        return 0
    except ImportError_ as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
