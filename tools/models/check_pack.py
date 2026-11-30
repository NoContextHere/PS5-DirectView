#!/usr/bin/env python3
"""Check a built default-model pack (models/) before it ships.

    python check_pack.py --models ../../models --testset <make_testset.py output> [--triplets 8]

For every file in models/manifest.json:
  * the file and its sidecar exist and the sha256 matches the manifest;
  * every rule points at a listed file;
  * RIFE files run in ONNX Runtime on the CPU exactly as shipped (FP16
    included) on 512x512 crops of the benchmark triplets (1024x1024 crops of
    the triplets scaled to 2x for half-resolution-flow files, which are meant
    for frames above 1440p), and must beat a plain 50/50 blend on average;
  * NIRE files run the way DirectView runs them (sidecar padding and ranges)
    on the benchmark crops and must beat bilinear on average.
A failed check exits non-zero with the reason. This tests the export, not
speed: nothing here says how fast a GPU runs the files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), np.float32).transpose(2, 0, 1)[None] / 255.0


def psnr_y(a: np.ndarray, b: np.ndarray, border: int = 4) -> float:
    w = np.array([0.299, 0.587, 0.114], np.float32)[None, :, None, None]
    ya, yb = (a * w).sum(1), (b * w).sum(1)
    if border:
        ya, yb = ya[..., border:-border, border:-border], yb[..., border:-border, border:-border]
    mse = float(np.mean((ya - yb) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def session(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def rgb2x(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((img.width * 2, img.height * 2), Image.BICUBIC)
    return np.asarray(img, np.float32).transpose(2, 0, 1)[None] / 255.0


def check_rife(path: Path, side: dict, triplets: list[Path], crop: int) -> tuple[float, float]:
    """Half-resolution flow files (scale 0.5) are for frames above 1440p, so they
    get the triplets at twice the size (motion in pixels doubles, as at 4K)."""
    sess = session(path)
    names = [i.name for i in sess.get_inputs()]
    dtype = np.float16 if "float16" in sess.get_inputs()[0].type else np.float32
    pad = int(side.get("pad_multiple", 64))
    big = float(side.get("scale", 1.0)) < 1.0
    load = rgb2x if big else rgb
    crop = crop * 2 if big else crop
    got, base = [], []
    for t in triplets:
        f0, f1, f2 = (load(t / f"{i}.png") for i in range(3))
        _, _, h, w = f0.shape
        y, x = (h - crop) // 2, (w - crop) // 2
        f0, f1, f2 = (f[..., y:y + crop, x:x + crop] for f in (f0, f1, f2))
        p = (-crop) % pad
        a, b = (np.pad(f, ((0, 0), (0, 0), (0, p), (0, p)), mode="edge") for f in (f0, f2))
        feed = {names[0]: a.astype(dtype), names[1]: b.astype(dtype)}
        if len(names) > 2:
            feed[names[2]] = np.full((1, 1, 1, 1), 0.5, dtype)
        mid = sess.run(None, feed)[0].astype(np.float32)[..., :crop, :crop].clip(0, 1)
        got.append(psnr_y(mid, f1))
        base.append(psnr_y((f0 + f2) / 2, f1))
    return float(np.mean(got)), float(np.mean(base))


def check_nire(path: Path, side: dict, crops: list[Path]) -> tuple[float, float]:
    sess = session(path)
    inp = sess.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    mult = int(side.get("input_multiple", 1) or 1)
    lo_i, hi_i = side.get("input_range", [0, 1])
    lo_o, hi_o = side.get("output_range", [0, 1])
    got, base = [], []
    for hr_path in crops:
        hr = rgb(hr_path)
        lr_img = Image.open(str(hr_path).replace("_hr.png", "_lr.png")).convert("RGB")
        lr = np.asarray(lr_img, np.float32).transpose(2, 0, 1)[None] / 255.0
        _, _, h, w = lr.shape
        ph, pw = (-h) % mult, (-w) % mult
        x = np.pad(lr, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="edge")
        out = sess.run(None, {inp.name: (x * (hi_i - lo_i) + lo_i).astype(dtype)})[0].astype(np.float32)
        out = ((out - lo_o) / (hi_o - lo_o))[..., : 2 * h, : 2 * w].clip(0, 1)
        got.append(psnr_y(out, hr))
        bil = np.asarray(lr_img.resize((2 * w, 2 * h), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
        base.append(psnr_y(bil, hr))
    return float(np.mean(got)), float(np.mean(base))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="the models/ folder (has manifest.json)")
    ap.add_argument("--testset", required=True)
    ap.add_argument("--triplets", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    args = ap.parse_args()

    root = Path(args.models)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != 1:
        raise SystemExit("manifest schema must be 1")
    listed = {m["file"]: m for m in manifest["models"]}
    problems = []
    for kind, rules in manifest["rules"].items():
        for r in rules:
            if r["file"] not in listed:
                problems.append(f"rules.{kind} names {r['file']}, which the manifest does not list")
            if not r.get("match"):
                problems.append(f"rules.{kind} has a rule without 'match'")

    ts = Path(args.testset)
    fg_dirs = sorted(p for p in (ts / "fg").iterdir() if (p / "2.png").exists())
    step = max(1, len(fg_dirs) // args.triplets)
    triplets = fg_dirs[::step][: args.triplets]
    crops = sorted((ts / "sr").glob("*_hr.png"))

    for file, m in listed.items():
        path = root / file
        if not path.exists():
            problems.append(f"{file} is missing")
            continue
        if sha256(path) != m.get("sha256"):
            problems.append(f"{file}: sha256 does not match the manifest")
        side_path = path.with_suffix(".nire.json") if m["kind"] == "upscaler" else Path(str(path) + ".json")
        if not side_path.exists():
            problems.append(f"{file}: sidecar {side_path.name} is missing")
            continue
        side = json.loads(side_path.read_text())
        if m["kind"] == "framegen":
            got, base = check_rife(path, side, triplets, args.crop)
            label = "blend"
        else:
            got, base = check_nire(path, side, crops)
            label = "bilinear"
        ok = got > base
        print(f"{'ok  ' if ok else 'FAIL'} {file:<44} {got:6.2f} dB vs {label} {base:6.2f} dB  "
              f"{path.stat().st_size / 1e6:6.1f} MB")
        if not ok:
            problems.append(f"{file} does not beat {label} ({got:.2f} vs {base:.2f} dB)")

    for p in problems:
        print("PROBLEM:", p)
    print("pack ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
