#!/usr/bin/env python3
"""Cut a small, fixed benchmark set out of open-licence footage.

    python make_testset.py --media downloads/media --out testset/

  testset/fg/<clip>_<n>/{0,1,2}.png   three consecutive frames of 60 fps footage
                                       (1920x1080). RIFE gets 0 and 2 and must
                                       produce 1: exactly DirectView's 30 -> 60 job.
  testset/sr/<clip>_<n>_hr.png        1024x1024 crop of a 4K frame
  testset/sr/<clip>_<n>_lr.png        the same crop at 512x512 (area downscale,
                                       like a capture card scaling 4K to 1080p)
  testset/sr/<clip>_<n>_lr_card.png   ...plus 4:2:0 chroma and JPEG q90, like the
                                       USB card's compressed stream
Frame positions are fixed (evenly spaced, deterministic) so every run of the
benchmark sees the same images.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def frames_at(path: Path, t: float, count: int, scale: str | None = None) -> list[Image.Image]:
    vf = ["-vf", f"scale={scale}:flags=area"] if scale else []
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), *vf, "-frames:v", str(count),
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    imgs, pos = [], 0
    sig = b"\x89PNG\r\n\x1a\n"
    starts = [i for i in range(len(raw)) if raw.startswith(sig, i)] if raw else []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(raw)
        imgs.append(Image.open(io.BytesIO(raw[s:e])).convert("RGB"))
    return imgs


def busiest_crop(img: Image.Image, size: int) -> Image.Image:
    a = np.asarray(img.convert("L"), dtype=np.float32)
    best, box = -1.0, (0, 0)
    for y in range(0, a.shape[0] - size + 1, size // 2):
        for x in range(0, a.shape[1] - size + 1, size // 2):
            p = a[y:y + size, x:x + size]
            score = float(np.abs(np.diff(p, axis=0)).mean() + np.abs(np.diff(p, axis=1)).mean())
            if score > best:
                best, box = score, (x, y)
    return img.crop((box[0], box[1], box[0] + size, box[1] + size))


def card_degrade(lr: Image.Image) -> Image.Image:
    ycc = lr.convert("YCbCr")
    y, cb, cr = ycc.split()
    half = (lr.width // 2, lr.height // 2)
    cb = cb.resize(half, Image.BILINEAR).resize(lr.size, Image.BILINEAR)
    cr = cr.resize(half, Image.BILINEAR).resize(lr.size, Image.BILINEAR)
    buf = io.BytesIO()
    Image.merge("YCbCr", (y, cb, cr)).convert("RGB").save(buf, "JPEG", quality=90, subsampling=0)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--media", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fg-count", type=int, default=24)
    ap.add_argument("--sr-count", type=int, default=16)
    args = ap.parse_args()
    media, out = Path(args.media), Path(args.out)
    (out / "fg").mkdir(parents=True, exist_ok=True)
    (out / "sr").mkdir(parents=True, exist_ok=True)
    index = {"fg": [], "sr": []}

    fg_sources = [p for p in (media / "bbb_1080p60.mp4", media / "bbb_2160p60.mp4") if p.exists()][:1]
    for src in fg_sources:
        d = duration(src)
        scale = "1920:1080" if "2160" in src.name else None
        for i in range(args.fg_count):
            t = d * (0.06 + 0.88 * i / max(1, args.fg_count - 1))
            imgs = frames_at(src, t, 3, scale)
            if len(imgs) < 3:
                continue
            name = f"{src.stem}_{i:02d}"
            (out / "fg" / name).mkdir(exist_ok=True)
            for k, im in enumerate(imgs):
                im.save(out / "fg" / name / f"{k}.png")
            index["fg"].append({"name": name, "source": src.name, "time": round(t, 3)})
            print("fg", name)

    sr_sources = [p for p in (media / "bbb_2160p60.mp4", media / "sintel_4k.mkv") if p.exists()]
    for src in sr_sources:
        d = duration(src)
        n = args.sr_count // max(1, len(sr_sources))
        for i in range(n):
            t = d * (0.08 + 0.84 * i / max(1, n - 1))
            imgs = frames_at(src, t, 1)
            if not imgs or imgs[0].width < 3000:
                continue
            hr = busiest_crop(imgs[0], 1024)
            lr = hr.resize((512, 512), Image.BOX)
            name = f"{src.stem}_{i:02d}"
            hr.save(out / "sr" / f"{name}_hr.png")
            lr.save(out / "sr" / f"{name}_lr.png")
            card_degrade(lr).save(out / "sr" / f"{name}_lr_card.png")
            index["sr"].append({"name": name, "source": src.name, "time": round(t, 3)})
            print("sr", name)

    (out / "index.json").write_text(json.dumps(index, indent=2))
    print(f"{len(index['fg'])} frame-generation triplets, {len(index['sr'])} upscaling crops")
    return 0 if index["fg"] or index["sr"] else 1


if __name__ == "__main__":
    sys.exit(main())
