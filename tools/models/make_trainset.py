#!/usr/bin/env python3
"""Cut a training set for the default NIRE upscalers from open-licence 4K films.

    python make_trainset.py --sources sources.json --out work/trainset --per-movie 100

Uses the same Xiph frame folders as the benchmark ("frames" in sources.json:
Sintel 4K PNG and Tears of Steel 4K TIFF, both CC-BY 3.0 Blender Foundation),
but never the benchmark's frames or anything within --exclude-window frames of
them, so the scores in sr-results.json stay a test on unseen footage.

Output, in the layout tools/nire/train.py reads (one folder per "session"):

    <out>/dataset/open/<movie>-<part>/<frame>_<k>.png   8-bit RGB HR crops
    <out>/trainset.json                                 sources, licence, exclusions

Each movie is cut into --parts time ranges; a part is a session, so the
training script's validation sessions are whole stretches of the film.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import http_get, list_frames  # noqa: E402


def list_all_frames(index_url: str) -> list[str]:
    """Every frame file in an Apache index, walking every subfolder (list_frames samples 8)."""
    import re
    import urllib.request

    from fetch import UA

    req = urllib.request.Request(index_url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("utf-8", "replace")
    hrefs = [h for h in re.findall(r'href="([^"?#]+)"', html) if not h.startswith(("/", "..", "http"))]
    files = sorted(index_url + h for h in hrefs if h.lower().endswith((".tif", ".tiff", ".png", ".exr")))
    if files:
        return files
    found: list[str] = []
    for d in sorted(h for h in hrefs if h.endswith("/")):
        found += list_frames(index_url + d, 1)
    return sorted(found)


def decode(path: Path) -> np.ndarray:
    """H x W x 3 uint8 via ffmpeg (reads the 16-bit TIFFs PIL can't)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    w, h = (int(v) for v in probe.stdout.strip().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8)[: w * h * 3].reshape(h, w, 3)


def pick_crops(img: np.ndarray, size: int, count: int, rng: random.Random) -> list[tuple[int, int]]:
    """Busy, non-overlapping crops: the busiest first, the rest drawn from the busier half."""
    h, w, _ = img.shape
    if h < size or w < size:
        return []
    y = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    g = np.abs(np.diff(y, axis=0))[:, :-1] + np.abs(np.diff(y, axis=1))[:-1, :]
    cell = 64
    gh, gw = g.shape[0] // cell, g.shape[1] // cell
    grid = g[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    k = size // cell
    cands = []
    for cy in range(0, gh - k + 1, 2):
        for cx in range(0, gw - k + 1, 2):
            cands.append((float(grid[cy:cy + k, cx:cx + k].mean()), cy * cell, cx * cell))
    if not cands:
        return []
    cands.sort(reverse=True)
    if cands[0][0] < 2.0:  # nearly flat frame (fade, title card)
        return []
    picked: list[tuple[int, int]] = []
    busy = cands[1: max(2, len(cands) // 2)]
    pool = [cands[0]] + rng.sample(busy, min(len(busy), 40))
    for _, py, px in pool:
        if all(abs(py - qy) >= size or abs(px - qx) >= size for qy, qx in picked):
            picked.append((py, px))
        if len(picked) == count:
            break
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-movie", type=int, default=100)
    ap.add_argument("--crops-per-frame", type=int, default=2)
    ap.add_argument("--crop", type=int, default=1024, help="HR crop size in pixels")
    ap.add_argument("--parts", type=int, default=8, help="sessions per movie (time ranges)")
    ap.add_argument("--exclude-window", type=int, default=300, help="frames kept away from each benchmark frame")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out = Path(args.out)
    data = out / "dataset" / "open"
    data.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    src = json.loads(Path(args.sources).read_text())
    report = {"license": [], "movies": []}

    for fr in src.get("frames", []):
        movie = fr["id"].split("-")[0]
        # The benchmark's picks, computed exactly as fetch.py does.
        sampled = list_frames(fr["index"])
        step = len(sampled) / fr["count"]
        test = {sampled[int(step * (i + 0.5))] for i in range(fr["count"])}
        names = list_all_frames(fr["index"])
        pos = {u: i for i, u in enumerate(names)}
        banned = set()
        for u in test:
            if u in pos:
                banned.update(range(pos[u] - args.exclude_window, pos[u] + args.exclude_window + 1))
        eligible = [i for i in range(len(names)) if i not in banned]
        n = min(args.per_movie, len(eligible))
        picks = [eligible[int(len(eligible) / n * (j + 0.5))] for j in range(n)]
        print(f"{fr['id']}: {len(names)} frames, {len(test)} benchmark frames, "
              f"{len(eligible)} eligible, fetching {len(picks)}", flush=True)
        written, used = 0, []
        with tempfile.TemporaryDirectory() as tmp:
            for i in picks:
                url = names[i]
                f = Path(tmp) / url.rsplit("/", 1)[1]
                try:
                    http_get(url, f, 400 << 20)
                    img = decode(f)
                except Exception as e:  # noqa: BLE001
                    print(f"  skip {url}: {e}", flush=True)
                    f.unlink(missing_ok=True)
                    continue
                part = i * args.parts // len(names)
                session = data / f"{movie}-{part}"
                session.mkdir(exist_ok=True)
                for k, (y, x) in enumerate(pick_crops(img, args.crop, args.crops_per_frame, rng)):
                    Image.fromarray(img[y:y + args.crop, x:x + args.crop]).save(session / f"{f.stem}_{k}.png",
                                                                                   compress_level=6)
                    written += 1
                used.append(url)
                f.unlink(missing_ok=True)
        print(f"  {written} crops from {len(used)} frames", flush=True)
        report["license"].append({"id": fr["id"], "license": fr["license"], "index": fr["index"]})
        report["movies"].append({"id": fr["id"], "frames_listed": len(names), "benchmark_frames": sorted(test),
                                 "exclude_window": args.exclude_window, "used": used, "crops": written})

    (out / "trainset.json").write_text(json.dumps(report, indent=2))
    total = sum(m["crops"] for m in report["movies"])
    print(f"done: {total} crops in {data}")
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
