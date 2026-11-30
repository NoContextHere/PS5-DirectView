#!/usr/bin/env python3
"""Quality on unseen footage: NIRE vs bilinear and bicubic, per session.

    python evaluate.py --checkpoint checkpoints/gta6/best.pth --data dataset --game gta6 \
        --sessions gta6/2026-11-30_desert --save-crops eval_crops/

Uses the validation sessions stored in the checkpoint unless --sessions is
given. Never evaluate on sessions the model was trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.checkpoint import load_checkpoint  # noqa: E402
from nire.data import FrameDataset, scan_sessions  # noqa: E402
from nire.degrade import DegradeConfig  # noqa: E402
from nire.metrics import psnr, ssim_8bit  # noqa: E402
from nire.tiling import tiled_forward  # noqa: E402


def to_img(t: torch.Tensor) -> Image.Image:
    a = (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--game", default=None)
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--crop", type=int, default=None, help="centre crop in LR px (bounds memory)")
    ap.add_argument("--tile", type=int, default=0, help="evaluate through tiled inference")
    ap.add_argument("--save-crops", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, ck = load_checkpoint(args.checkpoint, device)
    sessions = scan_sessions(args.data, args.game)
    names = args.sessions or ck.get("val_sessions") or []
    if not names:
        print("error: no evaluation sessions (pass --sessions)", file=sys.stderr)
        return 2
    held_out = set(ck.get("val_sessions") or [])
    unknown = [n for n in names if n not in held_out]
    if unknown:
        print(f"warning: {unknown} are not in this checkpoint's held-out sessions; make sure they were not trained on",
              file=sys.stderr)
    missing = [n for n in names if n not in sessions]
    if missing:
        print(f"error: sessions not found: {missing}", file=sys.stderr)
        return 2

    frames = [f for n in names for f in sessions[n]]
    ds = FrameDataset(frames, cfg.unshuffle, cfg.shuffle, DegradeConfig.from_dict(ck.get("config", {}).get("degrade")),
                      args.max_frames, args.crop)
    rows = defaultdict(lambda: defaultdict(list))
    crops = Path(args.save_crops) if args.save_crops else None
    if crops:
        crops.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for i in range(len(ds)):
            lr, hr, name = ds[i]
            lr, hr = lr[None].to(device), hr[None].to(device)
            out = tiled_forward(model, lr, args.tile, cfg.receptive_radius(), cfg.unshuffle, cfg.shuffle) \
                if args.tile else model(lr)
            size = hr.shape[-2:]
            cands = {
                "nire": out,
                "bilinear": F.interpolate(lr, size=size, mode="bilinear", align_corners=False),
                "bicubic": F.interpolate(lr, size=size, mode="bicubic", align_corners=False),
            }
            session = name.rsplit("/", 1)[0]
            for k, v in cands.items():
                rows[session][f"{k}_psnr"].append(psnr(v, hr))
                rows[session][f"{k}_ssim"].append(ssim_8bit(v, hr))
            if crops and i < 8:
                h, w = size
                y0, x0, s = h // 2 - 192, w // 2 - 192, 384
                strip = torch.cat([cands["bicubic"][0, :, y0:y0 + s, x0:x0 + s], out[0, :, y0:y0 + s, x0:x0 + s],
                                   hr[0, :, y0:y0 + s, x0:x0 + s]], dim=2)
                to_img(strip).save(crops / f"{i:03d}_bicubic_nire_target.png")

    print(f"{'session':<40}{'frames':>7}{'NIRE PSNR':>11}{'bicubic':>9}{'bilinear':>10}{'NIRE SSIM':>11}{'bicubic':>9}")
    summary = {}
    for s, r in sorted(rows.items()):
        m = {k: float(np.mean(v)) for k, v in r.items()}
        summary[s] = m
        print(f"{s:<40}{len(r['nire_psnr']):>7}{m['nire_psnr']:>11.3f}{m['bicubic_psnr']:>9.3f}{m['bilinear_psnr']:>10.3f}"
              f"{m['nire_ssim']:>11.4f}{m['bicubic_ssim']:>9.4f}")
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
