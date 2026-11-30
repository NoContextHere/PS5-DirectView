#!/usr/bin/env python3
"""Markdown tables from eval_fg.py / eval_sr.py results (for docs/MODELS.md).

    python summarize.py --fg fg-results.json --sr sr-results.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys


def fg_table(path: str) -> str:
    d = json.load(open(path))
    base = next(m for m in d["models"] if m["id"] == "blend")["per_triplet_psnr"]
    rows = ["| Model | Flow scale | PSNR mean | PSNR median | SSIM | Beats blend | GFLOP @1080p | Params |",
            "|---|---|---|---|---|---|---|---|"]
    for m in sorted(d["models"], key=lambda m: -m["psnr"]):
        p = m["per_triplet_psnr"]
        wins = sum(a > b for a, b in zip(p, base))
        scale = "" if m["scale"] is None else f"{m['scale']:.1f}"
        params = f"{m['params'] / 1e6:.1f} M" if m.get("params") else ""
        rows.append(f"| {m['id']} | {scale} | {m['psnr']:.2f} | {statistics.median(p):.2f} | {m['ssim']:.4f} | "
                    f"{wins}/{len(p)} | {m['gflops_1080p']:.0f} | {params} |")
    return "\n".join(rows)


def sr_table(path: str) -> str:
    d = json.load(open(path))
    has_lpips = any(m.get("lpips") is not None for m in d["models"])
    head = "| Model | Arch | PSNR clean | PSNR card | SSIM | GMSD |" + (" LPIPS card |" if has_lpips else "") + \
           " GFLOP 1080p->4K | Params |"
    rows = [head, "|" + "---|" * (head.count("|") - 1)]
    for m in sorted(d["models"], key=lambda m: -(m.get("psnr_card") or 0)):
        lp = f" {m['lpips_card']:.4f} |" if has_lpips and m.get("lpips_card") is not None else (" |" if has_lpips else "")
        params = f"{m['params'] / 1e3:.0f} k" if m.get("params") else ""
        rows.append(f"| {m['id']} | {m.get('architecture', '')} | {m['psnr']:.2f} | {m['psnr_card']:.2f} | "
                    f"{m['ssim']:.4f} | {m['gmsd']:.4f} |{lp} {m.get('gflops_1080p') or 0:.0f} | {params} |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fg")
    ap.add_argument("--sr")
    args = ap.parse_args()
    if args.fg:
        print(fg_table(args.fg), "\n")
    if args.sr:
        print(sr_table(args.sr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
