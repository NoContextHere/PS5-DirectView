#!/usr/bin/env python3
"""Analytic compute/memory cost of NIRE-SR1 presets. Estimates only; run benchmark.py for real numbers.

    python estimate_cost.py --input-size 2560x1440 --scale 1.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.model import PRESETS, ModelConfig, estimate_cost  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-size", default="2560x1440")
    ap.add_argument("--scale", default="1.5")
    args = ap.parse_args()
    w, _, h = args.input_size.partition("x")
    print(f"{'preset':<8}{'output':>11}{'GFLOP/frame':>13}{'params':>9}{'feature map MB':>16}{'act. traffic GB':>17}")
    for p in PRESETS:
        c = estimate_cost(ModelConfig.from_names(p, args.scale), int(w), int(h))
        print(f"{p:<8}{c['output']:>11}{c['gflops']:>13.1f}{c['params']:>9,}{c['feature_map_mb_fp16']:>16.1f}"
              f"{c['activation_traffic_gb_fp16']:>17.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
