#!/usr/bin/env python3
"""Validate a NIRE dataset before training. Exit code 1 when there are errors.

    python check_dataset.py --config configs/sr1_small_1440p_to_4k.yaml
    python check_dataset.py --data dataset --game gta6 --expected 3840x2160 --report qc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nire.config import load_config  # noqa: E402
from nire.data import scan_sessions, split_sessions  # noqa: E402
from nire.model import ModelConfig  # noqa: E402
from nire.qc import QcConfig, check_frames  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--game", default=None)
    ap.add_argument("--expected", default="3840x2160", help="expected HR size, or 'any'")
    ap.add_argument("--stride", type=int, default=1, help="pixel checks on every Nth frame")
    ap.add_argument("--report", default=None, help="write all issues to this JSON file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = args.data or cfg["data"]["root"]
    game = args.game or cfg["data"].get("game")
    mcfg = ModelConfig.from_dict(cfg["model"])
    sessions = scan_sessions(root, game)
    try:
        train, val = split_sessions(sessions, cfg["data"].get("val_sessions"), cfg["data"].get("val_fraction", 0.15))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        train, val = sorted(sessions), []
    expected = None if args.expected == "any" else tuple(int(v) for v in args.expected.lower().split("x"))
    qc = QcConfig(expected_hr=expected, scale_multiple=mcfg.shuffle, sample_stride=args.stride)
    rep = check_frames(sessions, train, val, qc,
                       progress=lambda i, n: print(f"  {i}/{n} frames", file=sys.stderr, flush=True))

    print(f"{rep.frames} frames in {rep.sessions} sessions ({len(train)} train, {len(val)} validation: {val})")
    by = Counter((i.level, i.check) for i in rep.issues)
    for (level, check), n in sorted(by.items()):
        print(f"  {level:<8}{check:<16}{n}")
    for i in rep.errors[:20]:
        print(f"  ERROR {i.check}: {i.path}: {i.detail}")
    if len(rep.errors) > 20:
        print(f"  ... {len(rep.errors) - 20} more errors")
    if args.report:
        Path(args.report).write_text(json.dumps([asdict(i) for i in rep.issues], indent=2))
    if not val:
        print("error: no validation sessions; record at least 2 sessions per game", file=sys.stderr)
        return 1
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
