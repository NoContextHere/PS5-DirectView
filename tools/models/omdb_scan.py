#!/usr/bin/env python3
"""List OpenModelDB upscalers that DirectView could ship as a default.

    git clone --depth 1 https://github.com/OpenModelDB/open-model-database omdb
    python omdb_scan.py --db omdb --out candidates.json

Keeps models that are 2x, RGB in/out, small enough to run in real time, and
under a licence that allows redistribution inside an AGPL-3.0 app (no
NonCommercial, no NoDerivatives, no missing licence). The result is the input
for fetch.py and the benchmarks; nothing here decides quality.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Licences that allow bundling the weights with DirectView (AGPL-3.0).
# CC-BY needs attribution (written into THIRD_PARTY notes); CC-BY-SA and the
# GPL family are allowed but flagged so a human looks at them.
PERMISSIVE = {
    "CC0-1.0": "ok", "Unlicense": "ok", "WTFPL": "ok", "MIT": "ok", "Apache-2.0": "ok",
    "BSD-2-Clause": "ok", "BSD-3-Clause": "ok", "CC-BY-4.0": "attribution", "CC-BY-3.0": "attribution",
    "CC-BY-SA-4.0": "share-alike", "GPL-3.0": "copyleft", "GPL-3.0-only": "copyleft",
    "GPL-3.0-or-later": "copyleft", "AGPL-3.0": "copyleft", "AGPL-3.0-only": "copyleft",
    "AGPL-3.0-or-later": "copyleft",
}

# Architectures with a realistic chance of running a 1080p -> 4K frame in a
# few milliseconds on a TensorRT GPU. Transformers (DAT, HAT, SwinIR, ATD...)
# and full ESRGAN are far too slow and are left out on purpose.
LIGHT_ARCHES = {
    "compact", "span", "spanplus", "plksr", "realplksr", "mosr", "rtmosr", "artcnn", "safmn",
    "omnisr", "ditn", "seemore", "superultracompact", "ultracompact", "fsrcnn", "espcn", "lmlt",
    "metaflexnet", "tscunet", "esc", "sebica", "span-s", "asid", "fdat",
}

MAX_BYTES = 40 * 1024 * 1024  # bigger checkpoints are not real-time models


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="clone of OpenModelDB/open-model-database")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=int, default=2)
    args = ap.parse_args()

    models_dir = Path(args.db) / "data" / "models"
    arch_counts: dict[str, int] = {}
    keep = []
    for p in sorted(models_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"skip {p.name}: {e}", file=sys.stderr)
            continue
        if d.get("scale") != args.scale:
            continue
        lic = d.get("license")
        lic = lic[0] if isinstance(lic, list) and lic else lic
        if lic not in PERMISSIVE:
            continue
        arch = str(d.get("architecture", "")).lower()
        arch_counts[arch] = arch_counts.get(arch, 0) + 1
        if arch not in LIGHT_ARCHES:
            continue
        if d.get("inputChannels", 3) != 3 or d.get("outputChannels", 3) != 3:
            continue
        files = []
        for r in d.get("resources", []):
            typ = str(r.get("type", "")).lower()
            size = int(r.get("size") or 0)
            if typ not in ("pth", "safetensors", "onnx", "ckpt", "pt"):
                continue
            if size and size > MAX_BYTES:
                continue
            files.append({"type": typ, "platform": r.get("platform"), "size": size,
                          "sha256": r.get("sha256"), "urls": r.get("urls", [])})
        if not files:
            continue
        keep.append({
            "id": p.stem, "name": d.get("name"), "author": d.get("author"), "license": lic,
            "license_class": PERMISSIVE[lic], "architecture": arch, "size": d.get("size"),
            "scale": d.get("scale"), "tags": d.get("tags", []), "date": d.get("date"),
            "dataset": d.get("dataset"), "description": (d.get("description") or "")[:400],
            "files": files, "url": f"https://openmodeldb.info/models/{p.stem}",
        })

    Path(args.out).write_text(json.dumps(keep, indent=2), encoding="utf-8")
    print("Permissive 2x models per architecture:", json.dumps(dict(sorted(arch_counts.items()))))
    print(f"{len(keep)} light candidates written to {args.out}")
    for m in keep:
        print(f"  {m['id']:<48} {m['architecture']:<11} {m['license']:<13} {','.join(m['tags'])[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
