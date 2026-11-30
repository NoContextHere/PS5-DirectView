#!/usr/bin/env python3
"""Build DirectView's default-model pack: the "models" folder that ships next
to PS5DirectView.exe in GPU builds.

    python build_pack.py --rife-weights <dir with flownet_v4.*.pkl> --out <repo root>
        [--sr-weights <fetch.py output>] [--reuse]

--reuse keeps model files that are already in models/ (only new entries are
exported), so adding a model does not rewrite the ones that ship already.

The trained NIRE checkpoints live in checkpoints/ next to this script (weights
only, a few hundred KB each); the RIFE weights come from Practical-RIFE
(tools/rife/download_weights.py).

defaults.json (next to this script) is the decision: which upscalers and
RIFE versions ship, and the ordered rules that pick one per GPU class and
frame size (docs/MODELS.md explains why). Entries marked "extra": true ship
too but no rule picks them; they are there for the user to choose. This script turns it into

    models/manifest.json      rules + one entry per file (licence, source, cost, sha256)
    models/nire/<id>.onnx     + <id>.nire.json    (tools/nire/export_onnx.py, or export_sr.py)
    models/rife/<id>.onnx     + <id>.onnx.json    (tools/rife/export_onnx.py)
    models/LICENSES.md        attribution for every shipped weight file

and checks that every rule points at a file in the pack. Everything runs on
the CPU; no GPU or TensorRT needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def inline_weights(onnx_path: Path) -> None:
    """One self-contained file per model: newer PyTorch exporters write the
    weights to "<model>.onnx.data" next to the graph; fold them back in."""
    import onnx

    data = onnx_path.with_name(onnx_path.name + ".data")
    if not data.exists():
        return
    model = onnx.load(str(onnx_path))  # reads the external data too
    onnx.save_model(model, str(onnx_path), save_as_external_data=False)
    data.unlink()


def nire_gflops(model_config: dict, width: int, height: int) -> float:
    sys.path.insert(0, str(TOOLS / "nire"))
    from nire.model import ModelConfig, estimate_cost

    return float(estimate_cost(ModelConfig.from_dict(model_config), width, height)["gflops"])


def build_upscaler(u: dict, root: Path, args) -> dict:
    onnx = root / "nire" / f"{u['id']}.onnx"
    side_path = onnx.with_suffix(".nire.json")
    reuse = args.reuse and onnx.exists() and side_path.exists()
    if u.get("source", "nire") == "nire":
        ckpt = Path(args.nire_checkpoints) / u["checkpoint"]
        if not reuse:
            run([sys.executable, str(TOOLS / "nire" / "export_onnx.py"), "--checkpoint", str(ckpt), "--output", str(onnx),
                 "--precision", u.get("precision", "fp16"), "--name", u["name"]])
            inline_weights(onnx)
        side = json.loads(side_path.read_text())
        if not side.get("trained"):
            raise SystemExit(f"{ckpt} is not a trained checkpoint")
        side["gflops_1080p_to_4k"] = round(nire_gflops(side["model_config"], 1920, 1080), 1)
        side["gflops_1440p"] = round(nire_gflops(side["model_config"], 2560, 1440), 1)
    else:  # a ready-made model, e.g. from OpenModelDB (export_sr.py measures and checks it)
        if not reuse:
            ckpt = next(p for p in (Path(args.sr_weights) / "sr").iterdir() if p.stem == u["checkpoint"])
            run([sys.executable, str(HERE / "export_sr.py"), "--checkpoint", str(ckpt), "--output", str(onnx),
                 "--name", u["name"], "--license", u["license"], "--source-url", u["source_url"],
                 "--author", u.get("author", ""), "--precision", u.get("precision", "fp16")])
        side = json.loads(side_path.read_text())
    side.update({"license": u["license"], "source_url": u["source_url"], "author": u.get("author", "")})
    if u.get("training"):
        side["training"] = u["training"]
    side_path.write_text(json.dumps(side, indent=2) + "\n")
    return {"file": f"nire/{onnx.name}", "kind": "upscaler", "name": u["name"], "license": u["license"],
            "source_url": u["source_url"], "author": u.get("author", ""), "bytes": onnx.stat().st_size,
            "sha256": sha256(onnx), "gflops_1080p": side.get("gflops_1080p_to_4k"), "note": u.get("note", "")}


def build_framegen(f: dict, root: Path, args) -> dict:
    onnx = root / "rife" / f"{f['id']}.onnx"
    ckpt = Path(args.rife_weights) / f["checkpoint"]
    side_path = Path(str(onnx) + ".json")
    if not (args.reuse and onnx.exists() and side_path.exists()):
        run([sys.executable, str(TOOLS / "rife" / "export_onnx.py"), "--model", f["version"], "--checkpoint", str(ckpt),
             "--precision", f.get("precision", "fp16"), "--scale", str(f["scale"]), "--output", str(onnx)])
    side = json.loads(side_path.read_text())
    # Catalog fields; DirectView's RIFE sidecar reader ignores keys it does not know.
    side.update({"kind": "framegen", "name": f["name"], "license": f["license"], "source_url": f["source_url"],
                 "author": f.get("author", ""), "gflops_1080p": f.get("gflops_1080p")})
    side_path.write_text(json.dumps(side, indent=2) + "\n")
    return {"file": f"rife/{onnx.name}", "kind": "framegen", "name": f["name"], "license": f["license"],
            "source_url": f["source_url"], "author": f.get("author", ""), "bytes": onnx.stat().st_size,
            "sha256": sha256(onnx), "gflops_1080p": f.get("gflops_1080p"), "note": f.get("note", "")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--defaults", default=str(HERE / "defaults.json"))
    ap.add_argument("--rife-weights", required=True, help="folder with flownet_v4.*.pkl (fetch.py: <out>/rife)")
    ap.add_argument("--nire-checkpoints", default=str(HERE / "checkpoints"),
                    help="folder holding the NIRE training runs named in defaults.json (default: the ones in the repo)")
    ap.add_argument("--sr-weights", default="", help="fetch.py output, for ready-made upscalers")
    ap.add_argument("--out", required=True, help="where models/ is written (the repository root)")
    ap.add_argument("--reuse", action="store_true", help="keep model files already in models/; export only new ones")
    args = ap.parse_args()

    cfg = json.loads(Path(args.defaults).read_text())
    root = Path(args.out) / "models"
    keep = set()
    if args.reuse:
        keep = {root / "nire" / f"{u['id']}{ext}" for u in cfg["upscalers"] for ext in (".onnx", ".nire.json")}
        keep |= {root / "rife" / f"{f['id']}{ext}" for f in cfg["framegen"] for ext in (".onnx", ".onnx.json")}
    for sub in ("nire", "rife"):
        (root / sub).mkdir(parents=True, exist_ok=True)
        for old in (root / sub).iterdir():  # a rebuilt pack never keeps files the defaults dropped
            if old not in keep:
                old.unlink()

    entries = [build_upscaler(u, root, args) for u in cfg["upscalers"]]
    entries += [build_framegen(f, root, args) for f in cfg["framegen"]]

    files = {e["file"] for e in entries}
    for kind, rules in cfg["rules"].items():
        for r in rules:
            if r["file"] not in files:
                raise SystemExit(f"rules.{kind}: {r['file']} is not built by this pack")
    # Files no rule points at must say so ("extra": true): optional models that
    # ship in models\ for the user to pick, never chosen automatically.
    extras = {e["file"] for e, src in zip(entries, [*cfg["upscalers"], *cfg["framegen"]]) if src.get("extra")}
    unused = files - {r["file"] for rules in cfg["rules"].values() for r in rules} - extras
    if unused:
        raise SystemExit(f"built but no rule uses them (mark optional ones \"extra\": true): {sorted(unused)}")
    for e, src in zip(entries, [*cfg["upscalers"], *cfg["framegen"]]):
        if src.get("extra"):
            e["extra"] = True
    manifest = {"schema": 1, "_comment": cfg.get("_comment", ""), "rules": cfg["rules"], "models": entries}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    lines = ["# Licences of the bundled models", "",
             "These weight files are not DirectView's code; each keeps the licence listed here.",
             "Why each GPU gets which file: docs/MODELS.md.", ""]
    for e in entries:
        lines.append(f"- `{e['file']}`: {e['name']}{' (extra)' if e.get('extra') else ''}. {e['license']}. "
                     f"By {e['author'] or 'see source'}. Source: {e['source_url']}")
    lines += ["", *cfg.get("license_notes", [])]
    (root / "LICENSES.md").write_text("\n".join(lines) + "\n")
    total = sum(e["bytes"] for e in entries)
    print(f"\npack: {len(entries)} models, {total / 1e6:.1f} MB in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
