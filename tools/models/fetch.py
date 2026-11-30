#!/usr/bin/env python3
"""Download model weights and test footage listed by sources.json / omdb_scan.py.

    python fetch.py --sources sources.json [--candidates candidates.json] --out downloads/

Never fails the whole run because one mirror is down: every item is tried in
turn, and downloads/fetch-report.json says what was fetched, from where, with
which SHA-256, and what failed and why. Checksums published by OpenModelDB are
verified; a mismatch is reported and the file is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (DirectView model fetch)"}
WEIGHT_EXT = (".pth", ".pt", ".safetensors", ".onnx", ".ckpt", ".pkl")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, dest: Path, max_bytes: int) -> None:
    url = re.sub(r"^https://github\.com/([^/]+/[^/]+)/blob/", r"https://github.com/\1/raw/", url)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
        n = 0
        while chunk := r.read(1 << 20):
            n += len(chunk)
            if n > max_bytes:
                raise RuntimeError(f"bigger than {max_bytes >> 20} MB")
            f.write(chunk)
    if dest.stat().st_size == 0:
        raise RuntimeError("empty download")


def gdrive_get(url: str, dest: Path) -> None:
    m = re.search(r"/file/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
    if not m:
        raise RuntimeError("Google Drive folder links are not supported")
    subprocess.run([sys.executable, "-m", "gdown", "--quiet", m.group(1), "-O", str(dest)], check=True, timeout=600)


def fetch_one(urls: list[str], dest: Path, max_bytes: int) -> str:
    errors = []
    for url in urls:
        try:
            if "drive.google.com" in url:
                gdrive_get(url, dest)
            elif any(h in url for h in ("mega.nz", "mediafire.com", "pcloud.link", "pan.baidu.com")):
                raise RuntimeError("host needs a browser")
            else:
                http_get(url, dest, max_bytes)
            return url
        except Exception as e:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url}: {type(e).__name__}: {e}")
            dest.unlink(missing_ok=True)
    raise RuntimeError(" | ".join(errors))


def unpack_zip(path: Path, want_ext: tuple[str, ...], target: Path) -> Path:
    """`path` is a .zip archive (by URL); extract its largest wanted file to `target`."""
    tmp = path.with_name(path.name + ".zip")
    path.rename(tmp)
    with zipfile.ZipFile(tmp) as z:
        names = [n for n in z.namelist() if n.lower().endswith(want_ext)]
        if not names:
            raise RuntimeError("zip has no usable file")
        names.sort(key=lambda n: z.getinfo(n).file_size, reverse=True)
        target = target.with_suffix(Path(names[0]).suffix)
        with z.open(names[0]) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    tmp.unlink()
    return target


def list_frames(index_url: str, depth: int = 0) -> list[str]:
    """Image files in an Apache-style directory index (one level of subfolders)."""
    req = urllib.request.Request(index_url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("utf-8", "replace")
    hrefs = [h for h in re.findall(r'href="([^"?#]+)"', html) if not h.startswith(("/", "..", "http"))]
    files = sorted(index_url + h for h in hrefs if h.lower().endswith((".tif", ".tiff", ".png", ".exr")))
    if files or depth > 0:
        return files
    subdirs = sorted(h for h in hrefs if h.endswith("/"))
    found: list[str] = []
    step = max(1, len(subdirs) // 8)
    for d in subdirs[::step]:
        found += list_frames(index_url + d, depth + 1)
    return sorted(found)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--candidates", help="output of omdb_scan.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-media", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "rife").mkdir(parents=True, exist_ok=True)
    (out / "sr").mkdir(parents=True, exist_ok=True)
    (out / "media").mkdir(parents=True, exist_ok=True)
    src = json.loads(Path(args.sources).read_text())
    report: dict[str, list] = {"ok": [], "failed": []}

    def record(kind, item_id, path, url, license_, extra=None):
        entry = {"kind": kind, "id": item_id, "file": str(path.relative_to(out)), "url": url,
                 "sha256": sha256(path), "bytes": path.stat().st_size, "license": license_}
        entry.update(extra or {})
        report["ok"].append(entry)
        print(f"ok     {kind:<5} {item_id:<48} {entry['bytes'] >> 10:>8} KB  {license_}")

    for r in src.get("rife", []):
        dest = out / "rife" / r["file"]
        try:
            url = fetch_one([r["url"]], dest, 200 << 20)
            record("rife", r["id"], dest, url, r["license"], {"source": r.get("source")})
        except Exception as e:  # noqa: BLE001
            report["failed"].append({"kind": "rife", "id": r["id"], "error": str(e)})
            print(f"FAILED rife  {r['id']}: {e}")

    if args.candidates:
        for c in json.loads(Path(args.candidates).read_text()):
            files = sorted(c["files"], key=lambda f: {"safetensors": 0, "pth": 1, "pt": 2, "ckpt": 3, "onnx": 4}.get(f["type"], 9))
            done = False
            errors = []
            for f in files:
                dest = out / "sr" / f"{c['id']}.{f['type']}"
                try:
                    url = fetch_one(f["urls"], dest, 60 << 20)
                    zipped = url.lower().endswith(".zip")
                    if zipped:
                        dest = unpack_zip(dest, WEIGHT_EXT, dest)
                    got = sha256(dest)
                    if f.get("sha256") and got != f["sha256"] and not zipped:
                        dest.unlink()
                        raise RuntimeError(f"sha256 mismatch: got {got}, OpenModelDB says {f['sha256']}")
                    record("sr", c["id"], dest, url, c["license"],
                           {"architecture": c["architecture"], "tags": c["tags"], "author": c["author"],
                            "page": c["url"], "license_class": c["license_class"]})
                    done = True
                    break
                except Exception as e:  # noqa: BLE001
                    errors.append(str(e))
            if not done:
                report["failed"].append({"kind": "sr", "id": c["id"], "error": " || ".join(errors)})
                print(f"FAILED sr    {c['id']}: {' || '.join(errors)[:300]}")

    if not args.skip_media:
        for m in src.get("media", []):
            dest = out / "media" / m["file"]
            try:
                url = fetch_one(m["urls"], dest, 4 << 30)
                if url.lower().endswith(".zip"):
                    dest = unpack_zip(dest, (".mp4", ".mkv", ".mov"), dest)
                record("media", m["id"], dest, url, m["license"])
            except Exception as e:  # noqa: BLE001
                report["failed"].append({"kind": "media", "id": m["id"], "error": str(e)})
                print(f"FAILED media {m['id']}: {e}")

    if not args.skip_media:
        for fr in src.get("frames", []):
            dest_dir = out / "media" / fr["id"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            try:
                names = list_frames(fr["index"])
                if not names:
                    raise RuntimeError("no frame files in the index")
                step = len(names) / fr["count"]
                picks = [names[int(step * (i + 0.5))] for i in range(fr["count"])]
                print(f"       {fr['id']}: {len(names)} frames listed, fetching {len(picks)}")
                for url in picks:
                    http_get(url, dest_dir / url.rsplit("/", 1)[1], 400 << 20)
                report["ok"].append({"kind": "frames", "id": fr["id"], "file": str(dest_dir.relative_to(out)),
                                     "url": fr["index"], "count": len(picks), "license": fr["license"]})
                print(f"ok     frames {fr['id']:<47} {len(picks)} frames  {fr['license']}")
            except Exception as e:  # noqa: BLE001
                report["failed"].append({"kind": "frames", "id": fr["id"], "error": str(e)})
                print(f"FAILED frames {fr['id']}: {e}")

    for x in src.get("extras", []):
        dest = out / "extras" / x["file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            url = fetch_one([x["url"]], dest, 400 << 20)
            record("extra", x["id"], dest, url, x["license"])
        except Exception as e:  # noqa: BLE001
            report["failed"].append({"kind": "extra", "id": x["id"], "error": str(e)})
            print(f"FAILED extra {x['id']}: {e}")

    (out / "fetch-report.json").write_text(json.dumps(report, indent=2))
    print(f"\n{len(report['ok'])} fetched, {len(report['failed'])} failed. Report: {out / 'fetch-report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
