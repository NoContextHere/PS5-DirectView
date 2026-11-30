"""Download RIFE 4.x weights (flownet_v<version>.pkl).

    python download_weights.py [--model 4.26] [--out models]

--model: any version in ifnet.ARCHS (4.6, 4.13 to 4.26 and their lite /
heavy versions), or "all". Source: the vs-rife release mirror of the official Practical-RIFE
weights (MIT). The official upstream links are Google Drive, listed in the
Practical-RIFE README; if you download from there instead, extract
flownet.pkl from the zip and rename it to the file name printed here.

The SHA-256 of each file is printed and saved next to it. export_onnx.py
records it in the ONNX sidecar, so the exact weights behind an engine are
traceable. No hash is pinned here yet: the files have not been downloaded
from this repository's build environment. Pin them in PINNED_SHA256 after the
first verified download.
"""

import argparse
import hashlib
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ifnet import ARCHS, canonical_version, weights_name  # noqa: E402

MIRROR = "https://github.com/HolyWu/vs-rife/releases/download/model/"
PINNED_SHA256 = {}  # weights_name -> sha256, fill in after a verified download


def download(version, out):
    name = weights_name(version)
    dest = os.path.join(out, name)
    url = MIRROR + name
    print(f"Downloading {url}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    with open(tmp, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    pinned = PINNED_SHA256.get(name)
    if pinned and h != pinned:
        os.remove(tmp)
        sys.exit(f"SHA-256 mismatch for {name}: got {h}, expected {pinned}")
    os.replace(tmp, dest)
    with open(dest + ".sha256", "w") as f:
        f.write(f"{h}  {name}\n")
    print(f"Saved {dest} ({os.path.getsize(dest)} bytes)\nSHA-256 {h}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="4.26", help=f"{', '.join(ARCHS)} or all (default 4.26)")
    p.add_argument("--out", default="models")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    versions = list(ARCHS) if a.model == "all" else [canonical_version(a.model)]
    for v in versions:
        download(v, a.out)


if __name__ == "__main__":
    main()
