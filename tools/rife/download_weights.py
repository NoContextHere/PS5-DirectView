"""Download the RIFE v4.26 weights (flownet_v4.26.pkl).

    python download_weights.py [--out models]

Source: the vs-rife release mirror of the official Practical-RIFE v4.26
weights (MIT). The official upstream link is Google Drive, listed in the
Practical-RIFE README ("4.26 - 2024.09.21"); if you download from there
instead, extract flownet.pkl from the zip and rename it flownet_v4.26.pkl.

The SHA-256 of the file is printed and saved next to it. export_onnx.py
records it in the ONNX sidecar, so the exact weights behind an engine are
traceable. (No hash is pinned here yet: it has not been verified from this
repository's build environment. Pin it after the first verified download.)
"""

import argparse
import hashlib
import os
import sys
import urllib.request

URL = "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.26.pkl"
PINNED_SHA256 = None  # fill in after the first verified download


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="models")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, "flownet_v4.26.pkl")
    print(f"Downloading {URL}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(URL, tmp)
    h = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
    if PINNED_SHA256 and h != PINNED_SHA256:
        os.remove(tmp)
        sys.exit(f"SHA-256 mismatch: got {h}, expected {PINNED_SHA256}")
    os.replace(tmp, dest)
    with open(dest + ".sha256", "w") as f:
        f.write(f"{h}  flownet_v4.26.pkl\n")
    print(f"Saved {dest} ({os.path.getsize(dest)} bytes)\nSHA-256 {h}")


if __name__ == "__main__":
    main()
