"""Dataset quality control. Run through check_dataset.py before every training run.

Checks: unreadable/corrupt files, wrong or mixed dimensions, non-8-bit / non-RGB
modes, HDR signalling (PNG cICP PQ/HLG, 16-bit), non-sRGB ICC profiles, limited
range (16-235) frames, likely HDR->SDR tone-mapping clipping, exact and near
duplicates, misaligned LR/HR pairs, and train/validation leakage.

Several checks are heuristics; they are reported as warnings with the reason,
never silently "fixed".
"""

from __future__ import annotations

import hashlib
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .data import Frame


@dataclass
class Issue:
    level: str  # "error" | "warning"
    check: str
    path: str
    detail: str


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)
    frames: int = 0
    sessions: int = 0

    def add(self, level, check, path, detail):
        self.issues.append(Issue(level, check, str(path), detail))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]


# ----------------------------------------------------------------- PNG metadata

_CICP_TRANSFER = {1: "BT.709", 13: "sRGB", 16: "PQ (HDR10)", 18: "HLG"}


def png_chunks(path: Path, limit: int = 64) -> dict[str, bytes]:
    """Reads ancillary chunks before the image data (no full decode)."""
    out: dict[str, bytes] = {}
    with open(path, "rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return out
        for _ in range(limit):
            head = f.read(8)
            if len(head) < 8:
                break
            length, ctype = struct.unpack(">I4s", head)
            name = ctype.decode("latin-1")
            if name == "IDAT" or name == "IEND":
                break
            data = f.read(length) if length < 1 << 20 else b""
            if length >= 1 << 20:
                f.seek(length, 1)
            f.read(4)  # crc
            out[name] = data
    return out


def hdr_signalling(path: Path) -> str | None:
    if path.suffix.lower() != ".png":
        return None
    chunks = png_chunks(path)
    cicp = chunks.get("cICP")
    if cicp and len(cicp) >= 2:
        transfer = cicp[1]
        if transfer in (16, 18):
            return f"cICP transfer = {_CICP_TRANSFER[transfer]}"
    return None


# ----------------------------------------------------------------- image stats

def dhash(gray: np.ndarray, size: int = 16) -> int:
    """Difference hash on a downsampled luma image; robust to tiny noise."""
    im = Image.fromarray(gray).resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.uint8)


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Sub-pixel-ish translation between two grey images (phase correlation + parabola fit)."""
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-9
    c = np.real(np.fft.ifft2(r))
    py, px = np.unravel_index(np.argmax(c), c.shape)

    def refine(cm, cp, c0):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d

    h, w = c.shape
    dy = py + refine(c[(py - 1) % h, px], c[(py + 1) % h, px], c[py, px])
    dx = px + refine(c[py, (px - 1) % w], c[py, (px + 1) % w], c[py, px])
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dx), float(dy)


# ----------------------------------------------------------------- main check

@dataclass
class QcConfig:
    expected_hr: tuple[int, int] | None = (3840, 2160)
    scale_multiple: int = 3            # HR dims must be a multiple of the model's shuffle factor
    near_duplicate_bits: int = 4       # dHash (256 bits) distance considered "same image"
    limited_range_lo: int = 12         # luma 0.1 percentile >= this ...
    limited_range_hi: int = 240        # ... and 99.9 percentile <= this => looks limited range
    clip_fraction: float = 0.08        # share of pixels at 255 that suggests tone-map clipping
    max_pair_shift: float = 0.5        # px (LR scale) for paired data
    sample_stride: int = 1             # check every Nth frame for the expensive pixel checks


def check_frames(
    sessions: dict[str, list[Frame]],
    train: list[str],
    val: list[str],
    cfg: QcConfig,
    progress=None,
) -> Report:
    rep = Report(sessions=len(sessions))
    sizes: dict[tuple[int, int], int] = defaultdict(int)
    hashes: dict[str, list[tuple[int, str]]] = defaultdict(list)  # session -> (hash, path)
    sha: dict[str, str] = {}
    split_of = {s: "train" for s in train} | {s: "val" for s in val}

    overlap = set(train) & set(val)
    for s in sorted(overlap):
        rep.add("error", "leakage", s, "session is in both train and validation")

    all_frames = [f for s in sorted(sessions) for f in sessions[s]]
    for idx, f in enumerate(all_frames):
        rep.frames += 1
        if progress and idx % 100 == 0:
            progress(idx, len(all_frames))
        p = f.hr
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                mode, size, info = im.mode, im.size, dict(im.info)
                im.load()
                arr = np.asarray(im.convert("RGB")) if mode in ("RGB", "RGBA") else None
        except Exception as e:  # noqa: BLE001 - any decoder failure means a bad file
            rep.add("error", "corrupt", p, f"cannot decode: {e}")
            continue

        digest = hashlib.sha1(p.read_bytes()).hexdigest()
        if digest in sha:
            rep.add("warning", "duplicate", p, f"byte-identical to {sha[digest]}")
        else:
            sha[digest] = str(p)

        sizes[size] += 1
        w, h = size
        if cfg.expected_hr and size != tuple(cfg.expected_hr):
            rep.add("error", "dimensions", p, f"{w}x{h}, expected {cfg.expected_hr[0]}x{cfg.expected_hr[1]}")
        if w % cfg.scale_multiple or h % cfg.scale_multiple:
            rep.add("error", "dimensions", p, f"{w}x{h} is not a multiple of {cfg.scale_multiple}")

        if mode not in ("RGB", "RGBA"):
            hint = " (16-bit: likely an HDR or linear export)" if "16" in mode or mode in ("I", "F") else ""
            rep.add("error", "colour_format", p, f"mode {mode}, expected 8-bit RGB{hint}")
            continue
        hdr = hdr_signalling(p)
        if hdr:
            rep.add("error", "hdr", p, f"HDR frame ({hdr}); NIRE-SR1 is trained and run on SDR only")
        icc = info.get("icc_profile")
        if icc and b"sRGB" not in icc[:512] and b"sRGB" not in icc:
            rep.add("warning", "colour_space", p, "embedded ICC profile is not sRGB; check the capture export")

        if idx % max(1, cfg.sample_stride) == 0 and arr is not None:
            y = luma(arr)
            lo, hi = np.percentile(y, [0.1, 99.9])
            if lo >= cfg.limited_range_lo and hi <= cfg.limited_range_hi and y.std() > 8:
                rep.add(
                    "warning",
                    "range",
                    p,
                    f"luma spans {lo:.0f}-{hi:.0f}; looks like limited range (16-235) saved as full range",
                )
            clipped = float((arr.max(axis=2) >= 254).mean())
            if clipped > cfg.clip_fraction:
                rep.add(
                    "warning",
                    "hdr_to_sdr",
                    p,
                    f"{clipped:.0%} of pixels are clipped white; possible HDR->SDR tone-mapping by the "
                    "console or card (turn HDR off on the PS5 for SDR captures) - heuristic",
                )
            hashes[f.session].append((dhash(y), str(p)))

        if f.lr is not None:
            _check_pair(f, arr, cfg, rep)

    if len(sizes) > 1:
        rep.add("warning", "dimensions", "(dataset)", f"mixed frame sizes: {dict(sizes)}")

    # Near duplicates inside a session (static menus, pauses) and across the split (leakage).
    for s, hs in hashes.items():
        for (h1, p1), (h2, p2) in zip(hs, hs[1:]):
            if hamming(h1, h2) <= cfg.near_duplicate_bits:
                rep.add("warning", "duplicate", p2, f"near-identical to previous frame {Path(p1).name}")
    train_items = [(h, p) for s, hs in hashes.items() if split_of.get(s) == "train" for h, p in hs]
    if train_items:
        popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
        train_bits = np.stack([np.frombuffer(h.to_bytes(32, "big"), dtype=np.uint8) for h, _ in train_items])
        for s, hs in hashes.items():
            if split_of.get(s) != "val":
                continue
            for h, p in hs:
                q = np.frombuffer(h.to_bytes(32, "big"), dtype=np.uint8)
                dist = popcount[np.bitwise_xor(train_bits, q)].sum(axis=1)
                j = int(np.argmin(dist))
                if dist[j] <= cfg.near_duplicate_bits:
                    rep.add("error", "leakage", p, f"validation frame nearly identical to training frame {train_items[j][1]}")
    return rep


def _check_pair(f: Frame, hr_arr: np.ndarray | None, cfg: QcConfig, rep: Report) -> None:
    if f.lr is None or hr_arr is None:
        return
    try:
        with Image.open(f.lr) as im:
            lr = np.asarray(im.convert("RGB"))
    except Exception as e:  # noqa: BLE001
        rep.add("error", "corrupt", f.lr, f"cannot decode: {e}")
        return
    (hh, hw), (lh, lw) = hr_arr.shape[:2], lr.shape[:2]
    if abs(hw / lw - hh / lh) > 1e-3:
        rep.add("error", "pair_size", f.lr, f"aspect mismatch: HR {hw}x{hh} vs LR {lw}x{lh}")
        return
    down = np.asarray(Image.fromarray(hr_arr).resize((lw, lh), Image.BICUBIC))
    dx, dy = phase_shift(luma(down), luma(lr))
    if max(abs(dx), abs(dy)) > cfg.max_pair_shift:
        rep.add("error", "misaligned", f.lr, f"LR is shifted by ({dx:+.2f}, {dy:+.2f}) px against HR")
