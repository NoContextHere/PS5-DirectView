"""Datasets for NIRE training.

Layout (one folder per capture session, so splits never share a session):

    dataset/
      <game>/
        <session>/          e.g. 2026-11-29_city_night
          000001.png        4K captures (the target)
          ...

Optional paired layout for sources where both resolutions really exist
(e.g. a PC game rendered twice): <session>/hr/*.png and <session>/lr/*.png with
matching file names. Then the real LR frame is used instead of `degrade()`.

Validation uses whole held-out sessions, never frames from a training session,
so the score measures generalisation to unseen footage.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .degrade import DegradeConfig, degrade

IMAGE_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class Frame:
    hr: Path
    lr: Path | None
    session: str  # "<game>/<session>"


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def scan_sessions(root: str | Path, game: str | None = None) -> dict[str, list[Frame]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {root}")
    sessions: dict[str, list[Frame]] = {}
    games = [root / game] if game else sorted(p for p in root.iterdir() if p.is_dir())
    for g in games:
        if not g.is_dir():
            raise FileNotFoundError(f"game folder not found: {g}")
        for s in sorted(p for p in g.iterdir() if p.is_dir()):
            key = f"{g.name}/{s.name}"
            if (s / "hr").is_dir() and (s / "lr").is_dir():
                lr_by_name = {p.name: p for p in _images(s / "lr")}
                frames = [Frame(p, lr_by_name.get(p.name), key) for p in _images(s / "hr")]
            else:
                frames = [Frame(p, None, key) for p in _images(s)]
            if frames:
                sessions[key] = frames
    if not sessions:
        raise FileNotFoundError(f"no capture sessions with images under {root}")
    return sessions


def split_sessions(
    sessions: dict[str, list[Frame]], val_sessions: list[str] | None = None, val_fraction: float = 0.15
) -> tuple[list[str], list[str]]:
    """Split by whole session. Explicit `val_sessions` win; otherwise a stable hash picks them."""
    names = sorted(sessions)
    if val_sessions:
        missing = [v for v in val_sessions if v not in sessions]
        if missing:
            raise ValueError(f"validation sessions not found: {missing}")
        val = sorted(val_sessions)
    else:
        if len(names) < 2:
            raise ValueError(
                "need at least 2 capture sessions so validation footage is unseen; "
                "record another session or list val_sessions explicitly"
            )
        ranked = sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())
        val = sorted(ranked[: max(1, round(len(names) * val_fraction))])
    train = [n for n in names if n not in val]
    if not train:
        raise ValueError("every session is in validation; nothing left to train on")
    return train, val


def load_rgb(path: Path) -> torch.Tensor:
    """3 x H x W float32 in [0, 1]. Refuses 16-bit and non-RGB images (see qc.py)."""
    with Image.open(path) as im:
        if im.mode not in ("RGB", "RGBA"):
            raise ValueError(f"{path}: image mode {im.mode} is not 8-bit RGB; run check_dataset.py")
        arr = np.array(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255)


class PatchDataset(Dataset):
    """Random HR patches with synthetic (or real, if paired) LR inputs.

    Each item decodes one frame and returns `patches_per_frame` crops, because
    decoding a 4K PNG costs far more than cropping it.
    """

    def __init__(
        self,
        frames: list[Frame],
        lr_patch: int,
        unshuffle: int,
        shuffle: int,
        degrade_cfg: DegradeConfig,
        patches_per_frame: int = 8,
        flips: bool = True,
        seed: int = 0,
        length: int | None = None,
    ):
        if lr_patch % unshuffle:
            raise ValueError(f"lr_patch {lr_patch} must be a multiple of {unshuffle}")
        self.frames = frames
        self.lr_patch, self.u, self.s = lr_patch, unshuffle, shuffle
        self.hr_patch = lr_patch * shuffle // unshuffle
        self.cfg = degrade_cfg
        self.k = patches_per_frame
        self.flips = flips
        self.seed = seed
        self.length = length or len(frames)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = random.Random((self.seed, index, torch.initial_seed()).__hash__())
        frame = self.frames[rng.randrange(len(self.frames))]
        hr = load_rgb(frame.hr)
        lr_full = load_rgb(frame.lr) if frame.lr else None
        H, W = hr.shape[-2:]
        # Crop on a grid where an LR pixel boundary is also an HR pixel boundary.
        gx = W * self.u // self.s // self.u  # LR grid cells across (in units of `u` LR pixels)
        gy = H * self.u // self.s // self.u
        cells = self.lr_patch // self.u
        if gx < cells or gy < cells:
            raise ValueError(f"{frame.hr}: frame {W}x{H} is smaller than the training patch")
        lrs, hrs = [], []
        for _ in range(self.k):
            cx, cy = rng.randrange(gx - cells + 1), rng.randrange(gy - cells + 1)
            hx, hy = cx * self.s, cy * self.s
            hp = hr[:, hy : hy + self.hr_patch, hx : hx + self.hr_patch]
            if lr_full is not None:
                lx, ly = cx * self.u, cy * self.u
                lp = lr_full[:, ly : ly + self.lr_patch, lx : lx + self.lr_patch]
            else:
                lp = degrade(hp, (self.lr_patch, self.lr_patch), self.cfg, rng)
            if self.flips and rng.random() < 0.5:
                hp, lp = hp.flip(-1), lp.flip(-1)
            lrs.append(lp)
            hrs.append(hp)
        return torch.stack(lrs), torch.stack(hrs)


def collate_patches(batch):
    lrs, hrs = zip(*batch)
    return torch.cat(lrs), torch.cat(hrs)


class FrameDataset(Dataset):
    """Whole frames for validation/evaluation, with deterministic degradation per frame."""

    def __init__(self, frames: list[Frame], unshuffle: int, shuffle: int, degrade_cfg: DegradeConfig,
                 max_frames: int | None = None, crop: int | None = None):
        step = max(1, len(frames) // max_frames) if max_frames else 1
        self.frames = frames[::step][: max_frames or None]
        self.u, self.s, self.cfg, self.crop = unshuffle, shuffle, degrade_cfg, crop

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        f = self.frames[i]
        hr = load_rgb(f.hr)
        H, W = hr.shape[-2:]
        m = self.s  # keep HR dims a multiple of `shuffle` so LR = HR * u / s is exact
        if self.crop:  # centre crop (in LR pixels) to bound memory
            cw = min(self.crop * self.s // self.u, W) // m * m
            ch = min(self.crop * self.s // self.u, H) // m * m
            x0 = (W - cw) // 2 // m * m
            y0 = (H - ch) // 2 // m * m
            hr = hr[:, y0 : y0 + ch, x0 : x0 + cw]
        else:
            hr = hr[:, : H // m * m, : W // m * m]
        H, W = hr.shape[-2:]
        lr_size = (H * self.u // self.s, W * self.u // self.s)
        if lr_size[0] % self.u or lr_size[1] % self.u:
            raise ValueError(f"{f.hr}: frame size does not divide cleanly for this scale")
        if f.lr:
            lr = load_rgb(f.lr)[:, : lr_size[0], : lr_size[1]]
        else:
            rng = random.Random(f"{f.session}/{f.hr.name}")
            lr = degrade(hr, lr_size, self.cfg, rng)
        return lr, hr, f"{f.session}/{f.hr.name}"
