"""Procedural 'game-like' frames for tests: hard edges, thin lines, gradients, text-like glyphs."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def frame(w: int, h: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([
        128 + 100 * np.sin(xx / rng.uniform(20, 60) + rng.random() * 6),
        128 + 100 * np.sin(yy / rng.uniform(20, 60) + rng.random() * 6),
        128 + 100 * np.sin((xx + yy) / rng.uniform(30, 80)),
    ], axis=-1).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x0, y0 = rng.randrange(w), rng.randrange(h)
        x1, y1 = x0 + rng.randrange(4, w // 3), y0 + rng.randrange(4, h // 3)
        col = tuple(rng.randrange(256) for _ in range(3))
        kind = rng.random()
        if kind < 0.4:
            d.rectangle([x0, y0, x1, y1], fill=col)
        elif kind < 0.8:
            d.line([x0, y0, x1, y1], fill=col, width=rng.choice([1, 1, 2, 3]))
        else:
            d.text((x0, y0), "HP 100 AMMO 30/120", fill=col)
    return im


def make_dataset(root: Path, game: str = "testgame", sessions: int = 3, frames: int = 4,
                 size: tuple[int, int] = (384, 216)) -> Path:
    for s in range(sessions):
        folder = root / game / f"session_{s}"
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(frames):
            frame(*size, seed=s * 1000 + i).save(folder / f"{i:06d}.png")
    return root
