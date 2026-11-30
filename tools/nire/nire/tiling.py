"""Overlap-crop tiling, identical to src/experimental/nire/NireTiling.h.

Every tile has the same input size (TensorRT engines prefer fixed shapes).
Tiles near the right/bottom edge are shifted inward instead of shrunk. Each
output pixel is taken from a tile in which it is at least `margin` input pixels
away from any tile edge that is not also an image edge, so when
margin >= model receptive radius, tiled output == full-frame output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Tile:
    # Input window, in input pixels.
    src_x: int
    src_y: int
    src_w: int
    src_h: int
    # Part of this tile's *input* window whose output is kept.
    keep_x: int
    keep_y: int
    keep_w: int
    keep_h: int


def _axis(length: int, tile: int, margin: int, align: int) -> list[tuple[int, int, int]]:
    """Returns (window_start, keep_start, keep_end) along one axis, in input pixels."""
    if tile >= length:
        return [(0, 0, length)]
    step = tile - 2 * margin - (align - 1)
    step -= step % align
    if step <= 0:
        raise ValueError(f"tile size {tile} is too small for an overlap of {margin} px")
    out = []
    for keep_start in range(0, length, step):
        keep_end = min(length, keep_start + step)
        win = max(0, min(keep_start - margin, length - tile))
        win -= win % align
        out.append((win, keep_start, keep_end))
    return out


def plan_tiles(width: int, height: int, tile: int, margin: int, align: int = 1) -> list[Tile]:
    """align: tile origins and sizes are multiples of this (the model's unshuffle factor)."""
    if width % align or height % align or tile % align:
        raise ValueError("width, height and tile must be multiples of align")
    tiles = []
    for wy, ky0, ky1 in _axis(height, tile, margin, align):
        for wx, kx0, kx1 in _axis(width, tile, margin, align):
            tiles.append(
                Tile(wx, wy, min(tile, width), min(tile, height), kx0 - wx, ky0 - wy, kx1 - kx0, ky1 - ky0)
            )
    return tiles


@torch.no_grad()
def tiled_forward(model, x: torch.Tensor, tile: int, margin: int, unshuffle: int, shuffle: int) -> torch.Tensor:
    n, c, h, w = x.shape
    out = x.new_zeros((n, 3, h * shuffle // unshuffle, w * shuffle // unshuffle))
    for t in plan_tiles(w, h, tile, margin, unshuffle):
        y = model(x[:, :, t.src_y : t.src_y + t.src_h, t.src_x : t.src_x + t.src_w])

        def o(v):
            return v * shuffle // unshuffle

        dy, dx = o(t.src_y + t.keep_y), o(t.src_x + t.keep_x)
        out[:, :, dy : dy + o(t.keep_h), dx : dx + o(t.keep_w)] = y[
            :, :, o(t.keep_y) : o(t.keep_y + t.keep_h), o(t.keep_x) : o(t.keep_x + t.keep_w)
        ]
    return out
