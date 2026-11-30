import itertools

import pytest
import torch

from nire.model import ModelConfig, NireSR1
from nire.tiling import plan_tiles, tiled_forward


@pytest.mark.parametrize("w,h,tile,margin,align", [
    (2560, 1440, 512, 20, 2), (1920, 1080, 384, 24, 2), (640, 360, 128, 16, 2), (100, 60, 64, 8, 1),
    (256, 144, 512, 20, 2),
])
def test_plan_covers_every_pixel_once(w, h, tile, margin, align):
    cover = torch.zeros(h, w, dtype=torch.int32)
    for t in plan_tiles(w, h, tile, margin, align):
        assert t.src_w == min(tile, w) and t.src_h == min(tile, h)
        assert 0 <= t.src_x and t.src_x + t.src_w <= w and 0 <= t.src_y and t.src_y + t.src_h <= h
        assert t.src_x % align == 0 and t.src_y % align == 0
        x0, y0 = t.src_x + t.keep_x, t.src_y + t.keep_y
        # kept pixels are >= margin from every tile edge that is not an image edge
        if t.src_x > 0:
            assert t.keep_x >= margin
        if t.src_y > 0:
            assert t.keep_y >= margin
        if t.src_x + t.src_w < w:
            assert t.src_w - (t.keep_x + t.keep_w) >= margin
        if t.src_y + t.src_h < h:
            assert t.src_h - (t.keep_y + t.keep_h) >= margin
        cover[y0:y0 + t.keep_h, x0:x0 + t.keep_w] += 1
    assert torch.all(cover == 1)


@pytest.mark.parametrize("scale,tile", [("1.5", 64), ("2", 96), ("1.5", 128)])
def test_tiled_equals_full_frame(scale, tile):
    torch.manual_seed(0)
    cfg = ModelConfig.from_names("tiny", scale)
    m = NireSR1(cfg).eval()
    for p in m.parameters():  # non-trivial weights so the residual path matters
        torch.nn.init.normal_(p, std=0.2)
    m = m.double()  # float64 so only real seams, not rounding, can fail the check
    x = torch.rand(1, 3, 120, 200, dtype=torch.float64)
    with torch.no_grad():
        full = m(x)
        tiled = tiled_forward(m, x, tile, cfg.receptive_radius(), cfg.unshuffle, cfg.shuffle)
    assert (full - tiled).abs().max().item() < 1e-9


def test_too_small_tile_rejected():
    with pytest.raises(ValueError):
        plan_tiles(1000, 1000, 40, 20, 2)
