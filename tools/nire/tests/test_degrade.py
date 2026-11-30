import random

import torch

from nire.degrade import DegradeConfig, chroma_420, degrade, rgb_to_ycbcr, ycbcr_to_rgb


def test_shape_range_quantised_deterministic():
    hr = torch.rand(3, 96, 96)
    cfg = DegradeConfig(jpeg_prob=0.5)
    a = degrade(hr, (64, 64), cfg, random.Random(7))
    b = degrade(hr, (64, 64), cfg, random.Random(7))
    assert a.shape == (3, 64, 64)
    assert torch.equal(a, b)
    assert a.min() >= 0 and a.max() <= 1
    assert torch.allclose(a * 255, (a * 255).round(), atol=1e-4)


def test_ycbcr_round_trip():
    x = torch.rand(3, 8, 8)
    assert torch.allclose(ycbcr_to_rgb(rgb_to_ycbcr(x)), x, atol=1e-5)


def test_chroma_keeps_grey():
    g = torch.rand(1, 16, 16).repeat(3, 1, 1)
    assert torch.allclose(chroma_420(g), g, atol=1e-5)
