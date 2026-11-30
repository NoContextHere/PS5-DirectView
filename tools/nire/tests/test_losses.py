import pytest
import torch

from nire.losses import NireLoss, charbonnier, edge_loss, ssim


def test_identical_images():
    x = torch.rand(2, 3, 48, 48)
    assert abs(float(ssim(x, x)) - 1.0) < 1e-5
    assert float(charbonnier(x, x)) < 2e-3
    assert float(edge_loss(x, x)) < 2e-3


def test_loss_orders_degradation():
    x = torch.rand(1, 3, 64, 64)
    small = (x + 0.02 * torch.randn_like(x)).clamp(0, 1)
    big = (x + 0.2 * torch.randn_like(x)).clamp(0, 1)
    crit = NireLoss()
    assert crit(small, x)[0] < crit(big, x)[0]


def test_temporal_requires_t1():
    with pytest.raises(ValueError):
        NireLoss(temporal_weight=0.1)
