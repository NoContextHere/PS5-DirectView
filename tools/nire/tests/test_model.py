import pytest
import torch
from torch.nn import functional as F

from nire.model import PRESETS, SCALES, ModelConfig, NireSR1, estimate_cost


@pytest.mark.parametrize("scale,inp,out", [("1.5", (144, 256), (216, 384)), ("2", (108, 192), (216, 384)),
                                           ("3", (72, 128), (216, 384))])
def test_output_shape(scale, inp, out):
    m = NireSR1(ModelConfig.from_names("tiny", scale))
    y = m(torch.rand(1, 3, *inp))
    assert y.shape == (1, 3, *out)


def test_untrained_is_exactly_bilinear():
    """Zero-initialised tail: an untrained model cannot pass for a trained one."""
    m = NireSR1(ModelConfig.from_names("small", "1.5")).eval()
    x = torch.rand(1, 3, 64, 96)
    ref = F.interpolate(x, size=(96, 144), mode="bilinear", align_corners=False)
    assert torch.equal(m(x), ref)


def test_rejects_bad_input_size():
    with pytest.raises(ValueError):
        ModelConfig.from_names("small", "1.5").output_size(2561, 1440)


def test_cost_estimates_scale_with_preset():
    costs = [estimate_cost(ModelConfig.from_names(p, "1.5"), 2560, 1440)["gflops"] for p in PRESETS]
    assert costs == sorted(costs)
    assert set(SCALES) >= {"1.5", "2"}
