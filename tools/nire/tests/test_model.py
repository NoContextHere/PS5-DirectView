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


def _randomise(model):
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    return model


@pytest.mark.parametrize("scale", ["1.5", "2"])
def test_rep_blocks_fold_into_plain_convs(scale):
    """Training-time 3x3 + 1x1 + identity branches fold into one 3x3 conv with the same output."""
    from nire.model import deploy_model

    cfg = ModelConfig.from_names("tiny", scale)
    cfg.rep = True
    rep = _randomise(NireSR1(cfg)).eval()
    plain = deploy_model(rep)
    assert not plain.config.rep and plain is not rep
    assert not any(type(m).__name__ == "RepConv3x3" for m in plain.modules())
    x = torch.rand(1, 3, 48, 64)
    torch.testing.assert_close(plain(x), rep(x), atol=1e-5, rtol=1e-5)
    # The folded network has exactly the plain architecture (same parameter count, same cost).
    reference = NireSR1(ModelConfig.from_names("tiny", scale))
    assert sum(p.numel() for p in plain.parameters()) == sum(p.numel() for p in reference.parameters())


def test_untrained_rep_model_is_still_exactly_bilinear():
    cfg = ModelConfig.from_names("small", "1.5")
    cfg.rep = True
    m = NireSR1(cfg).eval()
    x = torch.rand(1, 3, 64, 96)
    ref = F.interpolate(x, size=(96, 144), mode="bilinear", align_corners=False)
    assert torch.equal(m(x), ref)


def test_deploy_leaves_plain_models_alone():
    from nire.model import deploy_model

    m = NireSR1(ModelConfig.from_names("tiny", "1.5"))
    assert deploy_model(m) is m


def test_config_round_trip_keeps_rep():
    cfg = ModelConfig.from_dict({"preset": "tiny", "scale": "2", "rep": True})
    assert cfg.rep and ModelConfig.from_dict(cfg.to_dict()) == cfg
    assert not ModelConfig.from_dict({"channels": 16, "blocks": 2, "unshuffle": 2, "shuffle": 3}).rep  # old checkpoints
