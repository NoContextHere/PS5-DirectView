"""Toolchain self-test (no real weights needed): python test_export.py [--quick]

Uses UNTRAINED weights only to prove that export, checkpoint loading and the
ONNX graph agree with PyTorch for every supported RIFE version, and that one
exported file runs at several sizes. Says nothing about interpolation quality.
"""

import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_onnx  # noqa: E402
import validate_onnx  # noqa: E402
from ifnet import ARCHS, IFNet, RifeInterpolator, canonical_version, load_ifnet, model_id, pad_multiple, \
    weights_name, _grid_like  # noqa: E402


def test_names():
    for spelling in ("4.25.lite", "v4.25-lite", "rife-v4.25-lite", "4.25_lite", "4.25-LITE"):
        assert canonical_version(spelling) == "4.25-lite", spelling
    assert model_id("4.26.heavy") == "rife-v4.26-heavy"
    assert weights_name("4.25-lite") == "flownet_v4.25.lite.pkl"
    assert canonical_version("rife-v4.6") == "4.6" and canonical_version("4.17.lite") == "4.17-lite"
    try:
        canonical_version("4.12")  # older layout with a different encoder: not exported
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported version accepted")


def test_checkpoint_roundtrip(tmp):
    paths = {}
    for v in ARCHS:
        torch.manual_seed(3)
        net = IFNet(v)
        # Upstream checkpoints were saved from DataParallel ("module." prefix).
        path = os.path.join(tmp, weights_name(v))
        torch.save({"module." + k: t for k, t in net.state_dict().items()}, path)
        loaded = load_ifnet(path, v)
        for k, t in net.state_dict().items():
            assert torch.equal(t, loaded.state_dict()[k]), (v, k)
        paths[v] = path
    # Wrong version: refused, and the message names the version that fits.
    try:
        load_ifnet(paths["4.26-heavy"], "4.26")
    except RuntimeError as e:
        assert "4.26-heavy" in str(e), e
    else:
        raise AssertionError("4.26-heavy weights accepted as 4.26")
    bad = os.path.join(tmp, "wrong.pkl")
    torch.save({"module.block0.conv0.0.0.weight": torch.zeros(1)}, bad)
    try:
        load_ifnet(bad, "4.26")
    except RuntimeError as e:
        assert "does not match any supported" in str(e), e
    else:
        raise AssertionError("mismatched checkpoint was accepted")
    return paths


def test_padding_rules():
    assert pad_multiple("4.26", 1.0) == 64 and pad_multiple("4.26", 0.5) == 128
    assert pad_multiple("4.25-lite", 1.0) == 128 and pad_multiple("4.25-lite", 0.5) == 256
    assert pad_multiple("4.22", 1.0) == 32
    # 1440 rows -> 1472 at 64, 1536 at 128
    assert validate_onnx.padded(1440, 64) == 1472 and validate_onnx.padded(1440, 128) == 1536


def test_grid_matches_linspace():
    for h, w in ((64, 96), (1472, 2560)):
        grid, dx, dy = _grid_like(torch.zeros(1, 1, h, w))
        hor = torch.linspace(-1, 1, w).view(1, 1, 1, w).expand(-1, -1, h, -1)
        ver = torch.linspace(-1, 1, h).view(1, 1, h, 1).expand(-1, -1, -1, w)
        assert (grid - torch.cat([hor, ver], 1)).abs().max() < 1e-6
        assert dx.item() == (w - 1) / 2 and dy.item() == (h - 1) / 2


def test_timestep_input():
    torch.manual_seed(0)
    net = IFNet("4.26").eval()
    x0, x1 = torch.rand(1, 3, 128, 192), torch.rand(1, 3, 128, 192)
    with torch.no_grad():
        a = RifeInterpolator(net)(x0, x1, torch.full((1, 1, 1, 1), 0.25))
        b = RifeInterpolator(net, timestep_input=False, timestep=0.25)(x0, x1)
        c = RifeInterpolator(net)(x0, x1, torch.full((1, 1, 1, 1), 0.75))
    assert torch.equal(a, b), "timestep input and baked timestep must agree"
    assert not torch.equal(a, c), "timestep must change the output"


def main():
    quick = "--quick" in sys.argv
    test_names()
    test_padding_rules()
    test_grid_matches_linspace()
    test_timestep_input()
    with tempfile.TemporaryDirectory() as tmp:
        ckpts = test_checkpoint_roundtrip(tmp)
        cases = [("4.26", 1.0, "fp32"), ("4.26", 1.0, "fp16"), ("4.25-lite", 1.0, "fp16"),
                 ("4.26-heavy", 1.0, "fp16"), ("4.26", 0.5, "fp32"), ("4.6", 1.0, "fp16"),
                 ("4.15-lite", 1.0, "fp16")]
        if not quick:
            cases += [("4.25-lite", 0.5, "fp16"), ("4.25", 1.0, "fp32"), ("4.25-heavy", 1.0, "fp16"),
                      ("4.22", 1.0, "fp32"), ("4.22-lite", 1.0, "fp16"), ("4.18", 1.0, "fp16"),
                      ("4.6", 0.5, "fp32"), ("4.20", 1.0, "fp16")]
        for v, scale, prec in cases:
            out = os.path.join(tmp, f"rife_v{v}_s{scale}_{prec}.onnx")
            export_onnx.main(["--model", v, "--checkpoint", ckpts[v], "--scale", str(scale),
                              "--precision", prec, "--output", out])
            with open(out + ".json", encoding="utf-8") as f:
                meta = json.load(f)
            assert meta["format"] == 2 and meta["dynamic"] is True
            assert meta["model"] == model_id(v) and meta["architecture"] == v
            assert meta["precision"] == prec and meta["scale"] == scale
            assert meta["pad_multiple"] == pad_multiple(v, scale)
            assert meta["timestep_input"] == "timestep" and meta["checkpoint_sha256"]
            assert meta["display_name"] == ARCHS[v]["name"]
            # Two sizes that pad to different shapes: proves H/W are dynamic.
            m = meta["pad_multiple"]
            sizes = f"{2 * m + 10}x{m + 6},{m + 3}x{3 * m - 5}"
            assert validate_onnx.main(["--checkpoint", ckpts[v], "--onnx", out, "--sizes", sizes]) == 0, (v, prec)
        # --random-weights files are marked so DirectView refuses them.
        out = os.path.join(tmp, "test_only.onnx")
        export_onnx.main(["--model", "4.25-lite", "--random-weights", "--output", out])
        with open(out + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["model"] == "untrained-test-only" and meta["architecture"] == "4.25-lite"
        assert validate_onnx.main(["--random-weights", "--onnx", out]) == 0
    print("ALL TOOLCHAIN TESTS PASSED")


if __name__ == "__main__":
    main()
