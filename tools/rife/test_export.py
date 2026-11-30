"""Toolchain self-test (no real weights needed): python test_export.py

Uses UNTRAINED weights only to prove that export, checkpoint loading and the
ONNX graph agree with PyTorch. Says nothing about interpolation quality.
"""

import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_onnx  # noqa: E402
import validate_onnx  # noqa: E402
from ifnet_v4_26 import IFNet, load_ifnet, RifeMidpoint  # noqa: E402


def test_checkpoint_roundtrip(tmp):
    torch.manual_seed(3)
    net = IFNet()
    # Upstream checkpoints were saved from DataParallel ("module." prefix).
    path = os.path.join(tmp, "fake_v4.26.pkl")
    torch.save({"module." + k: v for k, v in net.state_dict().items()}, path)
    loaded = load_ifnet(path)
    for k, v in net.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k
    bad = os.path.join(tmp, "wrong.pkl")
    torch.save({"module.block0.conv0.0.0.weight": torch.zeros(1)}, bad)
    try:
        load_ifnet(bad)
    except RuntimeError as e:
        assert "RIFE v4.26" in str(e)
    else:
        raise AssertionError("mismatched checkpoint was accepted")
    return path


def test_padding_rules():
    try:
        RifeMidpoint(IFNet(), 1440, 2560)
    except ValueError:
        pass
    else:
        raise AssertionError("unpadded 1440 rows must be rejected at scale 1.0")
    assert export_onnx.padded(1440, 64) == 1472 and export_onnx.padded(1440, 128) == 1536


def main():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = test_checkpoint_roundtrip(tmp)
        test_padding_rules()
        for scale, prec in ((1.0, "fp32"), (0.5, "fp32"), (1.0, "fp16")):
            out = os.path.join(tmp, f"t{scale}{prec}.onnx")
            export_onnx.main(["--checkpoint", ckpt, "--width", "320", "--height", "180",
                              "--scale", str(scale), "--precision", prec, "--output", out])
            meta = json.load(open(out + ".json"))
            assert meta["model"] == "rife-v4.26" and meta["checkpoint_sha256"]
            assert meta["precision"] == prec
            assert validate_onnx.main(["--checkpoint", ckpt, "--onnx", out]) == 0
    print("ALL TOOLCHAIN TESTS PASSED")


if __name__ == "__main__":
    main()
