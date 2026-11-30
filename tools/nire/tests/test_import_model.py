"""import_model.py on small hand-built ONNX models whose answers are known.

Each model is bilinear upscaling plus one property to detect: a value range
(made detectable with a clamp, since a purely linear model works in any range),
an input multiple, a receptive radius, a fixed input size, or a defect that must
be refused. Everything runs on the CPU in a few seconds.
"""

import json

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import import_model as im


def up(x, scale=2.0):
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


class Clamped(nn.Module):
    """Bilinear, then a clamp just inside the model's value range."""

    def __init__(self, lo, hi, scale=2.0):
        super().__init__()
        self.lo, self.hi, self.scale = lo, hi, scale

    def forward(self, x):
        return up(x, self.scale).clamp(self.lo, self.hi)


class MinusOneToOne(nn.Module):
    """A -1..1 model. Fed 0..1 values it would still be exact (the ranges overlap),
    so like a real network it also depends on image statistics: it assumes a mean near 0."""

    def forward(self, x):
        return up(x).clamp(-0.9, 0.9) - 0.5 * F.relu(x.mean() - 0.25)


class NeedsMultiple(nn.Module):
    """Pixel-unshuffles by `m`, so the input must be a multiple of m."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        x = F.pixel_shuffle(F.pixel_unshuffle(x, self.m), self.m)
        return up(x).clamp(0.05, 0.95)


class Spread(nn.Module):
    """One dilated 3x3 conv: each input pixel reaches exactly `d` pixels, then bilinear x2."""

    def __init__(self, d):
        super().__init__()
        k = torch.tensor([0.25, 0.5, 0.25])
        self.conv = nn.Conv2d(3, 3, 3, padding=d, dilation=d, padding_mode="replicate", groups=3, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_((k[:, None] * k[None, :]).expand(3, 1, 3, 3))

    def forward(self, x):
        return up(self.conv(x)).clamp(0.05, 0.95)


class TwoInputs(nn.Module):
    def forward(self, x, y):
        return up(x + y)


def export(model, path, dynamic=True, size=(48, 64), inputs=1):
    model.eval()
    h, w = size
    args = tuple(torch.rand(1, 3, h, w) for _ in range(inputs))
    names = [f"in{i}" for i in range(inputs)]
    axes = {n: {2: "h", 3: "w"} for n in names} | {"out": {2: "oh", 3: "ow"}} if dynamic else None
    torch.onnx.export(model, args, str(path), input_names=names, output_names=["out"], dynamic_axes=axes,
                      opset_version=18, dynamo=False)
    return path


def run_import(path, *extra):
    code = im.main(["--onnx", str(path), *map(str, extra)])
    sidecar = path.with_suffix(".nire.json") if "--output" not in extra else \
        type(path)(extra[list(extra).index("--output") + 1]).with_suffix(".nire.json")
    return code, (json.loads(sidecar.read_text()) if code == 0 else None)


@pytest.mark.parametrize("model, want", [
    (Clamped(0.05, 0.95), ([0.0, 1.0], [0.0, 1.0])),
    (Clamped(12.0, 243.0), ([0.0, 255.0], [0.0, 255.0])),
    (MinusOneToOne(), ([-1.0, 1.0], [-1.0, 1.0])),
])
def test_value_range_is_detected(tmp_path, model, want):
    code, meta = run_import(export(model, tmp_path / "m.onnx"))
    assert code == 0
    assert (meta["input_range"], meta["output_range"]) == want
    assert meta["scale"] == 2.0 and meta["input_multiple"] == 1


def test_sidecar_fields(tmp_path):
    src = export(Clamped(0.05, 0.95), tmp_path / "compact.onnx")
    code, meta = run_import(src, "--name", "Compact x2", "--color-order", "bgr", "--license", "MIT",
                            "--source-url", "https://example.com/m")
    assert code == 0
    assert meta["schema"] == 2 and meta["kind"] == "upscaler" and meta["name"] == "Compact x2"
    assert meta["color_order"] == "bgr" and meta["precision"] == "fp32" and meta["trained"] is True
    assert meta["license"] == "MIT" and meta["source_url"] == "https://example.com/m"
    assert meta["fixed_input_size"] is None and meta["imported_from"] == "compact.onnx"
    assert meta["receptive_radius"] >= 1


@pytest.mark.parametrize("m", [2, 4, 8])
def test_input_multiple_is_detected(tmp_path, m):
    code, meta = run_import(export(NeedsMultiple(m), tmp_path / "m.onnx", size=(64, 64)))
    assert code == 0
    assert meta["input_multiple"] == m and meta["scale"] == 2.0


def test_fractional_scale_needs_the_denominator(tmp_path):
    # x1.5 on an odd size gives a non-integer output, so the input must be even.
    code, meta = run_import(export(Clamped(0.05, 0.95, scale=1.5), tmp_path / "m.onnx", size=(64, 64)))
    assert code == 0
    assert meta["scale"] == 1.5 and meta["input_multiple"] % 2 == 0


@pytest.mark.parametrize("d", [3, 10])
def test_receptive_radius(tmp_path, d):
    # The wide blur drifts from plain bilinear on the smooth test image; this test is about the radius.
    code, meta = run_import(export(Spread(d), tmp_path / "m.onnx"), "--min-psnr", 20)
    assert code == 0
    assert d <= meta["receptive_radius"] <= d + 3
    assert meta["probe"]["receptive_field_reaches_edge"] is False


def test_radius_probe_grows_the_test_image(tmp_path):
    # Reaches the edge of the first (96 px) test image, so the probe must retry on a bigger one.
    sess = im.session(export(Spread(48), tmp_path / "m.onnx"))
    radius, edge = im.probe_radius(sess, "fp32", im.Fraction(2), 1, None, "0..1", "0..1")
    assert not edge and 48 <= radius <= 51


def test_fixed_input_size(tmp_path):
    code, meta = run_import(export(Clamped(0.05, 0.95), tmp_path / "m.onnx", dynamic=False, size=(48, 64)))
    assert code == 0
    assert meta["fixed_input_size"] == [64, 48] and meta["scale"] == 2.0 and meta["input_multiple"] == 1


def test_fp16_conversion(tmp_path):
    src = export(Clamped(0.05, 0.95), tmp_path / "m.onnx")
    dst = tmp_path / "out" / "m_fp16.onnx"
    dst.parent.mkdir()
    code, meta = run_import(src, "--fp16", "--output", dst)
    assert code == 0 and meta["precision"] == "fp16"
    graph = onnx.load(str(dst)).graph
    assert graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    assert graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    # The source is untouched and an FP16 file imports again as fp16.
    assert onnx.load(str(src)).graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    code, again = run_import(dst)
    assert code == 0 and again["precision"] == "fp16" and again["input_range"] == [0.0, 1.0]


def test_fp16_needs_a_new_file(tmp_path, capsys):
    code, _ = run_import(export(Clamped(0.05, 0.95), tmp_path / "m.onnx"), "--fp16")
    assert code == 2 and "--output" in capsys.readouterr().err


def test_copy_to_output(tmp_path):
    src = export(Clamped(0.05, 0.95), tmp_path / "m.onnx")
    dst = tmp_path / "models" / "renamed.onnx"
    code, meta = run_import(src, "--output", dst)
    assert code == 0 and dst.read_bytes() == src.read_bytes() and meta["name"] == "renamed"


def test_forced_range_skips_detection(tmp_path):
    code, meta = run_import(export(Clamped(0.05, 0.95), tmp_path / "m.onnx"), "--input-range", "0..1",
                            "--output-range", "0..1")
    assert code == 0 and meta["input_range"] == [0.0, 1.0]


@pytest.mark.parametrize("model, inputs, message", [
    (Clamped(0.05, 0.95, scale=0.5), 1, "smaller"),
    (TwoInputs(), 2, "2 inputs"),
    (nn.Sequential(Clamped(0.05, 0.95)), 1, None),  # a control: this one is fine
])
def test_refusals(tmp_path, capsys, model, inputs, message):
    code, _ = run_import(export(model, tmp_path / "m.onnx", inputs=inputs))
    if message is None:
        assert code == 0
    else:
        assert code == 2 and message in capsys.readouterr().err


def test_not_an_upscaler_is_refused(tmp_path, capsys):
    class Inverts(nn.Module):
        def forward(self, x):
            return 1.0 - up(x)

    code, _ = run_import(export(Inverts(), tmp_path / "m.onnx"))
    assert code == 2 and "smooth image" in capsys.readouterr().err


def test_bilinear_reference_matches_torch():
    x = torch.from_numpy(im.smooth_image(20, 30))
    for oh, ow in ((40, 60), (30, 45), (10, 15)):
        ref = F.interpolate(x, size=(oh, ow), mode="bilinear", align_corners=False).numpy()
        assert np.abs(im.bilinear(x.numpy(), oh, ow) - ref).max() < 1e-5
