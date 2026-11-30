"""End-to-end smoke test on CPU: dataset -> QC -> train -> export (FP32 + FP16) -> ONNX Runtime check."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from synth import make_dataset

TOOLS = Path(__file__).resolve().parents[1]


def sh(*args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=TOOLS, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.mark.slow
def test_train_export(tmp_path):
    data = make_dataset(tmp_path / "data", sessions=3, frames=3)
    out = tmp_path / "ck"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"""
model: {{preset: tiny, scale: "1.5"}}
data: {{root: {data.as_posix()}, game: testgame, val_sessions: [testgame/session_2], lr_patch: 32,
        patches_per_frame: 4, workers: 0, val_max_frames: 2, val_crop: 96}}
train: {{batch_frames: 2, accumulate: 2, steps: 20, warmup_steps: 2, val_every: 10, save_every: 10,
         log_every: 5, amp: false, out: {out.as_posix()}}}
""")
    sh("check_dataset.py", "--config", cfg, "--expected", "384x216")
    sh("train.py", "--config", cfg, "--device", "cpu")
    assert (out / "best.pth").exists() and (out / "last.pth").exists()
    sh("train.py", "--config", cfg, "--device", "cpu", "--resume", "--set", "train.steps=25")
    for prec in ("fp32", "fp16"):
        onnx = tmp_path / f"m_{prec}.onnx"
        stdout = sh("export_onnx.py", "--checkpoint", out / "best.pth", "--output", onnx, "--precision", prec)
        assert "[ok" in stdout
        meta = json.loads(onnx.with_suffix(".nire.json").read_text())
        assert meta["trained"] and meta["precision"] == prec
        # Schema 2: what DirectView's sidecar reader needs (src/experimental/nire/NireModelInfo.h).
        assert meta["schema"] == 2 and meta["kind"] == "upscaler" and meta["name"] == "NIRE testgame x1.5"
        assert meta["color_order"] == "rgb" and meta["input_range"] == [0, 1] and meta["output_range"] == [0, 1]
        assert meta["input_multiple"] == 2 and meta["receptive_radius"] > 0
        # Default config trains re-parameterised blocks with weight averaging; the export is the plain net.
        assert meta["model_config"]["rep"] is True and meta["ema"] is True


def test_export_refuses_untrained(tmp_path):
    from nire.checkpoint import save_untrained
    from nire.model import ModelConfig

    ck = tmp_path / "u.pth"
    save_untrained(ck, ModelConfig.from_names("tiny", "1.5"))
    r = subprocess.run([sys.executable, "export_onnx.py", "--checkpoint", ck, "--output", tmp_path / "u.onnx"],
                       cwd=TOOLS, capture_output=True, text=True)
    assert r.returncode != 0 and "untrained" in r.stderr
