from __future__ import annotations

from pathlib import Path

import torch

from .model import ModelConfig, build_model


def load_checkpoint(path: str | Path, device="cpu", allow_untrained: bool = False):
    """Returns (model in eval mode, ModelConfig, checkpoint dict)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    if "model_config" not in ck or "model" not in ck:
        raise ValueError(f"{path} is not a NIRE checkpoint (missing model_config/model)")
    if not ck.get("trained", False) and not allow_untrained:
        raise ValueError(
            f"{path} is marked untrained. Untrained NIRE weights are exactly bilinear upscaling; "
            "pass --allow-untrained only for speed benchmarks or pipeline tests."
        )
    cfg = ModelConfig.from_dict(ck["model_config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, ck


def save_untrained(path: str | Path, cfg: ModelConfig) -> None:
    """Writes a zero-residual (= bilinear) checkpoint, clearly marked untrained, for pipeline tests."""
    model = build_model(cfg)
    torch.save({"model": model.state_dict(), "model_config": cfg.to_dict(), "trained": False, "step": 0}, path)
