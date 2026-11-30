from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "model": {"preset": "small", "scale": "1.5", "rep": True},  # rep: see nire/model.py
    "data": {
        "root": "dataset",
        "game": None,                # train one game-specific model at a time
        "val_sessions": None,        # e.g. ["gta6/2026-11-29_night"]; else hashed 15%
        "val_fraction": 0.15,
        "lr_patch": 128,             # LR pixels; HR patch = lr_patch * scale
        "patches_per_frame": 8,
        "val_max_frames": 48,
        "val_crop": 640,             # LR pixels, centre crop for validation (bounds VRAM)
        "workers": 6,
    },
    "degrade": {},
    "loss": {"charbonnier_weight": 1.0, "ssim_weight": 0.2, "edge_weight": 0.1,
             "perceptual_weight": 0.0, "temporal_weight": 0.0},
    "train": {
        "batch_frames": 4,           # frames decoded per step; batch = batch_frames * patches_per_frame
        "accumulate": 1,             # gradient accumulation steps
        "lr": 5.0e-4,
        "weight_decay": 0.0,
        "steps": 200000,
        "warmup_steps": 1000,
        "amp": True,                 # FP16 autocast + GradScaler (Turing has no BF16)
        "grad_clip": 1.0,            # 0 disables
        "ema": 0.999,                # weight averaging for validation/export; 0 disables
        "val_every": 2000,
        "save_every": 2000,
        "log_every": 50,
        "seed": 1234,
        "out": "checkpoints/run",
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node.setdefault(p, {})
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg
