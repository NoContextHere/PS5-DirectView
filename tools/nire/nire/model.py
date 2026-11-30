"""NIRE-SR1: single-frame, spatial-only super-resolution network.

Design constraints (see docs/NIRE.md):
  * One frame in, one frame out. No history, no future frames.
  * Only ops that TensorRT runs fast on Turing: 3x3 Conv, ReLU, Add,
    SpaceToDepth/DepthToSpace (pixel (un)shuffle) and one bilinear Resize.
  * Fractional scales without a wasted 2x pass: the input is pixel-unshuffled
    by `unshuffle` (so the body runs at a lower resolution) and the output is
    pixel-shuffled by `shuffle`. scale = shuffle / unshuffle, e.g.
        1440p -> 2160p: unshuffle 2, shuffle 3  (x1.5)
        1080p -> 2160p: unshuffle 2, shuffle 4  (x2)
  * Residual learning on top of bilinear upsampling, with the last conv
    initialised to zero, so an untrained model is exactly bilinear. A
    half-trained model can never be worse than "blurry", and placeholder
    weights can never be mistaken for a trained model's output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

PRESETS = {
    # name: (channels, residual blocks)
    "tiny": (16, 2),
    "small": (32, 3),
    "base": (48, 4),
}

SCALES = {
    # name: (unshuffle, shuffle)
    "1.5": (2, 3),
    "2": (2, 4),
    "3": (1, 3),
}


@dataclass
class ModelConfig:
    channels: int = 32
    blocks: int = 3
    unshuffle: int = 2
    shuffle: int = 3
    arch: str = "nire-sr1"

    @property
    def scale(self) -> float:
        return self.shuffle / self.unshuffle

    @classmethod
    def from_names(cls, preset: str = "small", scale: str = "1.5") -> "ModelConfig":
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        if scale not in SCALES:
            raise ValueError(f"unknown scale {scale!r}; choose from {sorted(SCALES)}")
        c, b = PRESETS[preset]
        u, s = SCALES[scale]
        return cls(channels=c, blocks=b, unshuffle=u, shuffle=s)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        if "preset" in d or "scale" in d:
            cfg = cls.from_names(str(d.get("preset", "small")), str(d.get("scale", "1.5")))
            for k in ("channels", "blocks"):
                if k in d:
                    setattr(cfg, k, int(d[k]))
            return cfg
        return cls(**{k: d[k] for k in ("channels", "blocks", "unshuffle", "shuffle", "arch") if k in d})

    def to_dict(self) -> dict:
        return asdict(self)

    def lr_multiple(self) -> int:
        """Input width/height must be a multiple of this."""
        return self.unshuffle

    def output_size(self, width: int, height: int) -> tuple[int, int]:
        if width % self.unshuffle or height % self.unshuffle:
            raise ValueError(f"input {width}x{height} must be a multiple of {self.unshuffle}")
        return width * self.shuffle // self.unshuffle, height * self.shuffle // self.unshuffle

    def conv_count(self) -> int:
        return 2 + 2 * self.blocks

    def receptive_radius(self) -> int:
        """Conservative receptive-field radius in *input* pixels.

        Every 3x3 conv at the unshuffled resolution widens the field by
        `unshuffle` input pixels; the unshuffle/shuffle blocks and the bilinear
        base add a little more. Tiles that overlap by at least this much give
        exactly the same result as full-frame inference (tested in
        tests/test_tiling.py).
        """
        return (self.conv_count() + 1) * self.unshuffle + 2


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x)))


class NireSR1(nn.Module):
    """Input: N x 3 x H x W RGB in [0, 1]. Output: N x 3 x (H*s/u) x (W*s/u), unclamped."""

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c, u, s = self.config.channels, self.config.unshuffle, self.config.shuffle
        self.head = nn.Conv2d(3 * u * u, c, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(c) for _ in range(self.config.blocks)])
        self.tail = nn.Conv2d(c, 3 * s * s, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, s = self.config.unshuffle, self.config.shuffle
        h, w = x.shape[-2:]
        base = F.interpolate(x, size=(h * s // u, w * s // u), mode="bilinear", align_corners=False)
        f = F.pixel_unshuffle(x, u) if u > 1 else x
        f = F.relu(self.head(f))
        f = self.body(f)
        r = F.pixel_shuffle(self.tail(f), s)
        return base + r


def build_model(config: ModelConfig) -> nn.Module:
    if config.arch != "nire-sr1":
        raise ValueError(f"unsupported architecture {config.arch!r}")
    return NireSR1(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_cost(config: ModelConfig, width: int, height: int) -> dict:
    """Analytic cost of one frame. These are estimates, not benchmarks."""
    u, s, c = config.unshuffle, config.shuffle, config.channels
    cells = (width // u) * (height // u)
    macs_per_cell = 9 * (3 * u * u) * c + config.blocks * 2 * 9 * c * c + 9 * c * (3 * s * s)
    macs = cells * macs_per_cell
    # Rough activation traffic: each conv reads and writes one C-channel map.
    bytes_fp16 = cells * c * 2
    traffic = bytes_fp16 * 2 * config.conv_count()
    ow, oh = config.output_size(width, height)
    return {
        "input": f"{width}x{height}",
        "output": f"{ow}x{oh}",
        "gmacs": macs / 1e9,
        "gflops": 2 * macs / 1e9,
        "feature_map_mb_fp16": bytes_fp16 / 2**20,
        "activation_traffic_gb_fp16": traffic / 1e9,
        "params": sum(
            [
                9 * 3 * u * u * c + c,
                config.blocks * 2 * (9 * c * c + c),
                9 * c * 3 * s * s + 3 * s * s,
            ]
        ),
    }
