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
  * Optional structural re-parameterisation (`rep: true`, the default in the
    shipped configs): during training every 3x3 conv is a 3x3 + 1x1 (+ identity
    where shapes allow) block, which trains to a better optimum; for export the
    branches are folded into one plain 3x3 conv (`deploy_model`), so the ONNX
    graph, its speed and its memory are exactly those of the plain network.
    This is the RepVGG / ECBSR idea; it typically buys a little PSNR at zero
    inference cost, but measure it on your own data with evaluate.py.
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
    rep: bool = False  # train-time multi-branch convs, folded away by deploy_model()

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
            cfg.rep = bool(d.get("rep", False))
            return cfg
        return cls(**{k: d[k] for k in ("channels", "blocks", "unshuffle", "shuffle", "arch", "rep") if k in d})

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


class RepConv3x3(nn.Module):
    """3x3 conv + 1x1 conv (+ identity when in == out channels) that folds into one 3x3 conv.

    Linear branches summed before any non-linearity are exactly one conv, so
    fused() returns an nn.Conv2d with identical output (up to float rounding).
    """

    def __init__(self, cin: int, cout: int, identity: bool = True):
        super().__init__()
        self.conv3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv1 = nn.Conv2d(cin, cout, 1)
        self.identity = identity and cin == cout
        self.cin, self.cout = cin, cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv3(x) + self.conv1(x)
        return y + x if self.identity else y

    @torch.no_grad()
    def fused_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.conv3.weight.detach().clone()
        w[:, :, 1:2, 1:2] += self.conv1.weight.detach()
        if self.identity:
            idx = torch.arange(self.cout)
            w[idx, idx, 1, 1] += 1.0
        return w, (self.conv3.bias + self.conv1.bias).detach().clone()

    def fused(self) -> nn.Conv2d:
        conv = nn.Conv2d(self.cin, self.cout, 3, padding=1)
        w, b = self.fused_weights()
        conv.weight.data.copy_(w)
        conv.bias.data.copy_(b)
        return conv

    def zero_(self) -> None:
        for m in (self.conv3, self.conv1):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)


def _conv(cin: int, cout: int, rep: bool, identity: bool = True) -> nn.Module:
    return RepConv3x3(cin, cout, identity) if rep else nn.Conv2d(cin, cout, 3, padding=1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, rep: bool = False):
        super().__init__()
        self.conv1 = _conv(channels, channels, rep)
        self.conv2 = _conv(channels, channels, rep)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x)))


class NireSR1(nn.Module):
    """Input: N x 3 x H x W RGB in [0, 1]. Output: N x 3 x (H*s/u) x (W*s/u), unclamped."""

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c, u, s, rep = self.config.channels, self.config.unshuffle, self.config.shuffle, self.config.rep
        self.head = _conv(3 * u * u, c, rep, identity=False)
        self.body = nn.Sequential(*[ResidualBlock(c, rep) for _ in range(self.config.blocks)])
        self.tail = _conv(c, 3 * s * s, rep, identity=False)
        if isinstance(self.tail, RepConv3x3):
            self.tail.zero_()
        else:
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


def deploy_model(model: nn.Module) -> nn.Module:
    """The network to export / benchmark: re-parameterised blocks folded into plain convs.

    Returns the model itself when it has nothing to fold. The result has the
    plain architecture (rep=False), so its ONNX graph is identical in cost.
    """
    if not isinstance(model, NireSR1) or not model.config.rep:
        return model
    plain_cfg = ModelConfig(**{**model.config.to_dict(), "rep": False})
    plain = NireSR1(plain_cfg).to(next(model.parameters()).device)
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, RepConv3x3):
                target = plain.get_submodule(name)
                w, b = module.fused_weights()
                target.weight.copy_(w)
                target.bias.copy_(b)
    return plain.train(model.training)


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
    # rep=True only changes training; the deployed network is the plain one, so the cost is the same.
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
