"""Synthetic degradation: make a low-resolution input from a high-resolution capture.

Why synthetic: the PS5 outputs one resolution at a time, so a real 1440p frame
and a 4K frame of the *same instant* cannot both be captured. We therefore take
the 4K capture (what DirectView should look like) as the target and synthesise
what the PS5's lower-resolution output of that frame would look like.

Important: PS5 "4K" output is usually not native 4K rendering. Games render
lower and upscale (checkerboard, TAAU, FSR, PSSR...). The target is "the 4K
output the PS5 actually sends", not ground truth, and the model learns to map
the console's lower-res output toward its own 4K output.

The pipeline (each step randomised within the configured range):
  1. optional mild blur          the console scaler / TAA softness at low res
  2. downscale                   random antialiased kernel (area, bilinear, bicubic)
  3. 4:2:0 chroma round trip     most capture paths subsample chroma
  4. 8-bit quantisation          what the capture card delivers
  5. optional JPEG round trip    MJPEG capture cards; off for uncompressed YUY2/NV12
  6. optional noise              small, mainly regularisation

Match the deployment path: if the card delivers uncompressed NV12, keep JPEG
off; if it is an MJPEG card, turn it on.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


@dataclass
class DegradeConfig:
    blur_prob: float = 0.3
    blur_sigma: tuple[float, float] = (0.2, 0.8)
    kernels: tuple[str, ...] = ("area", "bilinear", "bicubic")
    chroma_420_prob: float = 0.8
    jpeg_prob: float = 0.0
    jpeg_quality: tuple[int, int] = (80, 95)
    noise_prob: float = 0.2
    noise_sigma: tuple[float, float] = (0.0, 1.5)  # in 8-bit code values
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "DegradeConfig":
        d = dict(d or {})
        for k in ("blur_sigma", "jpeg_quality", "noise_sigma", "kernels"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


# BT.709, full range, as used by DirectView's colour conversion.
_KR, _KB = 0.2126, 0.0722
_KG = 1 - _KR - _KB


def rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[0], x[1], x[2]
    y = _KR * r + _KG * g + _KB * b
    cb = (b - y) / (2 * (1 - _KB))
    cr = (r - y) / (2 * (1 - _KR))
    return torch.stack([y, cb, cr])


def ycbcr_to_rgb(x: torch.Tensor) -> torch.Tensor:
    y, cb, cr = x[0], x[1], x[2]
    r = y + 2 * (1 - _KR) * cr
    b = y + 2 * (1 - _KB) * cb
    g = (y - _KR * r - _KB * b) / _KG
    return torch.stack([r, g, b])


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, int(round(3 * sigma)))
    t = torch.arange(-radius, radius + 1, dtype=x.dtype)
    k = torch.exp(-(t**2) / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[0]
    xb = x[None]
    xb = F.conv2d(F.pad(xb, (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    xb = F.conv2d(F.pad(xb, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return xb[0]


def resize(x: torch.Tensor, size: tuple[int, int], kernel: str) -> torch.Tensor:
    if kernel == "area":
        return F.interpolate(x[None], size=size, mode="area")[0]
    return F.interpolate(x[None], size=size, mode=kernel, align_corners=False, antialias=True)[0]


def chroma_420(x: torch.Tensor) -> torch.Tensor:
    ycc = rgb_to_ycbcr(x)
    h, w = x.shape[-2:]
    c = ycc[1:][None]
    c = F.avg_pool2d(F.pad(c, (0, w % 2, 0, h % 2), mode="replicate"), 2)
    c = F.interpolate(c, size=(h, w), mode="bilinear", align_corners=False)[0]
    return ycbcr_to_rgb(torch.cat([ycc[:1], c])).clamp(0, 1)


def quantize8(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(0, 1) * 255).round() / 255


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    arr = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality), subsampling=2)
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(out).permute(2, 0, 1).contiguous()


def degrade(hr: torch.Tensor, lr_size: tuple[int, int], cfg: DegradeConfig, rng: random.Random) -> torch.Tensor:
    """hr: 3 x H x W float in [0, 1]. lr_size: (h, w). Returns 3 x h x w float in [0, 1], 8-bit quantised."""
    x = hr.float()
    if rng.random() < cfg.blur_prob:
        x = gaussian_blur(x, rng.uniform(*cfg.blur_sigma))
    x = resize(x, lr_size, rng.choice(cfg.kernels)).clamp(0, 1)
    if rng.random() < cfg.chroma_420_prob:
        x = chroma_420(x)
    if rng.random() < cfg.noise_prob:
        sigma = rng.uniform(*cfg.noise_sigma) / 255
        g = torch.Generator().manual_seed(rng.randrange(2**31))
        x = x + torch.randn(x.shape, generator=g) * sigma
    x = quantize8(x)
    if rng.random() < cfg.jpeg_prob:
        x = jpeg(x, rng.randint(*cfg.jpeg_quality))
    return x
