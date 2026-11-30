from __future__ import annotations

import math

import torch

from .losses import ssim


def psnr(pred: torch.Tensor, target: torch.Tensor, border: int = 0) -> float:
    """PSNR in dB for images in [0, 1], after rounding the prediction to 8-bit like the app does."""
    pred = (pred.float().clamp(0, 1) * 255).round() / 255
    target = target.float()
    if border:
        pred = pred[..., border:-border, border:-border]
        target = target[..., border:-border, border:-border]
    mse = torch.mean((pred - target) ** 2).item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim_8bit(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = (pred.float().clamp(0, 1) * 255).round() / 255
    return float(ssim(pred, target.float()))
