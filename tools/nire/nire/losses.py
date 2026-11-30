"""Training losses for NIRE.

L_total = l1 * Charbonnier + l2 * (1 - SSIM) + l3 * Edge  [+ l4 * Perceptual] [+ l5 * Temporal]

Perceptual and temporal terms are off by default. There is deliberately no GAN
loss: adversarial training hallucinates texture and flickers frame to frame,
which is the opposite of what a game feed needs. Add one only if an A/B on
unseen footage shows a measurable gain without new artefacts.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target) ** 2 + eps * eps).mean()


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    return w.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM over channels (Wang et al. 2004), inputs in [0, 1]. Computed in float32."""
    pred, target = pred.float(), target.float()
    c = pred.shape[1]
    w = _gaussian_window(window, sigma, c, pred.device, pred.dtype)
    mu_x = F.conv2d(pred, w, groups=c)
    mu_y = F.conv2d(target, w, groups=c)
    sxx = F.conv2d(pred * pred, w, groups=c) - mu_x**2
    syy = F.conv2d(target * target, w, groups=c) - mu_y**2
    sxy = F.conv2d(pred * target, w, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.mean()


def sobel(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype) / 4
    k = torch.stack([kx, kx.t()])[:, None]  # 2 x 1 x 3 x 3
    c = x.shape[1]
    k = k.repeat(c, 1, 1, 1)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=c)


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return charbonnier(sobel(pred), sobel(target))


class PerceptualLoss(nn.Module):
    """VGG-16 feature distance (optional; needs torchvision and its downloaded weights).

    Kept to shallow layers (relu1_2..relu3_3) because deep VGG features reward
    invented texture. Inputs are ImageNet-normalised internally.
    """

    def __init__(self, layers: tuple[int, ...] = (3, 8, 15)):
        super().__init__()
        try:
            from torchvision.models import VGG16_Weights, vgg16
        except ImportError as e:  # pragma: no cover - depends on environment
            raise RuntimeError("perceptual loss needs torchvision (pip install torchvision)") from e
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[: max(layers) + 1].eval()
        for p in features.parameters():
            p.requires_grad_(False)
        self.features = features
        self.layers = set(layers)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = (pred.float() - self.mean) / self.std
        y = (target.float() - self.mean) / self.std
        loss = x.new_zeros(())
        for i, layer in enumerate(self.features):
            x, y = layer(x), layer(y)
            if i in self.layers:
                loss = loss + F.l1_loss(x, y)
        return loss


def temporal_consistency_loss(
    pred_t: torch.Tensor, pred_prev_warped: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """For NIRE-T1 only: penalise change against the motion-compensated previous output
    where history is valid (valid = 1 for trusted pixels, 0 for occlusions/cuts)."""
    diff = torch.sqrt((pred_t - pred_prev_warped) ** 2 + 1e-6)
    return (diff * valid).sum() / valid.sum().clamp_min(1.0) / pred_t.shape[1]


class NireLoss(nn.Module):
    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.2,
        edge_weight: float = 0.1,
        perceptual_weight: float = 0.0,
        temporal_weight: float = 0.0,
    ):
        super().__init__()
        if temporal_weight:
            raise ValueError(
                "temporal loss is only meaningful for the temporal model (NIRE-T1), which is not implemented yet"
            )
        self.w = dict(charbonnier=charbonnier_weight, ssim=ssim_weight, edge=edge_weight, perceptual=perceptual_weight)
        self.perceptual = PerceptualLoss() if perceptual_weight > 0 else None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        pred, target = pred.float(), target.float()
        parts: dict[str, torch.Tensor] = {}
        if self.w["charbonnier"]:
            parts["charbonnier"] = charbonnier(pred, target)
        if self.w["ssim"]:
            parts["ssim"] = 1.0 - ssim(pred.clamp(0, 1), target)
        if self.w["edge"]:
            parts["edge"] = edge_loss(pred, target)
        if self.perceptual is not None:
            parts["perceptual"] = self.perceptual(pred, target)
        total = sum(self.w[k] * v for k, v in parts.items())
        return total, {k: float(v.detach()) for k, v in parts.items()}
