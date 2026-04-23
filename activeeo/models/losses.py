from __future__ import annotations

import torch
from torch import nn


def masked_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def masked_dice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits) * mask
    target = target * mask
    dims = tuple(range(1, prob.ndim))
    intersection = (prob * target).sum(dim=dims)
    union = prob.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()


def masked_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * target + (1.0 - prob) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * bce
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def combined_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, mode: str = "bce_dice") -> torch.Tensor:
    if mode == "focal_dice":
        return masked_focal_loss(logits, target, mask) + masked_dice_loss(logits, target, mask)
    if mode != "bce_dice":
        raise ValueError(f"Unknown loss mode: {mode}")
    return masked_bce_with_logits(logits, target, mask) + masked_dice_loss(logits, target, mask)
