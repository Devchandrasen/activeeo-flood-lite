from __future__ import annotations

import numpy as np
import torch
from torch import nn


def enable_dropout(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def entropy_from_prob(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(prob, eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)


@torch.no_grad()
def predict_prob(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.sigmoid(model(x))


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    x: torch.Tensor,
    passes: int = 8,
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    if passes <= 1:
        prob = predict_prob(model, x).detach().cpu().numpy()
        mean_prob = prob[0, 0]
        variance = np.zeros_like(mean_prob, dtype=np.float32)
    else:
        model.eval()
        enable_dropout(model)
        preds = []
        for _ in range(passes):
            preds.append(torch.sigmoid(model(x)).detach().cpu().numpy()[0, 0])
        stack = np.stack(preds, axis=0)
        mean_prob = stack.mean(axis=0).astype(np.float32)
        variance = stack.var(axis=0).astype(np.float32)
    entropy = entropy_from_prob(mean_prob).astype(np.float32)
    if valid_mask is None:
        tile_uncertainty = float(entropy.mean())
    else:
        m = np.asarray(valid_mask).astype(bool)
        tile_uncertainty = float(entropy[m].mean()) if m.any() else 0.0
    return {
        "mean_prediction": mean_prob,
        "predictive_entropy": entropy,
        "variance": variance,
        "tile_uncertainty": tile_uncertainty,
    }
