from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")
from activeeo.envs.active_flood_env import ActiveFloodEnv, EnvConfig
from activeeo.models.metrics import binary_metrics


def dummy_cache(n: int = 6) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "chip_id": f"chip_{i}",
                "cloud_invalid_fraction": 0.1 if i % 2 == 0 else 0.4,
                "true_flood_fraction": 0.2,
                "sar_iou": 0.4,
                "sar_f1": 0.55,
                "sar_uncertainty": 0.3,
                "sar_predicted_flood_fraction": 0.2,
                "optical_iou": 0.5 if i % 2 == 0 else 0.1,
                "optical_f1": 0.65 if i % 2 == 0 else 0.2,
                "optical_uncertainty": 0.2 if i % 2 == 0 else 0.8,
                "optical_predicted_flood_fraction": 0.2,
                "fusion_iou": 0.6,
                "fusion_f1": 0.7,
                "fusion_uncertainty": 0.1,
                "fusion_predicted_flood_fraction": 0.2,
                "predicted_flood_fraction": 0.2,
            }
        )
    return pd.DataFrame(rows)


def test_binary_metrics_perfect() -> None:
    target = np.array([[0, 1], [1, 0]], dtype=bool)
    metrics = binary_metrics(target, target, np.ones_like(target, dtype=bool))
    assert metrics["iou"] > 0.999
    assert metrics["f1"] > 0.999
    assert metrics["accuracy"] > 0.999


def test_active_flood_env_step() -> None:
    env = ActiveFloodEnv(dummy_cache(), EnvConfig(k_tiles=3, budget=6, storage_budget=3, max_steps=10), seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    obs, reward, terminated, truncated, info = env.step(env.action_id(0, "sar"))
    assert reward > -10
    assert not truncated
    assert "final_mean_f1" in info
    assert obs.shape == env.observation_space.shape
