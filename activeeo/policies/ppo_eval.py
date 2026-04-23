from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from activeeo.envs.active_flood_env import ActiveFloodEnv, EnvConfig


def load_ppo(path: str | Path) -> Any:
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3 import PPO
    except Exception as exc:
        raise RuntimeError("stable-baselines3 is required to evaluate PPO checkpoints.") from exc
    try:
        return MaskablePPO.load(str(path), device="cpu")
    except Exception:
        return PPO.load(str(path), device="cpu")


def evaluate_ppo_checkpoint(
    checkpoint: str | Path,
    cache: str | Path | pd.DataFrame,
    env_config: EnvConfig,
    episodes: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_ppo(checkpoint)
    env = ActiveFloodEnv(cache, env_config, seed=seed)
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 10000 + ep)
        done = False
        info: dict[str, Any] = {}
        while not done:
            try:
                action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            except TypeError:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        rows.append({"episode": ep, "seed": seed, **{k: v for k, v in info.items() if not isinstance(v, list)}})
        for step, (budget, quality) in enumerate(zip(info["budget_history"], info["quality_history"])):
            curves.append({"episode": ep, "seed": seed, "step": step, "budget_used": budget, "mean_f1": quality})
    return pd.DataFrame(rows), pd.DataFrame(curves)
