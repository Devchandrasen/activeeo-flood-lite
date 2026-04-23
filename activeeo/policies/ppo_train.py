from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from activeeo.envs.active_flood_env import ActiveFloodEnv, EnvConfig


def make_env(cache: str | Path | pd.DataFrame, env_config: EnvConfig, seed: int) -> ActiveFloodEnv:
    return ActiveFloodEnv(cache=cache, config=env_config, seed=seed)


def evaluate_model(model: Any, cache: str | Path | pd.DataFrame, env_config: EnvConfig, episodes: int, seed: int) -> dict[str, float]:
    env = make_env(cache, env_config, seed)
    rows: list[dict[str, float]] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 10000 + ep)
        done = False
        info = {}
        while not done:
            try:
                action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            except TypeError:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        rows.append({k: float(v) for k, v in info.items() if isinstance(v, (int, float))})
    df = pd.DataFrame(rows)
    return {f"{col}_mean": float(df[col].mean()) for col in df.columns}


def train_ppo_model(
    train_cache: str | Path | pd.DataFrame,
    val_cache: str | Path | pd.DataFrame,
    env_config: EnvConfig,
    total_timesteps: int,
    learning_rate: float,
    gamma: float,
    n_steps: int,
    batch_size: int,
    seed: int,
    tensorboard_log: str | Path,
    eval_episodes: int = 30,
) -> tuple[Any, dict[str, float]]:
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.monitor import Monitor
    except Exception as exc:
        raise RuntimeError("sb3-contrib and stable-baselines3 are required for masked PPO training.") from exc

    env = Monitor(make_env(train_cache, env_config, seed))
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        gamma=gamma,
        n_steps=n_steps,
        batch_size=batch_size,
        seed=seed,
        device="cpu",
        verbose=0,
        tensorboard_log=str(tensorboard_log),
    )
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    val_metrics = evaluate_model(model, val_cache, env_config, eval_episodes, seed)
    val_metrics.update(
        {
            "learning_rate": learning_rate,
            "ppo_gamma": gamma,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "seed": seed,
            "reward_alpha": env_config.alpha,
            "reward_cost_gamma": env_config.gamma,
            "budget": env_config.budget,
            "include_uncertainty": float(env_config.include_uncertainty),
            "include_cloud": float(env_config.include_cloud),
            "include_fusion_action": float(env_config.include_fusion_action),
        }
    )
    return model, val_metrics
