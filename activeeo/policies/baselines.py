from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from activeeo.envs.active_flood_env import ACTION_NAMES, MODALITIES, ActiveFloodEnv

PolicyFn = Callable[[ActiveFloodEnv, np.random.Generator], int]


def _candidate_tiles(env: ActiveFloodEnv) -> list[int]:
    return [i for i in range(env.config.k_tiles) if not env.downlinked[i]]


def _first_affordable(env: ActiveFloodEnv, names: list[str]) -> int:
    for tile in _candidate_tiles(env):
        for name in names:
            if env.action_cost(name) <= env.remaining_budget:
                if name == "downlink" and env.current_best_f1[tile] <= 0:
                    continue
                if name == "sar" and env.observed_sar[tile]:
                    continue
                if name == "optical" and env.observed_optical[tile]:
                    continue
                if name == "fusion" and env.observed_fusion[tile]:
                    continue
                return env.action_id(tile, name)
    return env.action_id(0, "skip")


def random_policy(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    return int(rng.integers(0, env.action_space.n))


def sar_only_policy(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    return _first_affordable(env, ["sar", "downlink", "skip"])


def optical_only_policy(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    return _first_affordable(env, ["optical", "downlink", "skip"])


def fusion_all_policy(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    return _first_affordable(env, ["fusion", "downlink", "skip"])


def cloud_aware_greedy(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    for tile in _candidate_tiles(env):
        if env.current_best_f1[tile] > 0 and env.remaining_budget >= env.action_cost("downlink"):
            return env.action_id(tile, "downlink")
        cloud = env._row_value(tile, "cloud_invalid_fraction", 0.0)
        preferred = "optical" if cloud < env.config.cloud_threshold else "sar"
        if preferred == "optical" and not env.observed_optical[tile] and env.remaining_budget >= env.action_cost("optical"):
            return env.action_id(tile, "optical")
        if preferred == "sar" and not env.observed_sar[tile] and env.remaining_budget >= env.action_cost("sar"):
            return env.action_id(tile, "sar")
    return env.action_id(0, "skip")


def uncertainty_greedy(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    candidates = _candidate_tiles(env)
    if not candidates:
        return env.action_id(0, "skip")
    tile = max(candidates, key=lambda i: float(env.current_uncertainty[i]))
    if env.current_best_f1[tile] > 0 and env.remaining_budget >= env.action_cost("downlink"):
        return env.action_id(tile, "downlink")
    best_name = "skip"
    best_score = -np.inf
    for name in MODALITIES:
        if name == "fusion" and not env.config.include_fusion_action:
            continue
        if env.action_cost(name) > env.remaining_budget:
            continue
        if name == "sar" and env.observed_sar[tile]:
            continue
        if name == "optical" and env.observed_optical[tile]:
            continue
        if name == "fusion" and env.observed_fusion[tile]:
            continue
        reduction = float(env.current_uncertainty[tile] - env._uncertainty(tile, name))
        score = reduction / max(env.action_cost(name), 1e-6)
        if score > best_score:
            best_score = score
            best_name = name
    return env.action_id(tile, best_name)


def cost_quality_oracle(env: ActiveFloodEnv, rng: np.random.Generator) -> int:
    best: tuple[float, int] = (-np.inf, env.action_id(0, "skip"))
    for tile in _candidate_tiles(env):
        if env.current_best_f1[tile] > 0 and env.remaining_budget >= env.action_cost("downlink"):
            score = float(env.current_best_f1[tile])
            if score > best[0]:
                best = (score, env.action_id(tile, "downlink"))
        for name in MODALITIES:
            cost = env.action_cost(name)
            if cost > env.remaining_budget:
                continue
            if name == "sar" and env.observed_sar[tile]:
                continue
            if name == "optical" and env.observed_optical[tile]:
                continue
            if name == "fusion" and env.observed_fusion[tile]:
                continue
            score = (env._quality(tile, name, "f1") - env.current_best_f1[tile]) / cost
            if score > best[0]:
                best = (float(score), env.action_id(tile, name))
    return best[1]


BASELINES: dict[str, PolicyFn] = {
    "random": random_policy,
    "sar_only": sar_only_policy,
    "optical_only": optical_only_policy,
    "fusion_all": fusion_all_policy,
    "cloud_aware_greedy": cloud_aware_greedy,
    "uncertainty_greedy": uncertainty_greedy,
    "cost_quality_oracle": cost_quality_oracle,
}


def rollout_policy(
    env: ActiveFloodEnv,
    policy: PolicyFn,
    episodes: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for ep in range(episodes):
        env.reset(seed=seed * 10000 + ep)
        done = False
        while not done:
            action = policy(env, rng)
            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        rows.append({"episode": ep, "seed": seed, **{k: v for k, v in info.items() if not isinstance(v, list)}})
        for step, (budget, quality) in enumerate(zip(info["budget_history"], info["quality_history"])):
            curves.append({"episode": ep, "seed": seed, "step": step, "budget_used": budget, "mean_f1": quality})
    return pd.DataFrame(rows), pd.DataFrame(curves)
