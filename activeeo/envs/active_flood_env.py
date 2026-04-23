from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


ACTION_NAMES = ["skip", "sar", "optical", "fusion", "downlink"]
MODALITIES = ["sar", "optical", "fusion"]


@dataclass
class EnvConfig:
    k_tiles: int = 12
    budget: int = 20
    storage_budget: int = 12
    max_steps: int = 80
    alpha: float = 10.0
    beta: float = 1.0
    gamma: float = 0.2
    invalid_penalty: float = 2.0
    cloud_penalty: float = 1.0
    cloud_threshold: float = 0.2
    quality_metric: str = "f1"
    include_uncertainty: bool = True
    include_cloud: bool = True
    include_fusion_action: bool = True
    downlink_reward_scale: float = 5.0
    terminal_reward_scale: float = 5.0
    step_penalty: float = 0.01
    skip_cost: float = 0.0
    sar_cost: float = 2.0
    optical_cost: float = 1.0
    fusion_cost: float = 3.0
    downlink_cost: float = 1.0


class ActiveFloodEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cache: str | Path | pd.DataFrame,
        config: EnvConfig | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.cache = pd.read_csv(cache) if not isinstance(cache, pd.DataFrame) else cache.copy()
        if self.cache.empty:
            raise ValueError("RL cache is empty.")
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.num_action_types = len(ACTION_NAMES)
        self.action_space = spaces.Discrete(self.config.k_tiles * self.num_action_types)
        self.feature_names = self._feature_names()
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.config.k_tiles * len(self.feature_names),),
            dtype=np.float32,
        )
        self.selected = self.cache.iloc[:0].copy()
        self.observed_sar = np.zeros(self.config.k_tiles, dtype=bool)
        self.observed_optical = np.zeros(self.config.k_tiles, dtype=bool)
        self.observed_fusion = np.zeros(self.config.k_tiles, dtype=bool)
        self.downlinked = np.zeros(self.config.k_tiles, dtype=bool)
        self.current_best_f1 = np.zeros(self.config.k_tiles, dtype=np.float32)
        self.current_best_iou = np.zeros(self.config.k_tiles, dtype=np.float32)
        self.current_pred_quality = np.zeros(self.config.k_tiles, dtype=np.float32)
        self.current_uncertainty = np.ones(self.config.k_tiles, dtype=np.float32)
        self.remaining_budget = float(self.config.budget)
        self.remaining_storage = float(self.config.storage_budget)
        self.steps = 0
        self.counts: dict[str, int] = {}
        self.quality_history: list[float] = []
        self.budget_history: list[float] = []

    def _feature_names(self) -> list[str]:
        names = ["observed_sar", "observed_optical", "downlinked"]
        if self.config.include_cloud:
            names.append("cloud_invalid_fraction")
        names.append("current_best_predicted_quality")
        if self.config.include_uncertainty:
            names.append("current_uncertainty")
            names.extend(["sar_uncertainty", "optical_uncertainty", "fusion_uncertainty"])
        names.extend(["predicted_flood_fraction", "remaining_budget", "remaining_storage"])
        names.extend(["sar_predicted_flood_fraction", "optical_predicted_flood_fraction", "fusion_predicted_flood_fraction"])
        return names

    def _row_value(self, tile: int, name: str, default: float = 0.0) -> float:
        return float(self.selected.iloc[tile][name]) if name in self.selected.columns else default

    def _quality(self, tile: int, modality: str, metric: str) -> float:
        col = f"{modality}_{metric}"
        return self._row_value(tile, col, 0.0)

    def _uncertainty(self, tile: int, modality: str) -> float:
        return self._row_value(tile, f"{modality}_uncertainty", 1.0)

    def _predicted_flood_fraction(self, tile: int) -> float:
        vals = [self._row_value(tile, f"{m}_predicted_flood_fraction", np.nan) for m in MODALITIES]
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            return float(np.mean(vals))
        return self._row_value(tile, "predicted_flood_fraction", 0.0)

    def _get_obs(self) -> np.ndarray:
        rows: list[float] = []
        for i in range(self.config.k_tiles):
            values: dict[str, float] = {
                "observed_sar": float(self.observed_sar[i]),
                "observed_optical": float(self.observed_optical[i]),
                "downlinked": float(self.downlinked[i]),
                "cloud_invalid_fraction": np.clip(self._row_value(i, "cloud_invalid_fraction", 0.0), 0.0, 1.0),
                "current_best_predicted_quality": np.clip(self.current_pred_quality[i], 0.0, 1.0),
                "current_uncertainty": np.clip(self.current_uncertainty[i], 0.0, 1.0),
                "sar_uncertainty": np.clip(self._uncertainty(i, "sar"), 0.0, 1.0),
                "optical_uncertainty": np.clip(self._uncertainty(i, "optical"), 0.0, 1.0),
                "fusion_uncertainty": np.clip(self._uncertainty(i, "fusion"), 0.0, 1.0),
                "predicted_flood_fraction": np.clip(self._predicted_flood_fraction(i), 0.0, 1.0),
                "remaining_budget": np.clip(self.remaining_budget / max(float(self.config.budget), 1.0), 0.0, 1.0),
                "remaining_storage": np.clip(self.remaining_storage / max(float(self.config.storage_budget), 1.0), 0.0, 1.0),
                "sar_predicted_flood_fraction": np.clip(self._row_value(i, "sar_predicted_flood_fraction", 0.0), 0.0, 1.0),
                "optical_predicted_flood_fraction": np.clip(self._row_value(i, "optical_predicted_flood_fraction", 0.0), 0.0, 1.0),
                "fusion_predicted_flood_fraction": np.clip(self._row_value(i, "fusion_predicted_flood_fraction", 0.0), 0.0, 1.0),
            }
            rows.extend(values[name] for name in self.feature_names)
        return np.asarray(rows, dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        replace = len(self.cache) < self.config.k_tiles
        idx = self.rng.choice(len(self.cache), size=self.config.k_tiles, replace=replace)
        self.selected = self.cache.iloc[idx].reset_index(drop=True)
        self.observed_sar[:] = False
        self.observed_optical[:] = False
        self.observed_fusion[:] = False
        self.downlinked[:] = False
        self.current_best_f1[:] = 0.0
        self.current_best_iou[:] = 0.0
        self.current_pred_quality[:] = 0.0
        initial_unc = []
        for i in range(self.config.k_tiles):
            vals = [self._uncertainty(i, m) for m in MODALITIES]
            initial_unc.append(float(np.nanmax(vals)) if vals else 1.0)
        self.current_uncertainty = np.asarray(initial_unc, dtype=np.float32)
        self.remaining_budget = float(self.config.budget)
        self.remaining_storage = float(self.config.storage_budget)
        self.steps = 0
        self.counts = {
            "number_sar_actions": 0,
            "number_optical_actions": 0,
            "number_fusion_actions": 0,
            "wasted_cloudy_optical_actions": 0,
            "invalid_actions": 0,
        }
        self.quality_history = [0.0]
        self.budget_history = [0.0]
        return self._get_obs(), self._info()

    def _invalid(self) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.counts["invalid_actions"] += 1
        reward = -float(self.config.invalid_penalty)
        self.steps += 1
        terminated = self._terminated()
        return self._get_obs(), reward, terminated, False, self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        tile = action // self.num_action_types
        action_type = action % self.num_action_types
        if not self.is_action_valid(action):
            return self._invalid()
        if tile < 0 or tile >= self.config.k_tiles:
            return self._invalid()
        name = ACTION_NAMES[action_type]
        cost = self.action_cost(name)

        old_quality = self.current_best_f1[tile] if self.config.quality_metric == "f1" else self.current_best_iou[tile]
        old_unc = self.current_uncertainty[tile]
        reward = 0.0

        if name == "skip":
            pass
        elif name in MODALITIES:
            if (name == "sar" and self.observed_sar[tile]) or (name == "optical" and self.observed_optical[tile]) or (name == "fusion" and self.observed_fusion[tile]):
                return self._invalid()
            if name == "sar":
                self.observed_sar[tile] = True
                self.counts["number_sar_actions"] += 1
            elif name == "optical":
                self.observed_optical[tile] = True
                self.counts["number_optical_actions"] += 1
                if self._row_value(tile, "cloud_invalid_fraction", 0.0) >= self.config.cloud_threshold:
                    self.counts["wasted_cloudy_optical_actions"] += 1
                    reward -= float(self.config.cloud_penalty)
            else:
                self.observed_fusion[tile] = True
                self.observed_sar[tile] = True
                self.observed_optical[tile] = True
                self.counts["number_fusion_actions"] += 1

            q_f1 = self._quality(tile, name, "f1")
            q_iou = self._quality(tile, name, "iou")
            self.current_best_f1[tile] = max(self.current_best_f1[tile], q_f1)
            self.current_best_iou[tile] = max(self.current_best_iou[tile], q_iou)
            self.current_uncertainty[tile] = min(self.current_uncertainty[tile], self._uncertainty(tile, name))
            self.current_pred_quality[tile] = max(self.current_pred_quality[tile], 1.0 - self._uncertainty(tile, name))
            new_quality = self.current_best_f1[tile] if self.config.quality_metric == "f1" else self.current_best_iou[tile]
            reward += self.config.alpha * max(0.0, float(new_quality - old_quality))
            reward += self.config.beta * max(0.0, float(old_unc - self.current_uncertainty[tile]))
        elif name == "downlink":
            self.downlinked[tile] = True
            self.remaining_storage -= 1.0
            reward += self.config.downlink_reward_scale * float(self.current_best_f1[tile])

        self.remaining_budget -= cost
        reward -= self.config.gamma * cost
        reward -= self.config.step_penalty
        self.steps += 1
        self.quality_history.append(float(self.current_best_f1.mean()))
        self.budget_history.append(float(self.config.budget - self.remaining_budget))
        terminated = self._terminated()
        if terminated:
            reward += self.config.terminal_reward_scale * self._final_metrics()["final_mean_f1"]
        return self._get_obs(), float(reward), terminated, False, self._info()

    def _terminated(self) -> bool:
        return bool(self.remaining_budget <= 0 or self.steps >= self.config.max_steps or self.downlinked.all())

    def _final_metrics(self) -> dict[str, float]:
        down = self.downlinked.astype(np.float32)
        denom = max(float(self.config.k_tiles), 1.0)
        return {
            "final_mean_iou": float((self.current_best_iou * down).sum() / denom),
            "final_mean_f1": float((self.current_best_f1 * down).sum() / denom),
        }

    def _info(self) -> dict[str, Any]:
        final = self._final_metrics()
        budget_used = float(self.config.budget - self.remaining_budget)
        return {
            "final_mean_iou": final["final_mean_iou"],
            "final_mean_f1": final["final_mean_f1"],
            "budget_used": budget_used,
            "storage_used": float(self.config.storage_budget - self.remaining_storage),
            "invalid_action_rate": float(self.counts.get("invalid_actions", 0) / max(self.steps, 1)),
            "quality_history": list(self.quality_history),
            "budget_history": list(self.budget_history),
            **self.counts,
        }

    def action_id(self, tile: int, action_name: str) -> int:
        return int(tile) * self.num_action_types + ACTION_NAMES.index(action_name)

    def action_cost(self, action_name: str) -> float:
        return {
            "skip": self.config.skip_cost,
            "sar": self.config.sar_cost,
            "optical": self.config.optical_cost,
            "fusion": self.config.fusion_cost,
            "downlink": self.config.downlink_cost,
        }[action_name]

    def is_action_valid(self, action: int) -> bool:
        action = int(action)
        tile = action // self.num_action_types
        action_type = action % self.num_action_types
        if tile < 0 or tile >= self.config.k_tiles or action_type < 0 or action_type >= self.num_action_types:
            return False
        name = ACTION_NAMES[action_type]
        if self.downlinked[tile] and name != "skip":
            return False
        if name == "fusion" and not self.config.include_fusion_action:
            return False
        if self.action_cost(name) > self.remaining_budget:
            return False
        if name == "sar":
            return not self.observed_sar[tile]
        if name == "optical":
            return not self.observed_optical[tile]
        if name == "fusion":
            return not self.observed_fusion[tile]
        if name == "downlink":
            return (
                not self.downlinked[tile]
                and self.remaining_storage > 0
                and (self.current_best_f1[tile] > 0 or self.current_best_iou[tile] > 0)
            )
        if name == "skip":
            return not self.downlinked[tile]
        return False

    def action_masks(self) -> np.ndarray:
        """Mask invalid or unproductive actions for sb3-contrib MaskablePPO."""
        mask = np.zeros(self.action_space.n, dtype=bool)
        for action in range(self.action_space.n):
            name = ACTION_NAMES[action % self.num_action_types]
            if name != "skip" and self.is_action_valid(action):
                mask[action] = True
        if not mask.any():
            for tile in range(self.config.k_tiles):
                action = self.action_id(tile, "skip")
                if self.is_action_valid(action):
                    mask[action] = True
                    break
        if not mask.any():
            mask[self.action_id(0, "skip")] = True
        return mask
