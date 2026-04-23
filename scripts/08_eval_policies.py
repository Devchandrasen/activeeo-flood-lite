#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import pandas as pd

from _common import resolve_path
from activeeo.envs.active_flood_env import ActiveFloodEnv, EnvConfig
from activeeo.policies.baselines import BASELINES, rollout_policy
from activeeo.policies.ppo_eval import evaluate_ppo_checkpoint
from activeeo.utils.io import check_overwrite, load_yaml
from activeeo.utils.logging import get_logger, setup_logging


LOGGER = get_logger("eval_policies")


def env_config_from_yaml(cfg: dict) -> EnvConfig:
    episode = cfg["episode"]
    reward = cfg["reward"]
    costs = cfg.get("costs", {})
    return EnvConfig(
        k_tiles=int(episode.get("k_tiles", 12)),
        budget=int(episode.get("budget", 20)),
        storage_budget=int(episode.get("storage_budget", 12)),
        max_steps=int(episode.get("max_steps", 80)),
        alpha=10.0,
        beta=float(reward.get("beta", 1.0)),
        gamma=0.2,
        invalid_penalty=float(reward.get("invalid_penalty", 2.0)),
        cloud_penalty=float(reward.get("cloud_penalty", 1.0)),
        cloud_threshold=float(reward.get("cloud_threshold", 0.2)),
        skip_cost=float(costs.get("skip", 0.0)),
        sar_cost=float(costs.get("sar", 2.0)),
        optical_cost=float(costs.get("optical", 1.0)),
        fusion_cost=float(costs.get("fusion", 3.0)),
        downlink_cost=float(costs.get("downlink", 1.0)),
    )


def env_config_from_metadata(path: Path, fallback: EnvConfig) -> EnvConfig:
    if not path.exists():
        return fallback
    with path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    data = meta.get("env_config", {})
    allowed = {field.name for field in fields(EnvConfig)}
    return EnvConfig(**{k: v for k, v in data.items() if k in allowed})


def summarize(policy_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    metric_cols = [
        "final_mean_iou",
        "final_mean_f1",
        "cost_normalized_iou",
        "budget_used",
        "wasted_cloudy_optical_actions",
        "invalid_action_rate",
        "number_sar_actions",
        "number_optical_actions",
        "number_fusion_actions",
    ]
    for policy, group in policy_rows.groupby("policy"):
        row: dict[str, object] = {"policy": policy}
        for col in metric_cols:
            if col in group.columns:
                row[f"{col}_mean"] = float(group[col].mean())
                row[f"{col}_std"] = float(group[col].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("final_mean_f1_mean", ascending=False)


def add_cost_metric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cost_normalized_iou"] = out["final_mean_iou"] / out["budget_used"].clip(lower=1e-6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate active observation policies on the held-out test cache.")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--cache_dir", default="outputs/rl_cache")
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--require_ppo", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_yaml(resolve_path(args.config))
    cache_dir = resolve_path(args.cache_dir)
    test_cache = cache_dir / "test_cache.csv"
    if not test_cache.exists():
        raise FileNotFoundError(f"Missing {test_cache}. Run 06_build_rl_cache.py first.")
    checkpoint_dir = resolve_path(args.checkpoint_dir)
    episodes = args.episodes if args.episodes is not None else int(cfg.get("evaluation", {}).get("episodes", 100))
    seeds = args.seeds if args.seeds is not None else [int(x) for x in cfg.get("eval_seeds", [0, 1, 2, 3, 4])]

    proposed_meta = checkpoint_dir / "ppo_best_metadata.json"
    base_config = env_config_from_metadata(proposed_meta, env_config_from_yaml(cfg))

    all_rows: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []
    for policy_name in [
        "random",
        "sar_only",
        "optical_only",
        "fusion_all",
        "cloud_aware_greedy",
        "uncertainty_greedy",
        "cost_quality_oracle",
    ]:
        for seed in seeds:
            env = ActiveFloodEnv(test_cache, base_config, seed=seed)
            rows, curves = rollout_policy(env, BASELINES[policy_name], episodes, seed)
            rows["policy"] = policy_name
            curves["policy"] = policy_name
            all_rows.append(rows)
            all_curves.append(curves)

    ppo_specs = [
        ("ppo_without_uncertainty", checkpoint_dir / "ppo_no_uncertainty_best.zip", checkpoint_dir / "ppo_no_uncertainty_best_metadata.json"),
        ("proposed_ppo", checkpoint_dir / "ppo_best.zip", checkpoint_dir / "ppo_best_metadata.json"),
        ("ppo_without_cloud", checkpoint_dir / "ppo_no_cloud_best.zip", checkpoint_dir / "ppo_no_cloud_best_metadata.json"),
        ("ppo_without_fusion", checkpoint_dir / "ppo_no_fusion_best.zip", checkpoint_dir / "ppo_no_fusion_best_metadata.json"),
    ]
    for policy_name, ckpt, meta in ppo_specs:
        if not ckpt.exists():
            message = f"Skipping missing PPO checkpoint {ckpt}"
            if args.require_ppo and policy_name in {"ppo_without_uncertainty", "proposed_ppo"}:
                raise FileNotFoundError(message)
            LOGGER.warning(message)
            continue
        env_config = env_config_from_metadata(meta, base_config)
        for seed in seeds:
            rows, curves = evaluate_ppo_checkpoint(ckpt, test_cache, env_config, episodes, seed)
            rows["policy"] = policy_name
            curves["policy"] = policy_name
            all_rows.append(rows)
            all_curves.append(curves)

    per_episode = add_cost_metric(pd.concat(all_rows, ignore_index=True))
    curves = pd.concat(all_curves, ignore_index=True)
    summary = summarize(per_episode)

    results_dir = resolve_path("outputs/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    per_episode_path = results_dir / "final_policy_episode_metrics.csv"
    curves_path = results_dir / "policy_quality_budget_curve.csv"
    summary_path = results_dir / "final_policy_comparison.csv"
    latex_path = results_dir / "final_policy_comparison_latex.txt"
    for path in (per_episode_path, curves_path, summary_path, latex_path):
        check_overwrite(path, args.overwrite)
    per_episode.to_csv(per_episode_path, index=False)
    curves.to_csv(curves_path, index=False)
    summary.to_csv(summary_path, index=False)
    with latex_path.open("w", encoding="utf-8") as f:
        f.write(summary.to_latex(index=False, float_format=lambda x: f"{x:.3f}"))
    LOGGER.info("Saved final policy comparison to %s", summary_path)


if __name__ == "__main__":
    main()
