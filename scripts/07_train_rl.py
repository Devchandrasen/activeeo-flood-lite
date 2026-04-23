#!/usr/bin/env python
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from _common import resolve_path, str2bool, upsert_csv
from activeeo.envs.active_flood_env import EnvConfig
from activeeo.policies.ppo_train import train_ppo_model
from activeeo.utils.io import check_overwrite, load_yaml, save_json
from activeeo.utils.logging import get_logger, setup_logging
from activeeo.utils.seed import set_seed


LOGGER = get_logger("train_rl")


def mid(values: list[float] | list[int], fallback: float | int) -> float | int:
    if not values:
        return fallback
    return values[len(values) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO active flood observation policy.")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--agent", default="ppo", choices=["ppo"])
    parser.add_argument("--cache_dir", default="outputs/rl_cache")
    parser.add_argument("--use_uncertainty", type=str2bool, default=True)
    parser.add_argument("--include_cloud", type=str2bool, default=True)
    parser.add_argument("--include_fusion_action", type=str2bool, default=True)
    parser.add_argument("--total_timesteps", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--reward_alpha", type=float, default=None)
    parser.add_argument("--reward_cost_gamma", type=float, default=None)
    parser.add_argument("--cloud_penalty", type=float, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--sweep_reward_grid", action="store_true")
    parser.add_argument("--max_trials", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_yaml(resolve_path(args.config))
    set_seed(int(cfg.get("seed", 42)))
    cache_dir = resolve_path(args.cache_dir)
    train_cache = cache_dir / "train_cache.csv"
    val_cache = cache_dir / "val_cache.csv"
    if not train_cache.exists() or not val_cache.exists():
        raise FileNotFoundError(f"Missing train/val RL caches under {cache_dir}. Run 06_build_rl_cache.py first.")

    ppo_cfg = cfg["ppo"]
    episode_cfg = cfg["episode"]
    reward_cfg = cfg["reward"]
    costs_cfg = cfg.get("costs", {})
    total_timesteps = args.total_timesteps if args.total_timesteps is not None else int(ppo_cfg["total_timesteps"])
    seeds = list(cfg.get("seeds", [0, 1, 2]))
    learning_rates = [float(x) for x in ppo_cfg.get("learning_rates", [3e-4, 1e-4])]
    ppo_gammas = [float(x) for x in ppo_cfg.get("gammas", [0.95, 0.99])]
    n_steps_grid = [int(x) for x in ppo_cfg.get("n_steps", [256, 512])]
    batch_size = int(ppo_cfg.get("batch_size", 64))
    eval_episodes = int(ppo_cfg.get("eval_episodes", 30))

    alpha_grid = [float(x) for x in reward_cfg.get("alpha_grid", [10.0])]
    cost_gamma_grid = [float(x) for x in reward_cfg.get("gamma_grid", [0.2])]
    budget_grid = [int(x) for x in cfg.get("budget_grid", [int(episode_cfg["budget"])])]
    if not args.sweep_reward_grid:
        alpha_grid = [float(mid(alpha_grid, 10.0))]
        cost_gamma_grid = [float(mid(cost_gamma_grid, 0.2))]
        budget_grid = [int(mid(budget_grid, int(episode_cfg["budget"])))]
    if args.reward_alpha is not None:
        alpha_grid = [float(args.reward_alpha)]
    if args.reward_cost_gamma is not None:
        cost_gamma_grid = [float(args.reward_cost_gamma)]
    if args.budget is not None:
        budget_grid = [int(args.budget)]

    if args.debug:
        total_timesteps = min(total_timesteps, 5000)
        seeds = seeds[:1]
        learning_rates = learning_rates[:1]
        ppo_gammas = ppo_gammas[:1]
        n_steps_grid = n_steps_grid[:1]
        alpha_grid = alpha_grid[:1]
        cost_gamma_grid = cost_gamma_grid[:1]
        budget_grid = budget_grid[:1]
        eval_episodes = min(eval_episodes, 5)

    trials = list(itertools.product(seeds, learning_rates, ppo_gammas, n_steps_grid, alpha_grid, cost_gamma_grid, budget_grid))
    if args.max_trials is not None:
        trials = trials[: args.max_trials]
    if not trials:
        raise RuntimeError("No PPO trials configured.")

    checkpoint_dir = resolve_path("outputs/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = resolve_path("outputs/results/tensorboard")
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    suffixes: list[str] = []
    if not args.use_uncertainty:
        suffixes.append("no_uncertainty")
    if not args.include_cloud:
        suffixes.append("no_cloud")
    if not args.include_fusion_action:
        suffixes.append("no_fusion")
    ckpt_name = "ppo_best.zip" if not suffixes else f"ppo_{'_'.join(suffixes)}_best.zip"
    ckpt_path = checkpoint_dir / ckpt_name
    check_overwrite(ckpt_path, args.overwrite)

    best_score = -1.0
    best_model = None
    best_metadata: dict[str, object] = {}
    sweep_rows: list[dict[str, object]] = []

    for trial_idx, (seed, lr, ppo_gamma, n_steps, alpha, cost_gamma, budget) in enumerate(trials):
        env_config = EnvConfig(
            k_tiles=int(episode_cfg.get("k_tiles", 12)),
            budget=int(budget),
            storage_budget=int(episode_cfg.get("storage_budget", 12)),
            max_steps=int(episode_cfg.get("max_steps", 80)),
            alpha=float(alpha),
            beta=float(reward_cfg.get("beta", 1.0)),
            gamma=float(cost_gamma),
            invalid_penalty=float(reward_cfg.get("invalid_penalty", 2.0)),
            cloud_penalty=float(reward_cfg.get("cloud_penalty", 1.0)),
            cloud_threshold=float(reward_cfg.get("cloud_threshold", 0.2)),
            include_uncertainty=bool(args.use_uncertainty),
            include_cloud=bool(args.include_cloud),
            include_fusion_action=bool(args.include_fusion_action),
            skip_cost=float(costs_cfg.get("skip", 0.0)),
            sar_cost=float(costs_cfg.get("sar", 2.0)),
            optical_cost=float(costs_cfg.get("optical", 1.0)),
            fusion_cost=float(costs_cfg.get("fusion", 3.0)),
            downlink_cost=float(costs_cfg.get("downlink", 1.0)),
        )
        if args.cloud_penalty is not None:
            env_config.cloud_penalty = float(args.cloud_penalty)
        LOGGER.info(
            "Trial %d/%d seed=%s lr=%g ppo_gamma=%g n_steps=%d alpha=%g cost_gamma=%g budget=%d",
            trial_idx + 1,
            len(trials),
            seed,
            lr,
            ppo_gamma,
            n_steps,
            alpha,
            cost_gamma,
            budget,
        )
        model, metrics = train_ppo_model(
            train_cache=train_cache,
            val_cache=val_cache,
            env_config=env_config,
            total_timesteps=total_timesteps,
            learning_rate=lr,
            gamma=ppo_gamma,
            n_steps=n_steps,
            batch_size=batch_size,
            seed=int(seed),
            tensorboard_log=tensorboard_dir,
            eval_episodes=eval_episodes,
        )
        metrics["trial_idx"] = trial_idx
        metrics["run_name"] = ckpt_name.replace("_best.zip", "")
        sweep_rows.append(metrics)
        score = float(metrics.get("final_mean_f1_mean", 0.0))
        if score > best_score:
            best_score = score
            best_model = model
            best_metadata = {
                "checkpoint": str(ckpt_path),
                "score_metric": "validation_final_mean_f1",
                "score": best_score,
                "trial": metrics,
                "env_config": env_config.__dict__,
                "total_timesteps": total_timesteps,
            }

    assert best_model is not None
    best_model.save(str(ckpt_path))
    metadata_path = checkpoint_dir / ckpt_name.replace(".zip", "_metadata.json")
    save_json(best_metadata, metadata_path, overwrite=args.overwrite)
    results_path = resolve_path("outputs/results/ppo_val_sweep.csv")
    key_cols = [
        "run_name",
        "trial_idx",
        "seed",
        "learning_rate",
        "ppo_gamma",
        "n_steps",
        "reward_alpha",
        "reward_cost_gamma",
        "budget",
        "include_uncertainty",
    ]
    upsert_csv(results_path, sweep_rows, key_cols, overwrite=args.overwrite)
    LOGGER.info("Saved best PPO checkpoint to %s with validation final_mean_f1 %.4f", ckpt_path, best_score)


if __name__ == "__main__":
    main()
