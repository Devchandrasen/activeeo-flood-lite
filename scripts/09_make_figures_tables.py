#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd

from _common import resolve_path
from activeeo.utils.io import check_overwrite
from activeeo.utils.plotting import save_bar_with_error
from activeeo.utils.logging import get_logger, setup_logging


LOGGER = get_logger("make_figures_tables")


def save_quality_curve(curves: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for policy, group in curves.groupby("policy"):
        grouped = group.groupby("budget_used")["mean_f1"].mean().reset_index()
        ax.plot(grouped["budget_used"], grouped["mean_f1"], label=policy, linewidth=1.8)
    ax.set_xlabel("Budget used")
    ax.set_ylabel("Mean F1")
    ax.set_title("Mapping quality versus budget")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_prediction_contact_sheet(prediction_dir: Path, out: Path, max_examples: int = 4) -> None:
    files = sorted(prediction_dir.glob("*_example.png"))[:max_examples]
    if not files:
        LOGGER.warning("No qualitative prediction figures found under %s", prediction_dir)
        return
    fig, axes = plt.subplots(len(files), 1, figsize=(12, 3.0 * len(files)))
    if len(files) == 1:
        axes = [axes]
    for ax, path in zip(axes, files):
        ax.imshow(mpimg.imread(path))
        ax.set_title(path.stem, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    shutil.copy2(files[0], out.parent / "qualitative_example_single.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create final figures and tables for ActiveEO-Flood-Lite.")
    parser.add_argument("--results_dir", default="outputs/results")
    parser.add_argument("--figures_dir", default="outputs/figures")
    parser.add_argument("--predictions_dir", default="outputs/predictions")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    results_dir = resolve_path(args.results_dir)
    figures_dir = resolve_path(args.figures_dir)
    predictions_dir = resolve_path(args.predictions_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = results_dir / "final_policy_comparison.csv"
    curves_path = results_dir / "policy_quality_budget_curve.csv"
    if not comparison_path.exists():
        raise FileNotFoundError(f"Missing {comparison_path}. Run 08_eval_policies.py first.")
    comparison = pd.read_csv(comparison_path)

    figure_paths = {
        "f1": figures_dir / "final_f1_by_policy.png",
        "cost_iou": figures_dir / "cost_normalized_iou_by_policy.png",
        "quality_curve": figures_dir / "quality_vs_budget.png",
        "wasted_optical": figures_dir / "wasted_optical_acquisitions.png",
        "qualitative": figures_dir / "qualitative_examples.png",
    }
    for path in figure_paths.values():
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")
    report_path = results_dir / "experiment_report.md"
    check_overwrite(report_path, args.overwrite)

    labels = comparison["policy"].tolist()
    save_bar_with_error(
        labels,
        comparison["final_mean_f1_mean"].tolist(),
        comparison.get("final_mean_f1_std", pd.Series([0.0] * len(comparison))).tolist(),
        "Final F1",
        "Final F1 by policy",
        figure_paths["f1"],
    )
    save_bar_with_error(
        labels,
        comparison["cost_normalized_iou_mean"].tolist(),
        comparison.get("cost_normalized_iou_std", pd.Series([0.0] * len(comparison))).tolist(),
        "IoU / budget",
        "Cost-normalized IoU by policy",
        figure_paths["cost_iou"],
    )
    save_bar_with_error(
        labels,
        comparison["wasted_cloudy_optical_actions_mean"].tolist(),
        comparison.get("wasted_cloudy_optical_actions_std", pd.Series([0.0] * len(comparison))).tolist(),
        "Actions",
        "Wasted cloudy optical acquisitions",
        figure_paths["wasted_optical"],
    )
    if curves_path.exists():
        save_quality_curve(pd.read_csv(curves_path), figure_paths["quality_curve"])
    else:
        LOGGER.warning("Missing %s; skipping quality curve", curves_path)
    save_prediction_contact_sheet(predictions_dir, figure_paths["qualitative"])

    ablation_policies = {
        "ppo_without_uncertainty": "PPO without uncertainty",
        "ppo_without_cloud": "PPO without cloud feature",
        "ppo_without_fusion": "PPO without fusion action",
        "proposed_ppo": "Proposed PPO",
    }
    ablation = comparison[comparison["policy"].isin(ablation_policies)].copy()
    if not ablation.empty:
        ablation["ablation"] = ablation["policy"].map(ablation_policies)
        cols = [
            "ablation",
            "final_mean_iou_mean",
            "final_mean_iou_std",
            "final_mean_f1_mean",
            "final_mean_f1_std",
            "cost_normalized_iou_mean",
            "budget_used_mean",
        ]
        cols = [c for c in cols if c in ablation.columns]
        ablation = ablation[cols]
        ablation_csv = results_dir / "ablation_table.csv"
        ablation_latex = results_dir / "ablation_table_latex.txt"
        check_overwrite(ablation_csv, args.overwrite)
        check_overwrite(ablation_latex, args.overwrite)
        ablation.to_csv(ablation_csv, index=False)
        with ablation_latex.open("w", encoding="utf-8") as f:
            f.write(ablation.to_latex(index=False, float_format=lambda x: f"{x:.3f}"))
    seg_path = results_dir / "segmentation_summary.csv"
    seg_text = "Segmentation summary was not found."
    if seg_path.exists():
        seg_df = pd.read_csv(seg_path)
        try:
            seg_text = seg_df.to_markdown(index=False)
        except Exception:
            seg_text = "```\n" + seg_df.to_csv(index=False) + "```"
    top_policy = comparison.iloc[0].to_dict()
    deployable = comparison[~comparison["policy"].str.contains("oracle", case=False, na=False)]
    top_deployable = deployable.iloc[0].to_dict() if not deployable.empty else top_policy
    with report_path.open("w", encoding="utf-8") as f:
        f.write("# ActiveEO-Flood-Lite Experiment Report\n\n")
        f.write("This run uses a small sampled real subset of Sen1Floods11 hand-labeled chips, not the full dataset.\n\n")
        f.write("## Segmentation Summary\n\n")
        f.write(f"{seg_text}\n\n")
        f.write("## Policy Comparison\n\n")
        try:
            f.write(comparison.to_markdown(index=False))
        except Exception:
            f.write("```\n" + comparison.to_csv(index=False) + "```")
        f.write("\n\n")
        f.write(
            "Best held-out policy by final F1: "
            f"{top_policy.get('policy')} with final F1 {top_policy.get('final_mean_f1_mean', float('nan')):.3f}.\n\n"
        )
        f.write(
            "Best non-oracle held-out policy by final F1: "
            f"{top_deployable.get('policy')} with final F1 "
            f"{top_deployable.get('final_mean_f1_mean', float('nan')):.3f}.\n\n"
        )
        if not ablation.empty:
            f.write("## PPO Ablation\n\n")
            try:
                f.write(ablation.to_markdown(index=False))
            except Exception:
                f.write("```\n" + ablation.to_csv(index=False) + "```")
            f.write("\n\n")
        f.write("## Execution Protocol\n\n")
        f.write(
            "This execution kept the 120/40/40 real-chip split. Because the installed PyTorch CUDA build "
            "does not support the local GTX 1050, the full run was executed on the institute HPC. The final "
            "PPO ablations use masked PPO with valid-action masks, 100k training timesteps per checkpoint, "
            "and 100 held-out test episodes for each of five environment seeds.\n\n"
        )
        f.write("## Limitations\n\n")
        f.write(
            "The RL component is a lightweight cache-based closed-loop simulator. It is useful for small-data "
            "policy experiments, but it is not a full orbital, tasking, downlink, or cloud-physics simulator.\n"
        )
    LOGGER.info("Saved figures to %s", figures_dir)


if __name__ == "__main__":
    main()
