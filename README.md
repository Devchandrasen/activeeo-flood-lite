# ActiveEO-Flood-Lite

ActiveEO-Flood-Lite is a lightweight, research-grade experiment repository for:

**Small-Data Multimodal Deep Reinforcement Learning for Autonomous SAR/Optical Flood Observation**

The experiment uses a sampled subset of the real Sen1Floods11 hand-labeled dataset. It trains SAR, optical, and fusion flood segmentation models, converts their validation/test behavior into a cache-based closed-loop Gymnasium simulator, and compares PPO against fixed and greedy acquisition policies under a limited observation budget.

## Important Protocol

This repository intentionally uses a small real subset, not the full Sen1Floods11 dataset.

Default split sizes:

- train: 120 chips
- validation: 40 chips
- test: 40 chips

The test set is held out for final evaluation only. Hyperparameters, thresholds, reward weights, and budget choices must be selected using the validation set.

## Setup

```bash
cd activeeo_flood_lite
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/00_check_env.py
```

`gsutil` from the Google Cloud SDK is required for `02_download_sample.py` unless you already have the selected `LabelHand`, `S1Hand`, and `S2Hand` GeoTIFFs locally.

## Dataset Layout

The downloader writes only selected chips to:

```text
data/sen1floods11_small/
  LabelHand/
  S1Hand/
  S2Hand/
```

If you already have metadata or a list of chip IDs, place it under `data/sen1floods11_metadata/` or pass `--ids_file`. If no local metadata is present, you can list only the LabelHand GCS objects:

```bash
python scripts/01_make_small_split.py --n_train 10 --n_val 5 --n_test 5 --allow_gcs_list --overwrite
```

The downloader does not rsync or copy the full bucket:

```bash
python scripts/02_download_sample.py --split_dir outputs/splits --dry_run
python scripts/02_download_sample.py --split_dir outputs/splits
```

## Debug Run

Use this first to validate the pipeline on a small real subset:

```bash
python scripts/01_make_small_split.py --n_train 10 --n_val 5 --n_test 5 --seed 42 --allow_gcs_list --overwrite
python scripts/02_download_sample.py --split_dir outputs/splits --max_chips 20
python scripts/03_preprocess.py --overwrite
python scripts/04_train_segmentation.py --model all --debug --overwrite
python scripts/05_eval_segmentation.py --overwrite
python scripts/06_build_rl_cache.py --mc_passes 2 --overwrite
python scripts/07_train_rl.py --agent ppo --use_uncertainty true --debug --overwrite
python scripts/07_train_rl.py --agent ppo --use_uncertainty false --debug --overwrite
python scripts/08_eval_policies.py --episodes 5 --overwrite
python scripts/09_make_figures_tables.py --overwrite
```

## Final Small-Data Run

```bash
bash scripts/run_all.sh
```

For a broader PPO reward and budget sweep, add `--sweep_reward_grid` and optionally `--max_trials` to `07_train_rl.py`. Ablation checkpoints can be trained with:

```bash
python scripts/07_train_rl.py --agent ppo --use_uncertainty true --include_cloud false
python scripts/07_train_rl.py --agent ppo --use_uncertainty true --include_fusion_action false
```

## Expected Outputs

```text
outputs/splits/
outputs/checkpoints/
  sar_unet_best.pt
  optical_unet_best.pt
  fusion_unet_best.pt
  ppo_best.zip
  ppo_no_uncertainty_best.zip
outputs/predictions/
outputs/rl_cache/
outputs/results/
  segmentation_val_results.csv
  segmentation_test_results.csv
  segmentation_per_chip.csv
  segmentation_summary.csv
  final_policy_comparison.csv
  final_policy_comparison_latex.txt
  ablation_table.csv
  experiment_report.md
outputs/figures/
```

## Sen1Floods11 Citation

Please cite Sen1Floods11 when using this experiment. The dataset was introduced for global flood detection from Sentinel-1/2 imagery with hand-labeled flood masks. Follow the official Sen1Floods11 citation guidance from the dataset authors or dataset page used in your manuscript.

## Limitation

The RL environment is a cache-based simulator built from real model predictions and real labels. It is suitable for small-data active-observation policy experiments, but it is not a full orbital simulator, communications simulator, or operational flood mapping system.
