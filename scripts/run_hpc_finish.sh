#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg

VENV_DIR="${ACTIVEEO_VENV_DIR:-$HOME/.venvs/activeeo-flood-lite}"
PPO_STEPS="${ACTIVEEO_PPO_STEPS:-100000}"
SEG_EPOCHS="${ACTIVEEO_SEG_EPOCHS:-60}"
SEG_BATCH_SIZE="${ACTIVEEO_SEG_BATCH_SIZE:-8}"
EVAL_EPISODES="${ACTIVEEO_EVAL_EPISODES:-100}"

echo "===== ActiveEO-Flood-Lite finish/resume job ====="
date
hostname
pwd

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "Missing virtual environment: $VENV_DIR" >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python - <<'PY'
import importlib
for name in ["torch", "rasterio", "segmentation_models_pytorch", "gymnasium", "stable_baselines3", "sb3_contrib"]:
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
PY

mkdir -p outputs/results outputs/checkpoints outputs/rl_cache

if [ -f outputs/results/final_policy_comparison.csv ] && [ -f outputs/results/experiment_report.md ]; then
  echo "Final comparison and report already exist; nothing to resume."
  exit 0
fi

if [ ! -f outputs/splits/train_ids.txt ] || [ ! -f outputs/splits/val_ids.txt ] || [ ! -f outputs/splits/test_ids.txt ]; then
  python scripts/01_make_small_split.py --n_train 120 --n_val 40 --n_test 40 --seed 42 --overwrite
fi

if [ "$(find data/processed -type f -name '*.npz' 2>/dev/null | wc -l)" -lt 200 ]; then
  python scripts/03_preprocess.py --overwrite
fi

for model in sar optical fusion; do
  if [ ! -f "outputs/checkpoints/${model}_unet_best.pt" ]; then
    python scripts/04_train_segmentation.py --model "$model" --epochs "$SEG_EPOCHS" --batch_size "$SEG_BATCH_SIZE" --overwrite
  fi
done

if [ ! -f outputs/results/segmentation_summary.csv ]; then
  python scripts/05_eval_segmentation.py --batch_size "$SEG_BATCH_SIZE" --overwrite
fi

if [ ! -f outputs/rl_cache/train_cache.csv ] || [ ! -f outputs/rl_cache/val_cache.csv ] || [ ! -f outputs/rl_cache/test_cache.csv ]; then
  python scripts/06_build_rl_cache.py --mc_passes 8 --overwrite
fi

if [ ! -f outputs/checkpoints/ppo_best.zip ]; then
  python scripts/07_train_rl.py --agent ppo --use_uncertainty true --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
fi
if [ ! -f outputs/checkpoints/ppo_no_uncertainty_best.zip ]; then
  python scripts/07_train_rl.py --agent ppo --use_uncertainty false --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
fi
if [ ! -f outputs/checkpoints/ppo_no_cloud_best.zip ]; then
  python scripts/07_train_rl.py --agent ppo --use_uncertainty true --include_cloud false --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
fi
if [ ! -f outputs/checkpoints/ppo_no_fusion_best.zip ]; then
  python scripts/07_train_rl.py --agent ppo --use_uncertainty true --include_fusion_action false --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
fi

python scripts/08_eval_policies.py --episodes "$EVAL_EPISODES" --overwrite
python scripts/09_make_figures_tables.py --overwrite

echo "===== ActiveEO-Flood-Lite finish/resume complete ====="
date
