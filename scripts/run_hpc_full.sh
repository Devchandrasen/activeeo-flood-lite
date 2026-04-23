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
DOWNLOAD_WORKERS="${ACTIVEEO_DOWNLOAD_WORKERS:-12}"

echo "===== ActiveEO-Flood-Lite HPC run ====="
date
hostname
pwd
mkdir -p outputs/results

if [ -f /home/soft/anaconda3/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  source /home/soft/anaconda3/etc/profile.d/conda.sh
fi
module load cuda 2>/dev/null || true

if [ ! -x "$VENV_DIR/bin/python" ]; then
  python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

NEED_INSTALL=0
python - <<'PY' || NEED_INSTALL=1
import importlib
for name in [
    "torch",
    "torchvision",
    "rasterio",
    "segmentation_models_pytorch",
    "gymnasium",
    "stable_baselines3",
    "sb3_contrib",
]:
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
import torch
print("torch cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda device 0:", torch.cuda.get_device_name(0))
PY

if [ "$NEED_INSTALL" -eq 1 ]; then
  python -m pip install --upgrade pip wheel setuptools
  python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision
  python -m pip install \
    segmentation-models-pytorch \
    rasterio \
    numpy \
    pandas \
    scikit-learn \
    scikit-image \
    matplotlib \
    tqdm \
    pyyaml \
    gymnasium \
    stable-baselines3 \
    sb3-contrib \
    tensorboard \
    pytest
  python -m pip install geopandas || echo "Optional dependency geopandas failed to install; continuing."
fi

python - <<'PY'
import importlib
for name in [
    "torch",
    "torchvision",
    "rasterio",
    "segmentation_models_pytorch",
    "gymnasium",
    "stable_baselines3",
    "sb3_contrib",
]:
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
import torch
print("torch cuda build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("cuda device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda device 0:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true
python -m pip freeze | tee outputs/results/hpc_env_freeze.txt >/dev/null

if [ "${ACTIVEEO_SETUP_ONLY:-0}" = "1" ]; then
  echo "ACTIVEEO_SETUP_ONLY=1; environment setup complete."
  exit 0
fi

python -m pytest -q
python scripts/00_check_env.py

python scripts/01_make_small_split.py --n_train 120 --n_val 40 --n_test 40 --seed 42 --overwrite
python scripts/02_download_sample.py --split_dir outputs/splits --workers "$DOWNLOAD_WORKERS"
if find data/sen1floods11_small -type f -size 0 | grep -q .; then
  echo "Found zero-byte downloaded files; aborting before preprocessing." >&2
  find data/sen1floods11_small -type f -size 0 >&2
  exit 2
fi
python scripts/03_preprocess.py --overwrite

python scripts/04_train_segmentation.py --model sar --epochs "$SEG_EPOCHS" --batch_size "$SEG_BATCH_SIZE" --overwrite
python scripts/04_train_segmentation.py --model optical --epochs "$SEG_EPOCHS" --batch_size "$SEG_BATCH_SIZE" --overwrite
python scripts/04_train_segmentation.py --model fusion --epochs "$SEG_EPOCHS" --batch_size "$SEG_BATCH_SIZE" --overwrite
python scripts/05_eval_segmentation.py --batch_size "$SEG_BATCH_SIZE" --overwrite

python scripts/06_build_rl_cache.py --mc_passes 8 --overwrite

python scripts/07_train_rl.py --agent ppo --use_uncertainty true --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
python scripts/07_train_rl.py --agent ppo --use_uncertainty false --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
python scripts/07_train_rl.py --agent ppo --use_uncertainty true --include_cloud false --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite
python scripts/07_train_rl.py --agent ppo --use_uncertainty true --include_fusion_action false --budget 20 --reward_alpha 10 --reward_cost_gamma 0.2 --total_timesteps "$PPO_STEPS" --overwrite

python scripts/08_eval_policies.py --episodes "$EVAL_EPISODES" --overwrite
python scripts/09_make_figures_tables.py --overwrite

echo "===== ActiveEO-Flood-Lite HPC run complete ====="
date
