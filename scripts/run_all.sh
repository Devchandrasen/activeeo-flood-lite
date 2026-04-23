#!/usr/bin/env bash
set -euo pipefail

python scripts/00_check_env.py
python scripts/01_make_small_split.py --n_train 120 --n_val 40 --n_test 40 --seed 42
python scripts/02_download_sample.py --split_dir outputs/splits
python scripts/03_preprocess.py
python scripts/04_train_segmentation.py --model sar
python scripts/04_train_segmentation.py --model optical
python scripts/04_train_segmentation.py --model fusion
python scripts/05_eval_segmentation.py
python scripts/06_build_rl_cache.py
python scripts/07_train_rl.py --agent ppo --use_uncertainty true
python scripts/07_train_rl.py --agent ppo --use_uncertainty false
python scripts/08_eval_policies.py
python scripts/09_make_figures_tables.py
