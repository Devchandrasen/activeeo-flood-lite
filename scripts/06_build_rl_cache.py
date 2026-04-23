#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from _common import device_from_arg, resolve_path
from activeeo.data.sen1floods11 import modality_channels
from activeeo.models.metrics import binary_metrics
from activeeo.models.uncertainty import mc_dropout_predict
from activeeo.models.unet import build_unet
from activeeo.utils.io import check_overwrite, load_yaml, save_run_config
from activeeo.utils.logging import get_logger, setup_logging


LOGGER = get_logger("build_rl_cache")


def load_model(checkpoint: Path, device: torch.device) -> tuple[str, torch.nn.Module, float]:
    ckpt = torch.load(checkpoint, map_location=device)
    modality = ckpt["modality"]
    model_cfg = ckpt.get("config", {}).get("model", {})
    model = build_unet(
        in_channels=int(ckpt.get("in_channels", modality_channels(modality))),
        encoder=model_cfg.get("encoder", "resnet18"),
        encoder_weights=None,
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return modality, model, float(ckpt.get("threshold", 0.5))


def cache_split(
    split: str,
    processed_root: Path,
    models: dict[str, tuple[torch.nn.Module, float]],
    device: torch.device,
    mc_passes: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    files = sorted((processed_root / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No processed files found under {processed_root / split}")
    for path in tqdm(files, desc=f"cache {split}"):
        with np.load(path) as data:
            label = data["label"].astype(np.int16)
            valid = data["valid_mask"].astype(bool)
            row: dict[str, object] = {
                "split": split,
                "chip_id": path.stem,
                "cloud_invalid_fraction": float(np.asarray(data["cloud_invalid_fraction"]).item()),
                "true_flood_fraction": float(((label == 1) & valid).sum() / max(valid.sum(), 1)),
            }
            pred_fracs: list[float] = []
            for modality, (model, threshold) in models.items():
                key = {"sar": "s1", "optical": "s2", "fusion": "fusion"}[modality]
                x = torch.from_numpy(data[key][None].astype(np.float32)).float().to(device)
                unc = mc_dropout_predict(model, x, passes=mc_passes, valid_mask=valid)
                prob = unc["mean_prediction"]  # type: ignore[assignment]
                metrics = binary_metrics(np.asarray(prob) >= threshold, label == 1, valid)
                pred_frac = float((np.asarray(prob)[valid] >= threshold).mean()) if valid.any() else 0.0
                pred_fracs.append(pred_frac)
                row[f"{modality}_iou"] = metrics["iou"]
                row[f"{modality}_f1"] = metrics["f1"]
                row[f"{modality}_precision"] = metrics["precision"]
                row[f"{modality}_recall"] = metrics["recall"]
                row[f"{modality}_uncertainty"] = float(unc["tile_uncertainty"])
                row[f"{modality}_predicted_flood_fraction"] = pred_frac
            row["predicted_flood_fraction"] = float(np.mean(pred_fracs)) if pred_fracs else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-chip RL simulator caches from segmentation checkpoints.")
    parser.add_argument("--data_config", default="configs/data_small.yaml")
    parser.add_argument("--seg_config", default="configs/segmentation.yaml")
    parser.add_argument("--processed_root", default=None)
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--out_dir", default="outputs/rl_cache")
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    parser.add_argument("--mc_passes", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    data_cfg = load_yaml(resolve_path(args.data_config))
    seg_cfg = load_yaml(resolve_path(args.seg_config))
    processed_root = resolve_path(args.processed_root or data_cfg["paths"]["processed_root"])
    device = device_from_arg(args.device or seg_cfg.get("device", "auto"))
    checkpoint_dir = resolve_path(args.checkpoint_dir)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, tuple[torch.nn.Module, float]] = {}
    for modality in ("sar", "optical", "fusion"):
        ckpt = checkpoint_dir / f"{modality}_unet_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        loaded_modality, model, threshold = load_model(ckpt, device)
        models[loaded_modality] = (model, threshold)

    for split in args.splits:
        out_path = out_dir / f"{split}_cache.csv"
        check_overwrite(out_path, args.overwrite)
        cache = cache_split(split, processed_root, models, device, args.mc_passes)
        cache.to_csv(out_path, index=False)
        LOGGER.info("Saved %s with %d rows", out_path, len(cache))
    config_copy = out_dir / "rl_cache_used.yaml"
    if args.overwrite or not config_copy.exists():
        save_run_config(resolve_path(args.seg_config), out_dir, "rl_cache_used.yaml", overwrite=args.overwrite)


if __name__ == "__main__":
    main()
