#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from _common import device_from_arg, resolve_path
from activeeo.data.sen1floods11 import FloodNPZDataset, modality_channels
from activeeo.models.metrics import aggregate_metric_rows, binary_metrics
from activeeo.models.unet import build_unet
from activeeo.utils.io import check_overwrite, load_yaml
from activeeo.utils.logging import get_logger, setup_logging


LOGGER = get_logger("eval_segmentation")


def load_model(checkpoint: Path, device: torch.device) -> tuple[str, torch.nn.Module, float]:
    ckpt = torch.load(checkpoint, map_location=device)
    modality = ckpt["modality"]
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    model = build_unet(
        in_channels=int(ckpt.get("in_channels", modality_channels(modality))),
        encoder=model_cfg.get("encoder", "resnet18"),
        encoder_weights=None,
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return modality, model, float(ckpt.get("threshold", 0.5))


@torch.no_grad()
def eval_model(
    modality: str,
    model: torch.nn.Module,
    threshold: float,
    processed_root: Path,
    split: str,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, object]]:
    ds = FloodNPZDataset(processed_root, split, modality=modality, augment=False)  # type: ignore[arg-type]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    rows: list[dict[str, object]] = []
    for batch in loader:
        x = batch["x"].to(device)
        prob = torch.sigmoid(model(x)).cpu().numpy()
        y = batch["y"].numpy()
        mask = batch["mask"].numpy().astype(bool)
        for i, chip_id in enumerate(batch["chip_id"]):
            metrics = binary_metrics(prob[i, 0] >= threshold, y[i, 0] == 1, mask[i, 0])
            rows.append({"model": modality, "split": split, "chip_id": str(chip_id), "threshold": threshold, **metrics})
    return rows


@torch.no_grad()
def predict_npz(model: torch.nn.Module, arr: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(arr[None]).float().to(device)
    return torch.sigmoid(model(x)).cpu().numpy()[0, 0]


def save_examples(
    models: dict[str, tuple[torch.nn.Module, float]],
    processed_root: Path,
    device: torch.device,
    n_examples: int,
    out_dir: Path,
    overwrite: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((processed_root / "test").glob("*.npz"))[:n_examples]
    for path in files:
        out = out_dir / f"{path.stem}_example.png"
        check_overwrite(out, overwrite)
        with np.load(path) as data:
            s1 = data["s1"]
            s2 = data["s2"]
            label = data["label"]
            valid = data["valid_mask"].astype(bool)
            panels: list[tuple[str, np.ndarray]] = [
                ("SAR VV", s1[0]),
                ("Optical RGB", np.moveaxis(np.stack([s2[2], s2[1], s2[0]], axis=0), 0, -1)),
                ("Ground truth", np.where(valid, label == 1, np.nan)),
            ]
            for modality, (model, threshold) in models.items():
                key = {"sar": "s1", "optical": "s2", "fusion": "fusion"}[modality]
                prob = predict_npz(model, data[key].astype(np.float32), device)
                panels.append((f"{modality} pred", prob >= threshold))

        fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.0))
        for ax, (title, image) in zip(axes, panels):
            if image.ndim == 3:
                ax.imshow(np.clip(image, 0, 1))
            else:
                ax.imshow(image, cmap="viridis", vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out, dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained segmentation models on valid pixels.")
    parser.add_argument("--data_config", default="configs/data_small.yaml")
    parser.add_argument("--seg_config", default="configs/segmentation.yaml")
    parser.add_argument("--processed_root", default=None)
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "unseen_event"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--n_examples", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    data_cfg = load_yaml(resolve_path(args.data_config))
    seg_cfg = load_yaml(resolve_path(args.seg_config))
    processed_root = resolve_path(args.processed_root or data_cfg["paths"]["processed_root"])
    device = device_from_arg(args.device or seg_cfg.get("device", "auto"))
    batch_size = args.batch_size if args.batch_size is not None else int(seg_cfg.get("batch_size", 4))
    checkpoint_dir = resolve_path(args.checkpoint_dir)

    models: dict[str, tuple[torch.nn.Module, float]] = {}
    rows: list[dict[str, object]] = []
    for modality in ("sar", "optical", "fusion"):
        ckpt = checkpoint_dir / f"{modality}_unet_best.pt"
        if not ckpt.exists():
            LOGGER.warning("Skipping missing checkpoint %s", ckpt)
            continue
        loaded_modality, model, threshold = load_model(ckpt, device)
        models[loaded_modality] = (model, threshold)
        rows.extend(eval_model(loaded_modality, model, threshold, processed_root, args.split, batch_size, device))

    if not rows:
        raise RuntimeError("No segmentation checkpoints were found.")
    results_dir = resolve_path("outputs/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    per_chip = pd.DataFrame(rows)
    per_chip_path = results_dir / "segmentation_per_chip.csv"
    summary_path = results_dir / "segmentation_summary.csv"
    check_overwrite(per_chip_path, args.overwrite)
    check_overwrite(summary_path, args.overwrite)
    per_chip.to_csv(per_chip_path, index=False)
    summary = aggregate_metric_rows(rows, group_cols=["model", "split"])
    summary.to_csv(summary_path, index=False)
    save_examples(models, processed_root, device, args.n_examples, resolve_path("outputs/predictions"), args.overwrite)
    LOGGER.info("Saved %s, %s, and example prediction figures", per_chip_path, summary_path)


if __name__ == "__main__":
    main()
