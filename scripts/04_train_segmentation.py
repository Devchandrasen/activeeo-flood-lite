#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from _common import device_from_arg, resolve_path, upsert_csv
from activeeo.data.sen1floods11 import FloodNPZDataset, modality_channels
from activeeo.models.losses import combined_loss
from activeeo.models.metrics import aggregate_metric_rows, binary_metrics, tune_threshold
from activeeo.models.unet import build_unet
from activeeo.utils.io import load_yaml, save_run_config
from activeeo.utils.logging import get_logger, setup_logging
from activeeo.utils.seed import set_seed


LOGGER = get_logger("train_segmentation")


def make_loader(
    processed_root: Path,
    split: str,
    modality: str,
    batch_size: int,
    augment: bool,
    seed: int,
    sar_noise_std: float,
    num_workers: int,
) -> DataLoader:
    ds = FloodNPZDataset(
        processed_root=processed_root,
        split=split,
        modality=modality,  # type: ignore[arg-type]
        augment=augment,
        seed=seed,
        sar_noise_std=sar_noise_std,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=augment, num_workers=num_workers, pin_memory=torch.cuda.is_available())


def forward_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]:
    model.eval()
    probs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    chip_ids: list[str] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            logits = model(x)
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            y = batch["y"].numpy()
            mask = batch["mask"].numpy()
            ids = list(batch["chip_id"])
            for i, chip_id in enumerate(ids):
                probs.append(prob[i, 0])
                targets.append(y[i, 0])
                masks.append(mask[i, 0].astype(bool))
                chip_ids.append(str(chip_id))
    return probs, targets, masks, chip_ids


def evaluate_probs(
    probs: list[np.ndarray],
    targets: list[np.ndarray],
    masks: list[np.ndarray],
    chip_ids: list[str],
    threshold: float,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for chip_id, prob, target, mask in zip(chip_ids, probs, targets, masks):
        metrics = binary_metrics(prob >= threshold, target == 1, mask)
        rows.append({"chip_id": chip_id, **metrics})
    return rows


def train_setting(
    modality: str,
    lr: float,
    loss_mode: str,
    cfg: dict,
    processed_root: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], float]:
    set_seed(seed)
    aug = cfg.get("augmentation", {})
    num_workers = int(cfg.get("num_workers", 0))
    sar_noise_std = float(aug.get("sar_noise_std", 0.0))
    train_loader = make_loader(processed_root, "train", modality, batch_size, True, seed, sar_noise_std, num_workers)
    val_loader = make_loader(processed_root, "val", modality, batch_size, False, seed, 0.0, num_workers)
    model_cfg = cfg.get("model", {})
    model = build_unet(
        in_channels=modality_channels(modality),  # type: ignore[arg-type]
        encoder=model_cfg.get("encoder", "resnet18"),
        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get("optimizer", {}).get("weight_decay", 1e-4)))
    patience = int(cfg.get("patience", 10))
    best_state = copy.deepcopy(model.state_dict())
    best_val_iou = -1.0
    stale = 0

    for epoch in range(epochs):
        model.train()
        losses: list[float] = []
        for batch in tqdm(train_loader, desc=f"{modality} lr={lr:g} {loss_mode} epoch={epoch+1}", leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = combined_loss(logits, y, mask, mode=loss_mode)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        probs, targets, masks, ids = forward_probs(model, val_loader, device)
        val_rows = evaluate_probs(probs, targets, masks, ids, threshold=0.5)
        val_iou = float(aggregate_metric_rows(val_rows).iloc[0]["iou_mean"])
        LOGGER.info(
            "%s lr=%g loss=%s epoch=%d train_loss=%.4f val_iou@0.5=%.4f",
            modality,
            lr,
            loss_mode,
            epoch + 1,
            float(np.mean(losses)) if losses else 0.0,
            val_iou,
        )
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                LOGGER.info("Early stopping %s lr=%g loss=%s at epoch %d", modality, lr, loss_mode, epoch + 1)
                break
    return best_state, best_val_iou


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAR, optical, or fusion flood segmentation U-Net.")
    parser.add_argument("--config", default="configs/segmentation.yaml")
    parser.add_argument("--data_config", default="configs/data_small.yaml")
    parser.add_argument("--processed_root", default=None)
    parser.add_argument("--model", choices=["sar", "optical", "fusion", "all"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr_grid", nargs="*", type=float, default=None)
    parser.add_argument("--loss_grid", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_yaml(resolve_path(args.config))
    data_cfg = load_yaml(resolve_path(args.data_config))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)
    device = device_from_arg(args.device or cfg.get("device", "auto"))
    processed_root = resolve_path(args.processed_root or data_cfg["paths"]["processed_root"])
    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 60))
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get("batch_size", 4))
    lr_grid = args.lr_grid if args.lr_grid else [float(x) for x in cfg.get("lr_grid", [1e-3, 3e-4, 1e-4])]
    loss_grid = args.loss_grid if args.loss_grid else list(cfg.get("loss_grid", ["bce_dice"]))
    if args.debug:
        epochs = min(epochs, 2)
        lr_grid = lr_grid[:1]
        loss_grid = loss_grid[:1]
        batch_size = min(batch_size, 2)

    modalities = ["sar", "optical", "fusion"] if args.model == "all" else [args.model]
    thresholds = [float(x) for x in cfg.get("thresholds", [0.5])]
    checkpoints_dir = resolve_path("outputs/checkpoints")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir = resolve_path("outputs/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    for modality in modalities:
        ckpt_path = checkpoints_dir / f"{modality}_unet_best.pt"
        if ckpt_path.exists() and not args.overwrite:
            raise FileExistsError(f"{ckpt_path} exists. Pass --overwrite to retrain.")
        best: dict[str, object] | None = None
        for lr in lr_grid:
            for loss_mode in loss_grid:
                state, _ = train_setting(modality, lr, loss_mode, cfg, processed_root, device, epochs, batch_size, seed)
                model_cfg = cfg.get("model", {})
                model = build_unet(
                    in_channels=modality_channels(modality),  # type: ignore[arg-type]
                    encoder=model_cfg.get("encoder", "resnet18"),
                    encoder_weights=None,
                    dropout=float(model_cfg.get("dropout", 0.1)),
                ).to(device)
                model.load_state_dict(state)
                val_loader = make_loader(processed_root, "val", modality, batch_size, False, seed, 0.0, int(cfg.get("num_workers", 0)))
                probs, targets, masks, chip_ids = forward_probs(model, val_loader, device)
                threshold, threshold_df = tune_threshold(probs, targets, masks, thresholds, metric="iou")
                val_rows = evaluate_probs(probs, targets, masks, chip_ids, threshold)
                val_summary = aggregate_metric_rows(val_rows).iloc[0].to_dict()
                candidate = {
                    "state_dict": state,
                    "threshold": threshold,
                    "val_summary": val_summary,
                    "lr": lr,
                    "loss_mode": loss_mode,
                    "threshold_df": threshold_df,
                }
                if best is None or float(val_summary["iou_mean"]) > float(best["val_summary"]["iou_mean"]):  # type: ignore[index]
                    best = candidate

        assert best is not None
        ckpt = {
            "state_dict": best["state_dict"],
            "modality": modality,
            "in_channels": modality_channels(modality),  # type: ignore[arg-type]
            "threshold": best["threshold"],
            "best_lr": best["lr"],
            "loss_mode": best["loss_mode"],
            "seed": seed,
            "config": cfg,
        }
        torch.save(ckpt, ckpt_path)

        model_cfg = cfg.get("model", {})
        model = build_unet(
            in_channels=modality_channels(modality),  # type: ignore[arg-type]
            encoder=model_cfg.get("encoder", "resnet18"),
            encoder_weights=None,
            dropout=float(model_cfg.get("dropout", 0.1)),
        ).to(device)
        model.load_state_dict(best["state_dict"])  # type: ignore[arg-type]
        threshold = float(best["threshold"])

        val_loader = make_loader(processed_root, "val", modality, batch_size, False, seed, 0.0, int(cfg.get("num_workers", 0)))
        val_probs, val_targets, val_masks, val_ids = forward_probs(model, val_loader, device)
        val_rows = evaluate_probs(val_probs, val_targets, val_masks, val_ids, threshold)
        val_summary = aggregate_metric_rows(val_rows).iloc[0].to_dict()
        val_summary.update({"model": modality, "threshold": threshold, "best_lr": best["lr"], "loss_mode": best["loss_mode"]})
        upsert_csv(results_dir / "segmentation_val_results.csv", [val_summary], ["model"], overwrite=args.overwrite)

        test_loader = make_loader(processed_root, "test", modality, batch_size, False, seed, 0.0, int(cfg.get("num_workers", 0)))
        test_probs, test_targets, test_masks, test_ids = forward_probs(model, test_loader, device)
        test_rows = evaluate_probs(test_probs, test_targets, test_masks, test_ids, threshold)
        test_summary = aggregate_metric_rows(test_rows).iloc[0].to_dict()
        test_summary.update({"model": modality, "threshold": threshold, "best_lr": best["lr"], "loss_mode": best["loss_mode"]})
        upsert_csv(results_dir / "segmentation_test_results.csv", [test_summary], ["model"], overwrite=args.overwrite)
        config_copy = results_dir / "segmentation_used.yaml"
        if args.overwrite or not config_copy.exists():
            save_run_config(resolve_path(args.config), results_dir, "segmentation_used.yaml", overwrite=args.overwrite)
        LOGGER.info("Saved %s and validation/test summaries for %s", ckpt_path, modality)


if __name__ == "__main__":
    main()
