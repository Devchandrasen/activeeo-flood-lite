#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from _common import resolve_path
from activeeo.data.sen1floods11 import find_raw_file
from activeeo.data.transforms import crop_or_resize_image, normalize_s1, select_s2_bands
from activeeo.utils.io import load_yaml, read_ids, save_run_config
from activeeo.utils.logging import get_logger, setup_logging


LOGGER = get_logger("preprocess")


def read_raster(path: Path) -> tuple[np.ndarray, tuple[str | None, ...]]:
    with rasterio.open(path) as src:
        arr = src.read()
        descriptions = src.descriptions
    return arr, descriptions


def process_chip(chip_id: str, raw_root: Path, size: int, s1_clip: tuple[float, float], s2_scale: float) -> dict[str, object]:
    s1_path = find_raw_file(raw_root, "S1Hand", chip_id)
    s2_path = find_raw_file(raw_root, "S2Hand", chip_id)
    label_path = find_raw_file(raw_root, "LabelHand", chip_id)
    if s1_path is None or s2_path is None or label_path is None:
        missing = [name for name, path in [("S1Hand", s1_path), ("S2Hand", s2_path), ("LabelHand", label_path)] if path is None]
        raise FileNotFoundError(f"{chip_id}: missing {missing}")

    s1_raw, _ = read_raster(s1_path)
    s2_raw, s2_desc = read_raster(s2_path)
    label_raw, _ = read_raster(label_path)

    s1 = crop_or_resize_image(normalize_s1(s1_raw, s1_clip), size, order=1).astype(np.float32)
    s2 = crop_or_resize_image(select_s2_bands(s2_raw, s2_desc, s2_scale), size, order=1).astype(np.float32)
    label = label_raw[0] if label_raw.ndim == 3 else label_raw
    label = crop_or_resize_image(label, size, order=0).astype(np.int16)
    label = np.where(np.isin(label, [0, 1, -1]), label, -1).astype(np.int16)
    valid_mask = label != -1
    fusion = np.concatenate([s1, s2], axis=0).astype(np.float32)
    cloud_invalid_fraction = float((label == -1).mean())
    return {
        "s1": s1,
        "s2": s2,
        "fusion": fusion,
        "label": label,
        "valid_mask": valid_mask,
        "cloud_invalid_fraction": cloud_invalid_fraction,
        "s1_path": str(s1_path),
        "s2_path": str(s2_path),
        "label_path": str(label_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess selected Sen1Floods11 chips to NPZ tensors.")
    parser.add_argument("--config", default="configs/data_small.yaml")
    parser.add_argument("--split_dir", default=None)
    parser.add_argument("--raw_root", default=None)
    parser.add_argument("--processed_root", default=None)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--skip_missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_yaml(resolve_path(args.config))
    split_dir = resolve_path(args.split_dir or cfg["paths"]["split_dir"])
    raw_root = resolve_path(args.raw_root or cfg["paths"]["raw_root"])
    processed_root = resolve_path(args.processed_root or cfg["paths"]["processed_root"])
    size = args.size if args.size is not None else int(cfg["preprocess"]["size"])
    s1_clip = tuple(float(x) for x in cfg["preprocess"].get("s1_clip_db", [-30.0, 5.0]))
    s2_scale = float(cfg["preprocess"].get("s2_scale", 10000.0))

    rows: list[dict[str, object]] = []
    for split in ("train", "val", "test", "unseen_event"):
        id_path = split_dir / f"{split}_ids.txt"
        if not id_path.exists():
            continue
        out_dir = processed_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for chip_id in read_ids(id_path):
            out_path = out_dir / f"{chip_id}.npz"
            if out_path.exists() and not args.overwrite:
                LOGGER.info("Skipping existing %s", out_path)
                continue
            try:
                processed = process_chip(chip_id, raw_root, size, s1_clip, s2_scale)
            except FileNotFoundError:
                if args.skip_missing:
                    LOGGER.warning("Skipping missing chip %s", chip_id)
                    continue
                raise
            np.savez_compressed(
                out_path,
                s1=processed["s1"],
                s2=processed["s2"],
                fusion=processed["fusion"],
                label=processed["label"],
                valid_mask=processed["valid_mask"],
                cloud_invalid_fraction=np.float32(processed["cloud_invalid_fraction"]),
            )
            label = processed["label"]
            valid = processed["valid_mask"]
            rows.append(
                {
                    "split": split,
                    "chip_id": chip_id,
                    "cloud_invalid_fraction": processed["cloud_invalid_fraction"],
                    "valid_fraction": float(valid.mean()),
                    "flood_fraction_valid": float(((label == 1) & valid).sum() / max(valid.sum(), 1)),
                    "out_path": str(out_path),
                }
            )
    if not rows:
        raise RuntimeError("No chips were preprocessed.")
    results_dir = resolve_path("outputs/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "preprocessing_summary.csv"
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(f"{summary_path} exists. Pass --overwrite to replace it.")
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    save_run_config(resolve_path(args.config), results_dir, "data_preprocess_used.yaml", overwrite=args.overwrite)
    LOGGER.info("Saved %d processed chips and %s", len(rows), summary_path)


if __name__ == "__main__":
    main()
