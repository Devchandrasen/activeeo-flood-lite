from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from activeeo.data.transforms import random_augment

Modality = Literal["sar", "optical", "fusion"]


def find_raw_file(raw_root: str | Path, folder: str, chip_id: str) -> Path | None:
    root = Path(raw_root) / folder
    if not root.exists():
        return None
    candidates = [
        root / f"{chip_id}.tif",
        root / f"{chip_id}.tiff",
        root / f"{chip_id}_{folder}.tif",
        root / f"{chip_id}-{folder}.tif",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(root.glob(f"*{chip_id}*.tif*"))
    return matches[0] if matches else None


def list_processed_files(processed_root: str | Path, split: str) -> list[Path]:
    return sorted((Path(processed_root) / split).glob("*.npz"))


class FloodNPZDataset(Dataset):
    def __init__(
        self,
        processed_root: str | Path,
        split: str,
        modality: Modality,
        augment: bool = False,
        seed: int = 0,
        sar_noise_std: float = 0.0,
    ) -> None:
        self.processed_root = Path(processed_root)
        self.split = split
        self.modality = modality
        self.augment = augment
        self.seed = seed
        self.sar_noise_std = sar_noise_std
        self.files = list_processed_files(processed_root, split)
        if not self.files:
            raise FileNotFoundError(f"No .npz files found under {self.processed_root / split}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        path = self.files[idx]
        key = {"sar": "s1", "optical": "s2", "fusion": "fusion"}[self.modality]
        with np.load(path) as data:
            x = data[key].astype(np.float32)
            label = data["label"].astype(np.int16)
            valid = data["valid_mask"].astype(bool)

        y = (label == 1).astype(np.float32)[None, ...]
        mask = valid.astype(np.float32)[None, ...]
        if self.augment:
            rng = np.random.default_rng(self.seed + idx * 1009)
            noise = self.sar_noise_std if self.modality == "sar" else 0.0
            x, y, mask = random_augment(x, y, mask, rng, noise_std=noise)

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)).float(),
            "y": torch.from_numpy(np.ascontiguousarray(y)).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).float(),
            "chip_id": path.stem,
        }


def modality_channels(modality: Modality) -> int:
    return {"sar": 2, "optical": 6, "fusion": 8}[modality]
