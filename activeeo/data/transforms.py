from __future__ import annotations

from typing import Sequence

import numpy as np
from skimage.transform import resize


def normalize_s1(s1: np.ndarray, clip_db: tuple[float, float] = (-30.0, 5.0)) -> np.ndarray:
    x = np.asarray(s1, dtype=np.float32)
    x = np.nan_to_num(x, nan=clip_db[0], posinf=clip_db[1], neginf=clip_db[0])
    if x.ndim == 2:
        x = x[None, ...]
    if x.shape[0] < 2:
        raise ValueError(f"Expected at least 2 SAR bands, got shape {x.shape}")
    x = x[:2]
    x = np.clip(x, clip_db[0], clip_db[1])
    return ((x - clip_db[0]) / (clip_db[1] - clip_db[0])).astype(np.float32)


def select_s2_bands(s2: np.ndarray, descriptions: Sequence[str] | None = None, scale: float = 10000.0) -> np.ndarray:
    x = np.asarray(s2, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=scale, neginf=0.0)
    if x.ndim == 2:
        x = x[None, ...]

    selected: list[int] | None = None
    if descriptions:
        wanted = {
            "blue": ("b2", "blue"),
            "green": ("b3", "green"),
            "red": ("b4", "red"),
            "nir": ("b8", "nir"),
            "swir1": ("b11", "swir1"),
            "swir2": ("b12", "swir2"),
        }
        desc = [str(d).lower() for d in descriptions]
        idxs: list[int] = []
        for _, aliases in wanted.items():
            match = None
            for i, d in enumerate(desc):
                if any(alias in d for alias in aliases):
                    match = i
                    break
            if match is not None:
                idxs.append(match)
        if len(idxs) == 6:
            selected = idxs

    if selected is None:
        if x.shape[0] >= 13:
            selected = [1, 2, 3, 7, 11, 12]
        elif x.shape[0] >= 12:
            selected = [1, 2, 3, 7, 10, 11]
        elif x.shape[0] >= 6:
            selected = list(range(6))
        else:
            raise ValueError(f"Expected at least 6 optical bands, got shape {x.shape}")

    out = x[selected]
    if np.max(out) > 2.0:
        out = out / float(scale)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def crop_or_resize_image(x: np.ndarray, size: int, order: int = 1) -> np.ndarray:
    """Center-crop when possible, otherwise resize to [C, size, size] or [size, size]."""
    arr = np.asarray(x)
    has_channel = arr.ndim == 3
    if has_channel:
        c, h, w = arr.shape
    else:
        h, w = arr.shape
    if h >= size and w >= size:
        top = (h - size) // 2
        left = (w - size) // 2
        if has_channel:
            return arr[:, top : top + size, left : left + size]
        return arr[top : top + size, left : left + size]

    if has_channel:
        resized = [
            resize(arr[i], (size, size), order=order, preserve_range=True, anti_aliasing=(order > 0))
            for i in range(arr.shape[0])
        ]
        return np.stack(resized).astype(arr.dtype)
    return resize(arr, (size, size), order=order, preserve_range=True, anti_aliasing=False).astype(arr.dtype)


def random_augment(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    rotate90: bool = True,
    hflip: bool = True,
    vflip: bool = True,
    noise_std: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if hflip and rng.random() < 0.5:
        x = x[..., ::-1]
        y = y[..., ::-1]
        mask = mask[..., ::-1]
    if vflip and rng.random() < 0.5:
        x = x[..., ::-1, :]
        y = y[..., ::-1, :]
        mask = mask[..., ::-1, :]
    if rotate90:
        k = int(rng.integers(0, 4))
        if k:
            x = np.rot90(x, k, axes=(-2, -1))
            y = np.rot90(y, k, axes=(-2, -1))
            mask = np.rot90(mask, k, axes=(-2, -1))
    if noise_std > 0:
        x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)
        x = np.clip(x, 0.0, 1.0)
    return np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(mask)
