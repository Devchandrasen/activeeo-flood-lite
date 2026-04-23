from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_bar_with_error(
    labels: list[str],
    means: list[float],
    stds: list[float],
    ylabel: str,
    title: str,
    path: str | Path,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.1), 4.2))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, color="#3b7a57", edgecolor="#1f2933", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_qualitative_panel(
    panels: list[tuple[str, np.ndarray]],
    path: str | Path,
    cmap: str = "viridis",
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0))
    if n == 1:
        axes = [axes]
    for ax, (title, image) in zip(axes, panels):
        if image.ndim == 3:
            img = np.moveaxis(image, 0, -1) if image.shape[0] in {1, 2, 3, 6, 8} else image
            ax.imshow(np.clip(img[..., :3], 0, 1))
        else:
            ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
