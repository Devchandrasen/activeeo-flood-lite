from __future__ import annotations

import numpy as np
import pandas as pd


def binary_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    valid_mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> dict[str, float]:
    p = np.asarray(pred).astype(bool)
    t = np.asarray(target).astype(bool)
    if valid_mask is None:
        m = np.ones_like(t, dtype=bool)
    else:
        m = np.asarray(valid_mask).astype(bool)
    p = p[m]
    t = t[m]
    if p.size == 0:
        return {"iou": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0, "valid_pixels": 0.0}
    tp = float(np.logical_and(p, t).sum())
    fp = float(np.logical_and(p, ~t).sum())
    fn = float(np.logical_and(~p, t).sum())
    tn = float(np.logical_and(~p, ~t).sum())
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "valid_pixels": float(p.size),
    }


def aggregate_metric_rows(rows: list[dict[str, float | str]], group_cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c not in set(group_cols or []) and pd.api.types.is_numeric_dtype(df[c])]
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False)[metric_cols]
        mean = grouped.mean().add_suffix("_mean")
        std = grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
        return pd.concat([mean, std], axis=1).reset_index()
    data: dict[str, float] = {}
    for col in metric_cols:
        data[f"{col}_mean"] = float(df[col].mean())
        data[f"{col}_std"] = float(df[col].std(ddof=1)) if len(df) > 1 else 0.0
    return pd.DataFrame([data])


def tune_threshold(
    probabilities: list[np.ndarray],
    targets: list[np.ndarray],
    masks: list[np.ndarray],
    thresholds: list[float],
    metric: str = "iou",
) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, float]] = []
    for thr in thresholds:
        chip_metrics = [binary_metrics(prob >= thr, target == 1, mask) for prob, target, mask in zip(probabilities, targets, masks)]
        summary = aggregate_metric_rows(chip_metrics).iloc[0].to_dict()
        rows.append({"threshold": float(thr), **summary})
    df = pd.DataFrame(rows)
    best_idx = df[f"{metric}_mean"].idxmax()
    return float(df.loc[best_idx, "threshold"]), df
