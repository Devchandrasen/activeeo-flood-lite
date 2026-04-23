from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value}")


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def device_from_arg(device: str):
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            try:
                torch.zeros(1, device="cuda")
                return torch.device("cuda")
            except Exception:
                return torch.device("cpu")
        return torch.device("cpu")
    return torch.device(device)


def upsert_csv(path: str | Path, rows: list[dict], key_cols: list[str], overwrite: bool = False) -> None:
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        if key_cols and all(col in old.columns for col in key_cols):
            old_keys = set(map(tuple, old[key_cols].astype(str).to_numpy()))
            new_keys = set(map(tuple, new[key_cols].astype(str).to_numpy()))
            overlap = old_keys & new_keys
            if overlap and not overwrite:
                raise FileExistsError(f"{out} already contains rows for keys {sorted(overlap)[:5]}. Pass --overwrite.")
            if overlap:
                mask = old[key_cols].astype(str).apply(tuple, axis=1).isin(overlap)
                old = old.loc[~mask]
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    combined.to_csv(out, index=False)
