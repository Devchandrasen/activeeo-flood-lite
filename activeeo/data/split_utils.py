from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


TIFF_SUFFIXES = (".tif", ".tiff", ".TIF", ".TIFF")


def chip_id_from_path(path: str | Path) -> str:
    name = Path(path).name
    for suffix in TIFF_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    for tag in ("_LabelHand", "_S1Hand", "_S2Hand", "-LabelHand", "-S1Hand", "-S2Hand"):
        name = name.replace(tag, "")
    return name


def infer_event(chip_id: str) -> str:
    tokens = re.split(r"[_\\-]", chip_id)
    if not tokens:
        return "unknown"
    event = tokens[0].strip()
    return event or "unknown"


def list_ids_from_label_dir(raw_root: str | Path) -> list[str]:
    label_dir = Path(raw_root) / "LabelHand"
    if not label_dir.exists():
        return []
    ids = [chip_id_from_path(p) for p in sorted(label_dir.glob("*.tif*"))]
    return sorted(set(ids))


def read_ids_from_metadata(metadata_dir: str | Path) -> pd.DataFrame:
    """Read chip IDs and optional events from common txt/csv metadata files."""
    root = Path(metadata_dir)
    records: list[dict[str, str]] = []
    if not root.exists():
        return pd.DataFrame(columns=["chip_id", "event"])

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".txt", ".csv", ".tsv"}:
            continue
        try:
            if path.suffix.lower() == ".csv":
                df = pd.read_csv(path)
            elif path.suffix.lower() == ".tsv":
                df = pd.read_csv(path, sep="\t")
            else:
                with path.open("r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                df = pd.DataFrame({"chip_id": [chip_id_from_path(line) for line in lines]})
        except Exception:
            continue

        lower_cols = {c.lower(): c for c in df.columns}
        id_col = None
        for candidate in ("chip_id", "chipid", "id", "image_id", "scene_id", "filename", "file"):
            if candidate in lower_cols:
                id_col = lower_cols[candidate]
                break
        if id_col is None and len(df.columns) == 1:
            id_col = df.columns[0]
        if id_col is None:
            continue

        event_col = None
        for candidate in ("event", "event_name", "flood_event", "location", "country"):
            if candidate in lower_cols:
                event_col = lower_cols[candidate]
                break
        for _, row in df.iterrows():
            chip_id = chip_id_from_path(str(row[id_col]))
            event = str(row[event_col]) if event_col is not None else infer_event(chip_id)
            if chip_id and chip_id.lower() != "nan":
                records.append({"chip_id": chip_id, "event": event})

    if not records:
        return pd.DataFrame(columns=["chip_id", "event"])
    out = pd.DataFrame(records).drop_duplicates("chip_id")
    out["event"] = out["event"].fillna("").replace("", pd.NA)
    out["event"] = out["event"].fillna(out["chip_id"].map(infer_event))
    return out.sort_values("chip_id").reset_index(drop=True)


def _can_stratify(events: list[str], n_train: int, n_val: int, n_test: int) -> bool:
    counts = Counter(events)
    if len(counts) < 2:
        return False
    if min(counts.values()) < 2:
        return False
    return n_train > 0 and n_val > 0 and n_test > 0


def _can_stratify_events(events: list[str]) -> bool:
    counts = Counter(events)
    return len(counts) >= 2 and min(counts.values()) >= 2


def _split_once(
    ids: list[str],
    events: list[str],
    n_left: int,
    n_right: int,
    seed: int,
    stratify: bool,
) -> tuple[list[str], list[str]]:
    if n_right == 0:
        return ids, []
    test_size = n_right / float(n_left + n_right)
    strat = events if stratify and _can_stratify_events(events) else None
    try:
        left, right = train_test_split(ids, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        left, right = train_test_split(ids, test_size=test_size, random_state=seed, stratify=None)
    return sorted(left), sorted(right)


def make_small_split(
    ids: list[str],
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
    events_by_id: dict[str, str] | None = None,
    use_all: bool = False,
    reserve_bolivia_unseen: bool = True,
    unseen_event_max: int = 40,
) -> dict[str, list[str]]:
    ids = sorted(set(ids))
    if not ids:
        raise ValueError("No chip IDs were found.")
    requested = n_train + n_val + n_test
    if use_all:
        if len(ids) >= requested:
            n_train += len(ids) - requested
            requested = len(ids)
        else:
            requested = len(ids)
            n_train = max(1, requested - n_val - n_test)
    elif len(ids) < requested:
        raise ValueError(f"Need {requested} IDs but found only {len(ids)}. Reduce split sizes or provide more metadata.")

    events_by_id = events_by_id or {chip_id: infer_event(chip_id) for chip_id in ids}
    unseen: list[str] = []
    pool = list(ids)
    if reserve_bolivia_unseen and not use_all:
        bolivia = [chip_id for chip_id in pool if "bolivia" in events_by_id.get(chip_id, infer_event(chip_id)).lower() or "bolivia" in chip_id.lower()]
        max_unseen = min(unseen_event_max, len(bolivia), max(0, len(ids) - requested))
        if max_unseen > 0:
            rng = np.random.default_rng(seed)
            unseen = sorted(rng.choice(bolivia, size=max_unseen, replace=False).tolist())
            pool = [chip_id for chip_id in pool if chip_id not in set(unseen)]

    rng = np.random.default_rng(seed)
    if len(pool) > requested:
        pool_events_full = [events_by_id.get(chip_id, infer_event(chip_id)) for chip_id in pool]
        try:
            pool, _ = train_test_split(
                pool,
                train_size=requested,
                random_state=seed,
                stratify=pool_events_full if _can_stratify_events(pool_events_full) else None,
            )
            pool = sorted(pool)
        except ValueError:
            pool = sorted(rng.choice(pool, size=requested, replace=False).tolist())

    pool_events = [events_by_id.get(chip_id, infer_event(chip_id)) for chip_id in pool]
    stratify_ok = _can_stratify(pool_events, n_train, n_val, n_test)
    train_val, test = _split_once(pool, pool_events, n_train + n_val, n_test, seed, stratify_ok)
    train_val_events = [events_by_id.get(chip_id, infer_event(chip_id)) for chip_id in train_val]
    train, val = _split_once(train_val, train_val_events, n_train, n_val, seed + 1, stratify_ok)

    return {"train": train, "val": val, "test": test, "unseen_event": unseen}


def split_summary(split: dict[str, list[str]], events_by_id: dict[str, str] | None = None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split_name, ids in split.items():
        for chip_id in ids:
            event = events_by_id.get(chip_id, infer_event(chip_id)) if events_by_id else infer_event(chip_id)
            rows.append({"split": split_name, "chip_id": chip_id, "event": event})
    return pd.DataFrame(rows)
