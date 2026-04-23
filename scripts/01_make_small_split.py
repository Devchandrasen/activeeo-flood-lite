#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from _common import resolve_path
from activeeo.data.split_utils import (
    chip_id_from_path,
    infer_event,
    list_ids_from_label_dir,
    make_small_split,
    read_ids_from_metadata,
    split_summary,
)
from activeeo.utils.io import load_yaml, save_run_config, write_ids
from activeeo.utils.logging import get_logger, setup_logging
from activeeo.utils.seed import set_seed


LOGGER = get_logger("make_small_split")


def ids_from_gcs(prefix: str) -> list[str]:
    pattern = f"{prefix.rstrip('/')}/LabelHand/*.tif"
    try:
        result = subprocess.run(["gsutil", "ls", pattern], check=True, text=True, capture_output=True)
    except FileNotFoundError:
        return ids_from_gcs_https(prefix)
    except subprocess.CalledProcessError as exc:
        LOGGER.warning("gsutil listing failed for %s; falling back to HTTPS listing: %s", pattern, exc.stderr.strip())
        return ids_from_gcs_https(prefix)
    return sorted({chip_id_from_path(line.strip()) for line in result.stdout.splitlines() if line.strip()})


def split_gcs_uri(prefix: str) -> tuple[str, str]:
    if not prefix.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {prefix}")
    rest = prefix[5:]
    bucket, _, key = rest.partition("/")
    return bucket, key.strip("/")


def ids_from_gcs_https(prefix: str) -> list[str]:
    bucket, key = split_gcs_uri(prefix)
    object_prefix = f"{key}/LabelHand/"
    ids: list[str] = []
    token: str | None = None
    while True:
        query = {
            "prefix": object_prefix,
            "maxResults": "1000",
            "fields": "items(name),nextPageToken",
        }
        if token:
            query["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.load(response)
        ids.extend(chip_id_from_path(item["name"]) for item in data.get("items", []) if item.get("name", "").lower().endswith((".tif", ".tiff")))
        token = data.get("nextPageToken")
        if not token:
            break
    return sorted(set(ids))


def load_candidate_ids(args: argparse.Namespace, cfg: dict) -> tuple[list[str], dict[str, str]]:
    events_by_id: dict[str, str] = {}
    if args.ids_file:
        ids = [line.strip() for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        return sorted(set(ids)), {chip_id: infer_event(chip_id) for chip_id in ids}

    metadata_dir = resolve_path(args.metadata_dir or cfg["paths"]["metadata_dir"])
    meta = read_ids_from_metadata(metadata_dir)
    if not meta.empty:
        ids = meta["chip_id"].astype(str).tolist()
        events_by_id.update(dict(zip(meta["chip_id"].astype(str), meta["event"].astype(str))))
        LOGGER.info("Loaded %d candidate IDs from metadata under %s", len(ids), metadata_dir)
        return sorted(set(ids)), events_by_id

    raw_root = resolve_path(args.raw_root or cfg["paths"]["raw_root"])
    ids = list_ids_from_label_dir(raw_root)
    if ids:
        LOGGER.info("Loaded %d candidate IDs from local LabelHand under %s", len(ids), raw_root)
        return ids, {chip_id: infer_event(chip_id) for chip_id in ids}

    if args.allow_gcs_list:
        ids = ids_from_gcs(args.gcs_prefix or cfg["paths"]["gcs_prefix"])
        LOGGER.info("Loaded %d candidate IDs by listing GCS LabelHand files", len(ids))
        return ids, {chip_id: infer_event(chip_id) for chip_id in ids}

    raise RuntimeError(
        "No metadata/local LabelHand files were found. Provide --ids_file, place metadata under "
        "data/sen1floods11_metadata, or pass --allow_gcs_list to list only the LabelHand GCS objects."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reproducible small Sen1Floods11 split.")
    parser.add_argument("--config", default="configs/data_small.yaml")
    parser.add_argument("--n_train", type=int, default=None)
    parser.add_argument("--n_val", type=int, default=None)
    parser.add_argument("--n_test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ids_file", default=None)
    parser.add_argument("--metadata_dir", default=None)
    parser.add_argument("--raw_root", default=None)
    parser.add_argument("--split_dir", default=None)
    parser.add_argument("--gcs_prefix", default=None)
    parser.add_argument("--allow_gcs_list", action="store_true")
    parser.add_argument("--use_all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_yaml(resolve_path(args.config))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)
    n_train = args.n_train if args.n_train is not None else int(cfg["sample"]["n_train"])
    n_val = args.n_val if args.n_val is not None else int(cfg["sample"]["n_val"])
    n_test = args.n_test if args.n_test is not None else int(cfg["sample"]["n_test"])
    use_all = bool(args.use_all or cfg["sample"].get("use_all", False))

    ids, events_by_id = load_candidate_ids(args, cfg)
    split = make_small_split(
        ids=ids,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        seed=seed,
        events_by_id=events_by_id,
        use_all=use_all,
        reserve_bolivia_unseen=bool(cfg["sample"].get("reserve_bolivia_unseen", True)),
        unseen_event_max=int(cfg["sample"].get("unseen_event_max", 40)),
    )
    split_dir = resolve_path(args.split_dir or cfg["paths"]["split_dir"])
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        write_ids(split[name], split_dir / f"{name}_ids.txt", overwrite=args.overwrite)
    if split["unseen_event"]:
        write_ids(split["unseen_event"], split_dir / "unseen_event_ids.txt", overwrite=args.overwrite)
    else:
        unseen_path = split_dir / "unseen_event_ids.txt"
        if unseen_path.exists():
            if not args.overwrite:
                raise FileExistsError(f"{unseen_path} exists from a previous split. Pass --overwrite to replace it.")
            unseen_path.unlink()

    summary = split_summary(split, events_by_id)
    summary_path = split_dir / "split_summary.csv"
    if summary_path.exists() and not args.overwrite:
        raise FileExistsError(f"{summary_path} exists. Pass --overwrite to replace it.")
    summary.to_csv(summary_path, index=False)
    save_run_config(resolve_path(args.config), split_dir, "data_small_used.yaml", overwrite=args.overwrite)
    counts = summary.groupby("split")["chip_id"].count().to_dict()
    LOGGER.info("Saved split to %s with counts %s", split_dir, counts)


if __name__ == "__main__":
    main()
