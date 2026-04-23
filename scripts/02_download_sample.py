#!/usr/bin/env python
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

from _common import resolve_path
from activeeo.utils.io import load_yaml, read_ids
from activeeo.utils.logging import get_logger, setup_logging


LOGGER = get_logger("download_sample")
FOLDERS = ("LabelHand", "S1Hand", "S2Hand")


def standard_remote_file(prefix: str, folder: str, chip_id: str) -> str:
    return f"{prefix.rstrip('/')}/{folder}/{chip_id}_{folder}.tif"


def run_gsutil(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["gsutil", *args], text=True, capture_output=True, check=False)


def split_gcs_uri(prefix: str) -> tuple[str, str]:
    if not prefix.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {prefix}")
    rest = prefix[5:]
    bucket, _, key = rest.partition("/")
    return bucket, key.strip("/")


def object_url(bucket: str, name: str) -> str:
    return f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name)}"


def discover_remote_file_https(prefix: str, folder: str, chip_id: str) -> str:
    bucket, key = split_gcs_uri(prefix)
    base = f"{key}/{folder}".strip("/")
    candidates = [
        f"{base}/{chip_id}.tif",
        f"{base}/{chip_id}.tiff",
        f"{base}/{chip_id}_{folder}.tif",
        f"{base}/{chip_id}-{folder}.tif",
    ]
    for name in candidates:
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}"
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                if response.status == 200:
                    return f"gs://{bucket}/{name}"
        except Exception:
            continue
    query = {
        "prefix": f"{base}/",
        "maxResults": "1000",
        "fields": "items(name),nextPageToken",
    }
    token: str | None = None
    matches: list[str] = []
    while True:
        q = dict(query)
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(q)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.load(response)
        for item in data.get("items", []):
            name = item.get("name", "")
            if chip_id in Path(name).name and name.lower().endswith((".tif", ".tiff")):
                matches.append(name)
        if matches:
            return f"gs://{bucket}/{sorted(matches)[0]}"
        token = data.get("nextPageToken")
        if not token:
            break
    raise FileNotFoundError(f"Could not find {folder} file for chip {chip_id} under {prefix}")


def download_uri(remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    if remote.startswith("gs://"):
        bucket, key = split_gcs_uri(remote)
        url = object_url(bucket, key)
    else:
        url = remote
    with urllib.request.urlopen(url, timeout=120) as response:
        with local.open("wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)


def discover_remote_file(prefix: str, folder: str, chip_id: str) -> str:
    base = prefix.rstrip("/")
    candidates = [
        f"{base}/{folder}/{chip_id}.tif",
        f"{base}/{folder}/{chip_id}.tiff",
        f"{base}/{folder}/{chip_id}_{folder}.tif",
        f"{base}/{folder}/{chip_id}-{folder}.tif",
    ]
    try:
        for uri in candidates:
            stat = run_gsutil(["-q", "stat", uri])
            if stat.returncode == 0:
                return uri
        listing = run_gsutil(["ls", f"{base}/{folder}/*{chip_id}*.tif"])
        if listing.returncode == 0:
            matches = [line.strip() for line in listing.stdout.splitlines() if line.strip()]
            if matches:
                return matches[0]
        recursive = run_gsutil(["ls", f"{base}/**/{folder}/*{chip_id}*.tif"])
        if recursive.returncode == 0:
            matches = [line.strip() for line in recursive.stdout.splitlines() if line.strip()]
            if matches:
                return matches[0]
    except FileNotFoundError:
        return discover_remote_file_https(prefix, folder, chip_id)
    return discover_remote_file_https(prefix, folder, chip_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download only selected Sen1Floods11 hand-labeled chips.")
    parser.add_argument("--config", default="configs/data_small.yaml")
    parser.add_argument("--split_dir", default=None)
    parser.add_argument("--raw_root", default=None)
    parser.add_argument("--gcs_prefix", default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--max_chips", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--discover", action="store_true", help="Probe/list GCS objects instead of using standard Sen1Floods11 names.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    setup_logging()
    cfg = load_yaml(resolve_path(args.config))
    split_dir = resolve_path(args.split_dir or cfg["paths"]["split_dir"])
    raw_root = resolve_path(args.raw_root or cfg["paths"]["raw_root"])
    prefix = args.gcs_prefix or cfg["paths"]["gcs_prefix"]

    ids: list[str] = []
    for name in ("train", "val", "test", "unseen_event"):
        path = split_dir / f"{name}_ids.txt"
        if path.exists():
            ids.extend(read_ids(path))
    ids = sorted(set(ids))
    if args.max_chips is not None:
        ids = ids[: args.max_chips]
    if not ids:
        raise RuntimeError(f"No split IDs found under {split_dir}")

    for folder in FOLDERS:
        (raw_root / folder).mkdir(parents=True, exist_ok=True)

    plan: list[tuple[str, Path]] = []
    for chip_id in ids:
        for folder in FOLDERS:
            remote = discover_remote_file(prefix, folder, chip_id) if args.discover else standard_remote_file(prefix, folder, chip_id)
            local = raw_root / folder / Path(remote).name
            if local.exists() and not args.overwrite:
                LOGGER.info("Skipping existing %s", local)
                continue
            plan.append((remote, local))

    for remote, local in plan:
        print(f"{remote} -> {local}", flush=True)
    if args.dry_run:
        LOGGER.info("Dry run only. %d files would be downloaded.", len(plan))
        return

    def fetch_one(item: tuple[str, Path]) -> tuple[str, Path]:
        remote, local = item
        LOGGER.info("Downloading %s", remote)
        try:
            result = run_gsutil(["cp", remote, str(local)])
            if result.returncode == 0:
                return remote, local
        except FileNotFoundError:
            pass
        download_uri(remote, local)
        return remote, local

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [executor.submit(fetch_one, item) for item in plan]
        for done, future in enumerate(as_completed(futures), start=1):
            remote, local = future.result()
            LOGGER.info("Downloaded %d/%d: %s", done, len(plan), local)
    LOGGER.info("Downloaded %d files into %s", len(plan), raw_root)


if __name__ == "__main__":
    main()
