from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: dict[str, Any], path: str | Path, overwrite: bool = False) -> None:
    check_overwrite(path, overwrite)
    ensure_dir(Path(path).parent)
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def save_json(data: dict[str, Any], path: str | Path, overwrite: bool = False) -> None:
    check_overwrite(path, overwrite)
    ensure_dir(Path(path).parent)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def check_overwrite(path: str | Path, overwrite: bool = False) -> None:
    if Path(path).exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")


def read_ids(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def write_ids(ids: list[str], path: str | Path, overwrite: bool = False) -> None:
    check_overwrite(path, overwrite)
    ensure_dir(Path(path).parent)
    with Path(path).open("w", encoding="utf-8") as f:
        for chip_id in ids:
            f.write(f"{chip_id}\n")


def save_run_config(src_config: str | Path, out_dir: str | Path, name: str, overwrite: bool = False) -> None:
    out = ensure_dir(out_dir) / name
    check_overwrite(out, overwrite)
    shutil.copy2(src_config, out)
