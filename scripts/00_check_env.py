#!/usr/bin/env python
from __future__ import annotations

import importlib
import platform

from _common import ROOT


def main() -> None:
    print(f"Repository: {ROOT}")
    print(f"Python: {platform.python_version()} ({platform.python_implementation()})")
    modules = {
        "torch": "PyTorch",
        "rasterio": "rasterio",
        "gymnasium": "Gymnasium",
        "stable_baselines3": "Stable-Baselines3",
        "numpy": "NumPy",
        "pandas": "pandas",
    }
    failures: list[str] = []
    for module, label in modules.items():
        try:
            imported = importlib.import_module(module)
        except Exception as exc:
            failures.append(f"{label} ({module}): {exc}")
            print(f"{label}: MISSING ({module})")
            continue
        version = getattr(imported, "__version__", "unknown")
        print(f"{label}: OK ({version})")

    if failures:
        print("\nMissing or broken imports:")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)

    import torch
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
