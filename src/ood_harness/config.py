"""Configuration loader for OOD-Harness experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Return the repository root directory (`experiment/`)."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML experiment configuration and resolve key directory paths."""
    root = repo_root()
    path = Path(config_path) if config_path is not None else root / "configs" / "experiment.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    cfg["_repo_root"] = str(root)
    paths = cfg.setdefault("paths", {})
    for key, rel in list(paths.items()):
        p = Path(rel)
        paths[key] = str(p if p.is_absolute() else (root / p))
    return cfg
