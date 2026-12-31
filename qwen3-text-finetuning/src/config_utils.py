"""Shared helpers for loading YAML configuration files and resolving paths."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml_config(relative_path: str | Path) -> dict[str, Any]:
    """Load a YAML config relative to the project root and verify it is a mapping."""
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at top level of {path}, got {type(data).__name__}")
    return data


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a repo-relative path to an absolute Path (does not create it)."""
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path
