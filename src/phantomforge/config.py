"""YAML configuration loader for PhantomForge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default.yaml"
MATERIALS_CONFIG_PATH = PACKAGE_ROOT / "configs" / "materials.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load default or custom YAML configuration with deterministic seed defaults."""
    cfg_path = path or DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in config {cfg_path}")
    return data
