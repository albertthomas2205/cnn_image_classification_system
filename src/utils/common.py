import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.logger import get_logger

logger = get_logger(__name__)


# ── File / directory helpers ───────────────────────────────────────────────

def ensure_dir(path: str) -> str:
    """Create directory (and parents) if it does not exist. Returns path."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def get_timestamp() -> str:
    """Return current timestamp string suitable for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── YAML helpers ───────────────────────────────────────────────────────────

def read_yaml(path: str) -> dict:
    """Load a YAML file and return as a nested dict."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from: {path}")
    return cfg


# ── JSON helpers ───────────────────────────────────────────────────────────

def save_json(data: Any, path: str) -> None:
    """Save a Python dict / list to a JSON file."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved JSON → {path}")


def load_json(path: str) -> Any:
    """Load a JSON file and return its contents."""
    with open(path, "r") as f:
        return json.load(f)


# ── Config accessor ────────────────────────────────────────────────────────

class ConfigBox(dict):
    """
    Dot-notation access wrapper around a plain dict.
    Nested dicts are also wrapped automatically.

    Usage:
        cfg = ConfigBox(read_yaml("config.yaml"))
        cfg.data.batch_size   # instead of cfg["data"]["batch_size"]
    """

    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(f"ConfigBox has no key '{key}'")
        return ConfigBox(val) if isinstance(val, dict) else val

    def __setattr__(self, key, value):
        self[key] = value


def load_config(path: str = "src/config/config.yaml") -> ConfigBox:
    """Load YAML config and return as a ConfigBox for dot-notation access."""
    return ConfigBox(read_yaml(path))
