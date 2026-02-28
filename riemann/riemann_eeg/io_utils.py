"""Small IO and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def hash_dict(data: Dict[str, Any], length: int = 12) -> str:
    dumped = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:length]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(path: str | Path, data: Dict[str, Any]) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    return path


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_yaml(path: str | Path, data: Dict[str, Any]) -> Path:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to save YAML files. Install pyyaml.") from exc
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def load_yaml(path: str | Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load config files. Install pyyaml.") from exc
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    modules = ["python", "numpy", "scipy", "pandas", "mne", "sklearn", "pyriemann", "matplotlib", "joblib"]
    for name in modules:
        if name == "python":
            import sys

            versions[name] = sys.version.replace("\n", " ")
            continue
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover - informative runtime metadata
            versions[name] = f"missing:{exc.__class__.__name__}"
    return versions
