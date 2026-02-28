"""Path helpers for outputs and caches."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from .io_utils import ensure_dir, hash_dict


def project_root_from_here(file_path: str | Path) -> Path:
    return Path(file_path).resolve().parent.parent


def outputs_root(project_root: str | Path) -> Path:
    return ensure_dir(Path(project_root) / "outputs")


def cache_root(project_root: str | Path) -> Path:
    return ensure_dir(outputs_root(project_root) / "cache")


def make_run_output_dir(project_root: str | Path, config_for_hash: Dict[str, Any]) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = hash_dict(config_for_hash, length=10)
    return ensure_dir(outputs_root(project_root) / f"{ts}_{suffix}")


def ensure_standard_output_dirs(project_root: str | Path) -> Dict[str, Path]:
    root = outputs_root(project_root)
    cache = ensure_dir(root / "cache")
    return {
        "outputs_root": root,
        "cache_root": cache,
        "epochs_cache": ensure_dir(cache / "epochs"),
        "covs_cache": ensure_dir(cache / "covs"),
        "features_cache": ensure_dir(cache / "features"),
    }
