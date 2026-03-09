"""Simple cache helpers for arrays and metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .io_utils import ensure_dir, hash_dict


def build_cache_key(namespace: str, payload: Dict[str, Any]) -> str:
    return f"{namespace}_{hash_dict(payload, length=16)}"


def _meta_csv_path(base_path: Path) -> Path:
    return base_path.with_suffix(".meta.csv")


def _npz_path(base_path: Path) -> Path:
    return base_path.with_suffix(".npz")


def load_epoch_cache(base_path: str | Path):
    import pandas as pd

    base_path = Path(base_path)
    npz_path = _npz_path(base_path)
    meta_path = _meta_csv_path(base_path)
    if not npz_path.exists() or not meta_path.exists():
        return None
    arr = np.load(npz_path, allow_pickle=False)
    X = arr["X"].astype(np.float32, copy=False)
    y = arr["y"].astype(np.int64, copy=False)
    meta = pd.read_csv(meta_path)
    return X, y, meta


def save_epoch_cache(base_path: str | Path, X, y, meta) -> Tuple[Path, Path]:
    base_path = Path(base_path)
    ensure_dir(base_path.parent)
    np.savez_compressed(_npz_path(base_path), X=X.astype(np.float32), y=np.asarray(y, dtype=np.int64))
    meta.to_csv(_meta_csv_path(base_path), index=False)
    return _npz_path(base_path), _meta_csv_path(base_path)


def load_npy_cache(path: str | Path):
    path = Path(path)
    if path.exists():
        return np.load(path, allow_pickle=False)
    return None


def save_npy_cache(path: str | Path, arr) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    np.save(path, arr)
    return path


def compute_or_load(cache_path: str | Path, enabled: bool, loader: Callable[[], Any]) -> Any:
    path = Path(cache_path)
    if enabled and path.exists():
        return np.load(path, allow_pickle=False)
    value = loader()
    if enabled:
        save_npy_cache(path, value)
    return value
