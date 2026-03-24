from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .constants import DEFAULT_MOTOR_CHANNELS
from .utils import sha1_hex_from_obj


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = value
    return dst


def default_config() -> dict[str, Any]:
    return {
        "experiment": {"name": "eegmi", "seed": 42, "output_root": "outputs", "device": "cpu"},
        "data": {
            "data_root": "/Users/sanan/Desktop/ML/my-ml1/files",
            "channels": list(DEFAULT_MOTOR_CHANNELS),
            "sfreq": 160,
            "tmin": 0.5,
            "tmax": 4.0,
            "baseline_window_len": 561,
            "baseline_window_stride": 561,
            "bandpass": [8.0, 30.0],
            "notch": None,
            "reref": None,
            "rest_zscore": True,
            "cache": {"enabled": True, "dir": "outputs/cache", "version": "v1"},
        },
        "split": {"seed": 42, "n_train_pool": 100, "n_test": 9, "inner_val_count": 10, "path": None},
        "model": {"type": "eegnet", "dropout": 0.35, "eegnet": {}, "shallow": {}},
        "train": {
            "num_workers": 0,
            "batch_size": 64,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "max_epochs": 40,
            "patience": 8,
            "min_delta": 5e-4,
            "use_balanced_sampler": True,
            "weighted_loss": True,
        },
        "eval": {"run_kinds": ["combined", "executed", "imagined"], "plots": {}},
    }


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        user_cfg = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse config {p}. This project expects JSON-compatible YAML (.yaml with JSON syntax)."
        ) from e
    cfg = default_config()
    _deep_update(cfg, user_cfg)
    return cfg


def clone_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(cfg)


def config_hash(cfg: dict[str, Any], keys: list[str] | None = None) -> str:
    if keys is None:
        obj = cfg
    else:
        obj = {k: cfg[k] for k in keys if k in cfg}
    return sha1_hex_from_obj(obj)
