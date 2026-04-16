"""Configuration loading and validation."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from .constants import DEFAULT_MOTOR_CHANNELS_23, DEFAULT_TMAX, DEFAULT_TMIN
from .io_utils import load_yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {"name": "eegmmidb-riemann"},
    "paths": {
        "data_root": "data/eegmmidb",
        "project_root": None,
        "outputs_root": None,
    },
    "seed": 20260223,
    "split": {"n_test_subjects": 9, "seed": 20260223, "train_subjects": None, "test_subjects": None},
    "data": {
        "subjects": None,
        "runs": None,
        "channels": {
            "mode": "motor23",
            "names": list(DEFAULT_MOTOR_CHANNELS_23),
            "require_all": True,
        },
        "preprocess": {
            "l_freq": 8.0,
            "h_freq": 30.0,
            "notch_freqs": [],
            "reference": "average",  # average | none
            "rest_zscore": False,
        },
        "epoching": {
            "tmin": float(DEFAULT_TMIN),
            "tmax": float(DEFAULT_TMAX),
            "baseline_stride_samples": None,  # defaults to n_times
        },
    },
    "features": {
        "cov_estimator": "oas",
        "spd_epsilon": 1e-6,
        "spd_tol": 1e-10,
    },
    "model": {
        "stage_a": {"kind": "ts_logreg"},
        "stage_b": {"kind": "ts_logreg"},
        "logreg": {
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "multi_class": "auto",
            "class_weight": "balanced",
        },
    },
    "evaluation": {
        "subsets": ["combined", "executed_only", "imagery_only"],
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    data_root = Path(cfg["paths"]["data_root"])
    if not data_root.exists():
        raise FileNotFoundError(f"Configured data_root does not exist: {data_root}")
    epoching = cfg["data"]["epoching"]
    tmin, tmax = float(epoching["tmin"]), float(epoching["tmax"])
    if tmax <= tmin:
        raise ValueError(f"Invalid epoch window: tmin={tmin}, tmax={tmax} (tmax must be > tmin)")
    return cfg


def resolve_config(config_path: str | Path | None = None, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    if config_path is not None:
        cfg = _deep_merge(cfg, load_yaml(config_path))
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    env_root = os.environ.get("EEGMMIDB_ROOT")
    if env_root:
        cfg["paths"]["data_root"] = env_root
    if cfg["paths"].get("project_root") in (None, ""):
        cfg["paths"]["project_root"] = str(Path(__file__).resolve().parent.parent)
    return _validate_config(cfg)
