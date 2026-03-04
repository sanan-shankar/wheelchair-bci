"""EEGMMIDB loading and epoch extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .constants import ALL_RUNS, BASELINE_RUNS, DEFAULT_N_TIMES, SFREQ, normalize_subjects
from .epochs import (
    assert_epoch_shape_consistency,
    extract_baseline_epochs_from_raw,
    extract_task_epochs_from_raw,
    n_times_from_window,
)
from .preprocess import (
    apply_filters,
    apply_reference,
    apply_rest_zscore_inplace,
    assert_sfreq,
    validate_and_select_channels,
)


def _read_raw_edf(path: Path):
    import mne

    return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")


def _list_subject_runs(data_root: Path, subjects: Iterable[str], runs: Optional[Iterable[str]] = None) -> List[Tuple[str, str, Path]]:
    runs_set = {str(r).upper() for r in runs} if runs is not None else None
    rows: List[Tuple[str, str, Path]] = []
    for subject in subjects:
        subj_dir = data_root / subject
        if not subj_dir.exists():
            raise FileNotFoundError(f"Subject directory not found: {subj_dir}")
        for edf_path in sorted(subj_dir.glob("*.edf")):
            stem = edf_path.stem.upper()  # S001R03
            run = f"R{stem[-2:]}"
            if run not in ALL_RUNS:
                continue
            if runs_set is not None and run not in runs_set:
                continue
            rows.append((subject, run, edf_path))
    if not rows:
        raise ValueError("No EDF files matched requested subjects/runs")
    return rows


def _apply_recording_preprocess(raw, cfg: Dict) -> Dict:
    data_cfg = cfg["data"]
    prep_cfg = data_cfg["preprocess"]
    assert_sfreq(raw, SFREQ)
    validate_and_select_channels(raw, data_cfg["channels"])
    apply_reference(raw, prep_cfg.get("reference", "average"))
    apply_filters(raw, prep_cfg.get("l_freq"), prep_cfg.get("h_freq"), prep_cfg.get("notch_freqs"))
    zinfo = {"applied": False}
    if prep_cfg.get("rest_zscore", False):
        zinfo = apply_rest_zscore_inplace(raw)
    return {"rest_zscore": zinfo, "channels": list(raw.ch_names)}


def load_eegmmidb_epochs(cfg: Dict, subjects: Optional[Iterable[str]] = None, runs: Optional[Iterable[str]] = None):
    """Load EEGMMIDB epochs with strict shape checks and metadata."""
    data_root = Path(cfg["paths"]["data_root"])
    subjects = normalize_subjects(subjects or [p.name for p in data_root.iterdir() if p.is_dir() and p.name.startswith("S")])
    runs_norm = [str(r).upper() for r in runs] if runs is not None else None

    tmin = float(cfg["data"]["epoching"]["tmin"])
    tmax = float(cfg["data"]["epoching"]["tmax"])
    stride_samples = cfg["data"]["epoching"].get("baseline_stride_samples")
    rows = _list_subject_runs(data_root, subjects, runs_norm)
    X_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    meta_all: List[pd.DataFrame] = []
    expected_n_times = n_times_from_window(SFREQ, tmin, tmax)
    first_channels: Optional[List[str]] = None

    for subject, run, path in rows:
        try:
            raw = _read_raw_edf(path)
            pinfo = _apply_recording_preprocess(raw, cfg)
            if first_channels is None:
                first_channels = list(raw.ch_names)
            elif list(raw.ch_names) != first_channels:
                raise ValueError(f"Channel mismatch after cleaning/selection. expected={first_channels}, got={list(raw.ch_names)}")

            if run in BASELINE_RUNS:
                Xr, yr, meta_rows, extra = extract_baseline_epochs_from_raw(raw, run, tmin, tmax, stride_samples)
            else:
                Xr, yr, meta_rows = extract_task_epochs_from_raw(raw, run, tmin, tmax)
                extra = {}

            assert_epoch_shape_consistency(Xr, expected_n_times=expected_n_times)

            mdf = pd.DataFrame(meta_rows)
            mdf.insert(0, "subject", subject)
            mdf["file"] = str(path)
            mdf["n_channels"] = int(Xr.shape[1])
            mdf["n_times"] = int(Xr.shape[2])
            mdf["sfreq"] = float(raw.info["sfreq"])
            mdf["channels"] = ",".join(raw.ch_names)
            mdf["rest_zscore_applied"] = bool(pinfo["rest_zscore"].get("applied", False))
            if extra:
                for k, v in extra.items():
                    if k not in mdf.columns:
                        mdf[k] = v
            X_all.append(Xr.astype(np.float32, copy=False))
            y_all.append(yr.astype(np.int64, copy=False))
            meta_all.append(mdf)
        except Exception as exc:
            raise RuntimeError(f"Failed processing {subject} {run} ({path}): {exc}") from exc

    X = np.concatenate(X_all, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(y_all, axis=0).astype(np.int64, copy=False)
    meta = pd.concat(meta_all, ignore_index=True)
    _assert_loader_contract(X, y, meta, cfg)
    return X, y, meta


def _assert_loader_contract(X, y, meta, cfg: Dict) -> None:
    if X.dtype != np.float32:
        raise TypeError(f"X must be float32, got {X.dtype}")
    if X.ndim != 3:
        raise ValueError(f"X must have shape (n,ch,t), got {X.shape}")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError(f"y shape mismatch: y={y.shape}, X={X.shape}")
    if len(meta) != len(X):
        raise ValueError(f"meta length mismatch: len(meta)={len(meta)}, X={X.shape}")
    required = ["subject", "run", "run_kind", "task_type", "label", "label_name", "event_desc", "file"]
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise ValueError(f"meta missing required columns: {missing}")
    n_times_expected = n_times_from_window(SFREQ, cfg["data"]["epoching"]["tmin"], cfg["data"]["epoching"]["tmax"])
    if X.shape[2] != n_times_expected:
        raise ValueError(f"Epoch n_times mismatch: got {X.shape[2]}, expected {n_times_expected}")
