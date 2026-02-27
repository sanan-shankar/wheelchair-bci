"""Epoch extraction helpers."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .constants import DEFAULT_N_TIMES, SFREQ, event_desc_to_label, run_kind, task_type_for_run


def n_times_from_window(sfreq: float, tmin: float, tmax: float) -> int:
    return int(round((float(tmax) - float(tmin)) * float(sfreq))) + 1


def window_baseline_data(data: np.ndarray, window_size: int, stride: int | None = None) -> Tuple[np.ndarray, int]:
    """Slice baseline continuous EEG into non-overlapping windows matching task epoch length."""
    if data.ndim != 2:
        raise ValueError(f"Baseline data must be 2D (ch,time), got {data.shape}")
    stride = int(stride or window_size)
    if window_size <= 0 or stride <= 0:
        raise ValueError(f"window_size and stride must be positive, got {window_size}, {stride}")
    ch, n = data.shape
    windows: List[np.ndarray] = []
    last_stop = 0
    for start in range(0, max(0, n - window_size + 1), stride):
        stop = start + window_size
        if stop <= n:
            windows.append(data[:, start:stop])
            last_stop = stop
    dropped = max(0, n - last_stop)
    if not windows:
        raise ValueError(f"Baseline recording too short ({n} samples) for window_size={window_size}")
    return np.stack(windows, axis=0), dropped


def extract_task_epochs_from_raw(raw, run: str, tmin: float, tmax: float) -> tuple[np.ndarray, np.ndarray, List[Dict]]:
    sfreq = float(raw.info["sfreq"])
    n_times = n_times_from_window(sfreq, tmin, tmax)
    data = raw.get_data(picks="eeg")
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    meta_rows: List[Dict] = []
    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        desc_u = str(desc).upper()
        if desc_u not in {"T0", "T1", "T2"}:
            continue
        start = int(round((float(onset) + float(tmin)) * sfreq))
        stop = start + n_times
        if start < 0 or stop > data.shape[1]:
            continue
        label, label_name = event_desc_to_label(run, desc_u)
        X_list.append(data[:, start:stop].astype(np.float32, copy=True))
        y_list.append(label)
        meta_rows.append(
            {
                "run": run,
                "run_kind": run_kind(run),
                "task_type": task_type_for_run(run),
                "label": int(label),
                "label_name": label_name,
                "event_desc": desc_u,
                "event_onset": float(onset),
                "event_duration": float(dur),
            }
        )
    if not X_list:
        raise ValueError(f"No valid task epochs extracted for run {run}")
    X = np.stack(X_list, axis=0).astype(np.float32, copy=False)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y, meta_rows


def extract_baseline_epochs_from_raw(raw, run: str, tmin: float, tmax: float, stride_samples: int | None = None):
    sfreq = float(raw.info["sfreq"])
    n_times = n_times_from_window(sfreq, tmin, tmax)
    data = raw.get_data(picks="eeg")
    X, dropped = window_baseline_data(data, window_size=n_times, stride=stride_samples or n_times)
    y = np.zeros(X.shape[0], dtype=np.int64)
    meta_rows = []
    for i in range(X.shape[0]):
        meta_rows.append(
            {
                "run": run,
                "run_kind": run_kind(run),
                "task_type": task_type_for_run(run),
                "label": 0,
                "label_name": "REST",
                "event_desc": "T0",
                "event_onset": float(i * (stride_samples or n_times) / sfreq),
                "event_duration": float((n_times - 1) / sfreq),
                "baseline_dropped_samples": int(dropped),
            }
        )
    return X.astype(np.float32, copy=False), y, meta_rows, {"n_times": n_times, "dropped_samples": dropped}


def assert_epoch_shape_consistency(X: np.ndarray, expected_n_times: int = DEFAULT_N_TIMES) -> None:
    if X.ndim != 3:
        raise ValueError(f"Epoch array must have shape (n,ch,t), got {X.shape}")
    if X.shape[2] != expected_n_times:
        raise ValueError(f"Epoch length mismatch: got {X.shape[2]}, expected {expected_n_times}")
