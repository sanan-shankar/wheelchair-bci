from __future__ import annotations

from pathlib import Path
from typing import Any

from eegmi.utils import set_matplotlib_env

set_matplotlib_env()

import mne
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from eegmi.constants import ALL_RUNS, META_COLUMNS, describe_run, label_name, map_event_to_label
from eegmi.data.cache import cache_exists, load_subject_cache, save_subject_cache


EVENT_ID = {"T0": 1, "T1": 2, "T2": 3}
_STANDARD_1020_MONTAGE = mne.channels.make_standard_montage("standard_1020")


def expected_n_times(sfreq: float, tmin: float, tmax: float) -> int:
    return int(round((tmax - tmin) * sfreq)) + 1


def clean_channel_name(name: str) -> str:
    return str(name).replace(".", "").strip().upper()


def clean_raw_channel_names(raw: mne.io.BaseRaw) -> None:
    mapping = {}
    seen = set()
    for ch in raw.ch_names:
        cleaned = clean_channel_name(ch)
        if cleaned in seen and cleaned != ch:
            raise ValueError(f"Duplicate channel after cleaning: {ch} -> {cleaned}")
        seen.add(cleaned)
        if ch != cleaned:
            mapping[ch] = cleaned
    if mapping:
        raw.rename_channels(mapping)


def set_montage_for_plots(raw: mne.io.BaseRaw) -> None:
    try:
        raw.set_montage(_STANDARD_1020_MONTAGE, match_case=False, on_missing="ignore", verbose="ERROR")
    except TypeError:
        raw.set_montage(_STANDARD_1020_MONTAGE, on_missing="ignore", verbose="ERROR")


def validate_and_pick_channels(raw: mne.io.BaseRaw, channels: list[str]) -> None:
    missing = [ch for ch in channels if ch not in raw.ch_names]
    if missing:
        raise ValueError(
            f"Missing requested channels after cleaning. Missing={missing}. Available sample={raw.ch_names[:10]}"
        )
    raw.pick(channels, verbose="ERROR")
    if raw.ch_names != channels:
        raise AssertionError("Channel order mismatch after pick; expected stable requested order")


def apply_reference(raw: mne.io.BaseRaw, reref: Any) -> None:
    if reref is None or str(reref).lower() in {"none", "null", ""}:
        return
    mode = str(reref).lower()
    if mode in {"average", "avg", "car", "common_average"}:
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
        return
    raise ValueError(f"Unsupported reref mode: {reref}")


def _rest_sample_mask(raw: mne.io.BaseRaw) -> np.ndarray:
    mask = np.zeros(raw.n_times, dtype=bool)
    ann = raw.annotations
    for onset, duration, desc in zip(ann.onset, ann.duration, ann.description):
        if str(desc).upper() != "T0":
            continue
        start = max(0, int(np.floor(onset * raw.info["sfreq"])))
        stop = min(raw.n_times, int(np.ceil((onset + duration) * raw.info["sfreq"])))
        if stop > start:
            mask[start:stop] = True
    return mask


def apply_rest_zscore(raw: mne.io.BaseRaw) -> None:
    """Normalise each recording using only its own REST samples.

    Per-recording amplitude varies enormously between subjects. Using the T0
    segments as the reference keeps this leak-free: no labels from other classes
    and nothing from other subjects is involved.
    """
    if not getattr(raw, "preload", False):
        raise ValueError("REST z-score requires preloaded raw data")
    data = raw._data
    mask = _rest_sample_mask(raw)
    if not mask.any():
        raise ValueError("REST z-score requested but no T0 samples were found in annotations")
    rest = data[:, mask]
    mu = rest.mean(axis=1, keepdims=True)
    sigma = rest.std(axis=1, keepdims=True)
    sigma[sigma < 1e-6] = 1.0
    data[:] = (data - mu) / sigma


def apply_preprocessing(raw: mne.io.BaseRaw, data_cfg: dict[str, Any]) -> mne.io.BaseRaw:
    clean_raw_channel_names(raw)
    set_montage_for_plots(raw)
    channels = [clean_channel_name(ch) for ch in data_cfg["channels"]]
    validate_and_pick_channels(raw, channels)
    band = data_cfg.get("bandpass")
    if band:
        raw.filter(float(band[0]), float(band[1]), verbose="ERROR")
    notch = data_cfg.get("notch")
    if notch:
        freqs = [float(notch)] if np.isscalar(notch) else [float(v) for v in notch]
        raw.notch_filter(freqs=freqs, verbose="ERROR")
    apply_reference(raw, data_cfg.get("reref"))
    if data_cfg.get("rest_zscore", False):
        apply_rest_zscore(raw)
    return raw


def segment_baseline_windows(data: np.ndarray, window_len: int, stride: int) -> np.ndarray:
    if data.ndim != 2:
        raise ValueError(f"Baseline data must be [C,T], got {data.shape}")
    if window_len <= 0 or stride <= 0:
        raise ValueError("window_len and stride must be positive")
    starts = list(range(0, data.shape[1] - window_len + 1, stride))
    if not starts:
        raise ValueError(
            f"Recording too short for baseline windowing: n_times={data.shape[1]}, window_len={window_len}"
        )
    return np.stack([data[:, s : s + window_len] for s in starts], axis=0).astype(np.float32)


def _read_raw_edf(edf_path: Path) -> mne.io.BaseRaw:
    return mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")


def _build_meta_rows(subject, run, run_kind, task_type, labels, event_descs, file) -> pd.DataFrame:
    rows = []
    for label, event_desc in zip(labels.tolist(), event_descs):
        rows.append(
            {
                "subject": subject,
                "run": run,
                "run_kind": run_kind,
                "task_type": task_type,
                "label": int(label),
                "label_name": label_name(int(label)),
                "event_desc": str(event_desc),
                "file": file,
            }
        )
    return pd.DataFrame(rows, columns=META_COLUMNS)


def load_run_epochs(edf_path: str | Path, data_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    path = Path(edf_path)
    subject = path.parent.name
    rd = describe_run(path.stem[-3:])
    raw = _read_raw_edf(path)

    sfreq_expected = float(data_cfg.get("sfreq", 160.0))
    sfreq_actual = float(raw.info["sfreq"])
    if abs(sfreq_actual - sfreq_expected) > 1e-6:
        print(f"[loader] Resampling sfreq mismatch in {path.name}: {sfreq_actual} -> {sfreq_expected}")
        raw.resample(sfreq_expected, verbose="ERROR")

    raw = apply_preprocessing(raw, data_cfg)

    n_times_expected = int(data_cfg.get("baseline_window_len") or expected_n_times(raw.info["sfreq"], data_cfg["tmin"], data_cfg["tmax"]))
    if rd.run_kind == "baseline":
        data = raw.get_data().astype(np.float32, copy=False)
        X = segment_baseline_windows(
            data,
            window_len=int(data_cfg["baseline_window_len"]),
            stride=int(data_cfg["baseline_window_stride"]),
        )
        y = np.zeros(X.shape[0], dtype=np.int64)
        meta = _build_meta_rows(subject, rd.run, rd.run_kind, rd.task_type, y, ["T0"] * len(y), str(path))
    else:
        events, event_id = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose="ERROR")
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=float(data_cfg["tmin"]),
            tmax=float(data_cfg["tmax"]),
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            verbose="ERROR",
        )
        X = epochs.get_data(copy=True).astype(np.float32)
        inv_event = {v: k for k, v in event_id.items()}
        event_descs = [str(inv_event[int(code)]) for code in epochs.events[:, 2]]
        y = np.asarray([map_event_to_label(rd.task_type, desc) for desc in event_descs], dtype=np.int64)
        meta = _build_meta_rows(subject, rd.run, rd.run_kind, rd.task_type, y, event_descs, str(path))

    if X.ndim != 3:
        raise AssertionError(f"X must be 3D [n,C,T], got {X.shape} from {path}")
    if X.shape[1] != len(data_cfg["channels"]):
        raise AssertionError(f"Channel count mismatch for {path}: {X.shape[1]}")
    if X.shape[2] != n_times_expected:
        raise AssertionError(f"Time length mismatch for {path}: {X.shape[2]} != {n_times_expected}")
    return X, y, meta


def subject_edf_paths(subject_dir: str | Path) -> list[Path]:
    p = Path(subject_dir)
    paths = [p / f"{p.name}R{run:02d}.edf" for run in sorted(ALL_RUNS)]
    missing = [str(x) for x in paths if not x.exists()]
    if missing:
        raise FileNotFoundError(f"Missing EDF files for {p.name}: {missing[:5]}")
    return paths


def load_subject_epochs(subject: str, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    data_cfg = cfg.get("data", cfg)
    if data_cfg.get("cache", {}).get("enabled", False) and cache_exists(data_cfg, subject):
        return load_subject_cache(data_cfg, subject)

    subject_dir = Path(data_cfg["data_root"]) / subject
    if not subject_dir.exists():
        raise FileNotFoundError(f"Subject directory not found: {subject_dir}")

    all_X, all_y, all_meta = [], [], []
    for edf_path in subject_edf_paths(subject_dir):
        X_run, y_run, meta_run = load_run_epochs(edf_path, data_cfg)
        all_X.append(X_run)
        all_y.append(y_run)
        all_meta.append(meta_run)

    X = np.concatenate(all_X, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(all_y, axis=0).astype(np.int64, copy=False)
    meta = pd.concat(all_meta, axis=0, ignore_index=True).loc[:, META_COLUMNS].copy()

    if data_cfg.get("cache", {}).get("enabled", False):
        save_subject_cache(data_cfg, subject, X, y, meta)

    return X, y, meta


def load_eegmmidb_epochs(cfg: dict[str, Any], subjects: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    data_cfg = cfg.get("data", cfg)
    data_root = Path(data_cfg["data_root"])
    if subjects is None:
        subjects = sorted(p.name for p in data_root.iterdir() if p.is_dir() and p.name.startswith("S") and len(p.name) == 4)
    subjects = sorted(subjects)
    if not subjects:
        raise ValueError("No subjects provided/found")

    chunks_X, chunks_y, chunks_meta = [], [], []
    for subject in tqdm(subjects, desc="Loading subjects", leave=False):
        X_sub, y_sub, meta_sub = load_subject_epochs(subject, data_cfg)
        chunks_X.append(X_sub)
        chunks_y.append(y_sub)
        chunks_meta.append(meta_sub)

    X = np.concatenate(chunks_X, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(chunks_y, axis=0).astype(np.int64, copy=False)
    meta = pd.concat(chunks_meta, axis=0, ignore_index=True).loc[:, META_COLUMNS].copy()

    n_times_expected = int(data_cfg.get("baseline_window_len") or expected_n_times(data_cfg["sfreq"], data_cfg["tmin"], data_cfg["tmax"]))
    assert X.ndim == 3, f"X must be [n,C,T], got {X.shape}"
    assert X.shape[2] == n_times_expected, f"X time mismatch: {X.shape[2]} vs {n_times_expected}"
    assert X.dtype == np.float32, f"X dtype must be float32, got {X.dtype}"
    assert list(meta.columns) == META_COLUMNS, f"meta columns mismatch: {list(meta.columns)}"
    assert len(meta) == len(y) == X.shape[0], "X/y/meta sample mismatch"
    return X, y, meta
