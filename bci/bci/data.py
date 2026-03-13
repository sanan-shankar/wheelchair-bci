from __future__ import annotations

import math
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd

from .config import DatasetConfig
from .constants import (
    ALL_RUN_IDS,
    BASELINE_RUNS,
    DEFAULT_MOTOR_CHANNELS,
    LABEL_TO_NAME,
    RUN_KIND_BY_RUN,
    TASK_EVENT_DESCS,
    TASK_TYPE_BY_RUN,
    clean_channel_name,
    map_task_event_to_label,
)
from .utils import ensure_dir, get_tqdm, sha1_of_jsonable

META_COLUMNS = [
    "subject",
    "run",
    "run_kind",
    "task_type",
    "label",
    "label_name",
    "event_desc",
    "file",
]


def compute_epoch_n_times(sfreq: float, tmin: float, tmax: float) -> int:
    return int(round((tmax - tmin) * sfreq)) + 1


def compute_epoch_sample_offsets(sfreq: float, tmin: float, tmax: float) -> Tuple[int, int, int]:
    start = int(round(tmin * sfreq))
    stop = int(round(tmax * sfreq))
    n_times = stop - start + 1
    if n_times <= 0:
        raise ValueError(f"Invalid epoch window: sfreq={sfreq}, tmin={tmin}, tmax={tmax}")
    return start, stop, n_times


def discover_subjects(data_root: str | Path) -> List[str]:
    root = Path(data_root)
    subs = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("S") and p.name[1:].isdigit())
    return subs


def expected_subject_run_files(subject: str) -> List[str]:
    return [f"{subject}{run}.edf" for run in ALL_RUN_IDS]


def subject_run_path(data_root: str | Path, subject: str, run: str) -> Path:
    return Path(data_root) / subject / f"{subject}{run}.edf"


def _canonical_channel_map(ch_names: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
    canonical = [clean_channel_name(ch) for ch in ch_names]
    if len(set(canonical)) != len(canonical):
        dupes = sorted({c for c in canonical if canonical.count(c) > 1})
        raise ValueError(f"Channel cleaning collision after strip-dot/uppercase: {dupes}")
    return canonical, dict(zip(ch_names, canonical))


def _montage_case_map(montage_name: str = "standard_1005") -> Dict[str, str]:
    montage = mne.channels.make_standard_montage(montage_name)
    return {ch.upper(): ch for ch in montage.ch_names}


def canonical_to_montage_preview(canonical_names: Sequence[str], montage_name: str = "standard_1005") -> List[Tuple[str, str]]:
    case_map = _montage_case_map(montage_name)
    return [(c, case_map.get(c, c)) for c in canonical_names]


def _pick_channel_list(cleaned_names: Sequence[str], cfg: DatasetConfig) -> List[str]:
    if cfg.channels:
        desired = [clean_channel_name(ch) for ch in cfg.channels]
    elif cfg.channel_mode == "all64":
        desired = list(cleaned_names)
    else:
        desired = list(DEFAULT_MOTOR_CHANNELS)
    missing = [ch for ch in desired if ch not in cleaned_names]
    if missing:
        raise ValueError(
            "Required channels missing after cleaning. "
            f"channel_mode={cfg.channel_mode}, missing={missing}, available={list(cleaned_names)[:10]}..."
        )
    return desired


def _apply_preprocessing(raw: mne.io.BaseRaw, cfg: DatasetConfig) -> mne.io.BaseRaw:
    if cfg.reref == "average":
        # Average reference is a common stable default for sensor-level CSP pipelines.
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
    if cfg.l_freq is not None or cfg.h_freq is not None:
        raw.filter(
            l_freq=cfg.l_freq,
            h_freq=cfg.h_freq,
            method="fir",
            verbose="ERROR",
        )
    if cfg.notch_freqs:
        raw.notch_filter(cfg.notch_freqs, verbose="ERROR")
    return raw


def _assert_epoch_shape(data: np.ndarray, expected_channels: int, expected_n_times: int, context: str) -> None:
    if data.ndim != 3:
        raise ValueError(f"{context}: expected 3D epochs (n_epochs, n_channels, n_times), got shape={data.shape}")
    if data.shape[1] != expected_channels or data.shape[2] != expected_n_times:
        raise ValueError(
            f"{context}: epoch shape mismatch, expected (*,{expected_channels},{expected_n_times}), "
            f"got {data.shape}"
        )


def _task_run_epochs(
    raw: mne.io.BaseRaw,
    subject: str,
    run: str,
    file_path: Path,
    cfg: DatasetConfig,
    expected_n_times: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    inv_event_id = {v: k for k, v in event_id.items()}
    present_desc = {inv_event_id[c] for c in np.unique(events[:, 2]) if c in inv_event_id}
    if not present_desc.issubset(TASK_EVENT_DESCS):
        raise ValueError(f"{file_path}: unexpected annotations {sorted(present_desc)}")
    epochs = mne.Epochs(
        raw,
        events,
        event_id={k: v for k, v in event_id.items() if k in TASK_EVENT_DESCS},
        tmin=cfg.tmin,
        tmax=cfg.tmax,
        baseline=None,
        preload=True,
        proj=False,
        reject_by_annotation=False,
        verbose="ERROR",
    )
    X = epochs.get_data(copy=False).astype(np.float32, copy=False)
    _assert_epoch_shape(X, len(raw.ch_names), expected_n_times, f"{subject}{run} ({file_path.name})")
    y: List[int] = []
    rows: List[Dict[str, Any]] = []
    for idx, code in enumerate(epochs.events[:, 2]):
        desc = inv_event_id.get(int(code))
        if desc is None:
            raise ValueError(f"{file_path}: unknown event code {code} in epochs.")
        label = map_task_event_to_label(run, desc)
        y.append(label)
        rows.append(
            {
                "subject": subject,
                "run": run,
                "run_kind": RUN_KIND_BY_RUN[run],
                "task_type": TASK_TYPE_BY_RUN[run],
                "label": int(label),
                "label_name": LABEL_TO_NAME[int(label)],
                "event_desc": str(desc),
                "file": str(file_path),
            }
        )
    return X, np.asarray(y, dtype=np.int64), rows


def _baseline_windows(
    raw: mne.io.BaseRaw,
    subject: str,
    run: str,
    file_path: Path,
    cfg: DatasetConfig,
    expected_n_times: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    anns = raw.annotations
    idxs = [i for i, d in enumerate(anns.description) if str(d) == "T0"]
    if not idxs:
        warnings.warn(
            f"{file_path}: baseline run {run} has no T0 annotation; falling back to full recording span",
            RuntimeWarning,
        )
        onset_s = 0.0
        dur_s = raw.n_times / float(raw.info["sfreq"])
    else:
        i0 = idxs[0]
        onset_s = float(anns.onset[i0])
        dur_s = float(anns.duration[i0])
    sfreq = float(raw.info["sfreq"])
    stride = int(round(cfg.baseline_stride_sec * sfreq))
    if stride <= 0:
        raise ValueError(f"{file_path}: baseline stride <=0 after rounding, cfg.baseline_stride_sec={cfg.baseline_stride_sec}")
    start_sample = max(0, int(round(onset_s * sfreq)))
    end_sample = min(raw.n_times, int(round((onset_s + dur_s) * sfreq)))
    if end_sample - start_sample < expected_n_times:
        warnings.warn(
            f"{file_path}: baseline annotation too short (span_samples={end_sample-start_sample}); "
            "falling back to full recording span for baseline windowing",
            RuntimeWarning,
        )
        start_sample = 0
        end_sample = raw.n_times
    if end_sample - start_sample < expected_n_times:
        raise ValueError(
            f"{file_path}: baseline recording too short for window length {expected_n_times}; "
            f"span_samples={end_sample-start_sample}"
        )
    starts = np.arange(start_sample, end_sample - expected_n_times + 1, stride, dtype=int)
    if starts.size == 0:
        raise ValueError(f"{file_path}: no baseline windows generated")
    chunks = []
    rows: List[Dict[str, Any]] = []
    for s in starts:
        x = raw.get_data(start=int(s), stop=int(s + expected_n_times))
        if x.shape != (len(raw.ch_names), expected_n_times):
            raise ValueError(
                f"{subject}{run} ({file_path.name}): baseline window shape mismatch at sample {s}; got {x.shape}, "
                f"expected ({len(raw.ch_names)}, {expected_n_times})"
            )
        chunks.append(x.astype(np.float32, copy=False))
        rows.append(
            {
                "subject": subject,
                "run": run,
                "run_kind": RUN_KIND_BY_RUN[run],
                "task_type": TASK_TYPE_BY_RUN[run],
                "label": 0,
                "label_name": LABEL_TO_NAME[0],
                "event_desc": "T0",
                "file": str(file_path),
            }
        )
    X = np.stack(chunks, axis=0)
    y = np.zeros((X.shape[0],), dtype=np.int64)
    _assert_epoch_shape(X, len(raw.ch_names), expected_n_times, f"{subject}{run} ({file_path.name})")
    return X, y, rows


def _load_single_run(
    file_path: Path,
    subject: str,
    run: str,
    cfg: DatasetConfig,
    expected_n_times: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any], List[str]]:
    raw = mne.io.read_raw_edf(file_path, preload=cfg.preload, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if not math.isclose(sfreq, float(cfg.sfreq_expected), rel_tol=0, abs_tol=1e-6):
        warnings.warn(
            f"{file_path}: unexpected sfreq={sfreq}, resampling to expected={cfg.sfreq_expected}",
            RuntimeWarning,
        )
        raw.load_data()
        raw.resample(cfg.sfreq_expected, npad="auto", verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        if not math.isclose(sfreq, float(cfg.sfreq_expected), rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"{file_path}: resample failed, sfreq={sfreq}, expected={cfg.sfreq_expected}")
    original_names = list(raw.ch_names)
    cleaned_names, rename_map = _canonical_channel_map(original_names)
    raw.rename_channels(rename_map)
    picks = _pick_channel_list(list(raw.ch_names), cfg)
    pre_nchan = len(original_names)
    raw.pick(picks)
    post_nchan = len(raw.ch_names)
    raw.load_data()
    _apply_preprocessing(raw, cfg)

    if run in BASELINE_RUNS:
        X, y, rows = _baseline_windows(raw, subject, run, file_path, cfg, expected_n_times)
    else:
        X, y, rows = _task_run_epochs(raw, subject, run, file_path, cfg, expected_n_times)
    meta = pd.DataFrame(rows, columns=META_COLUMNS)
    preview = {
        "subject": subject,
        "run": run,
        "file": str(file_path),
        "sfreq": sfreq,
        "pre_clean_nchan": pre_nchan,
        "post_pick_nchan": post_nchan,
        "n_epochs": int(X.shape[0]),
        "n_channels": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "run_kind": RUN_KIND_BY_RUN[run],
        "task_type": TASK_TYPE_BY_RUN[run],
        "unique_event_descs": sorted(meta["event_desc"].unique().tolist()),
    }
    return X, y, meta, preview, picks


def _cache_paths(cfg: DatasetConfig, subjects: Sequence[str]) -> Tuple[Path, Path]:
    cache_dir = ensure_dir(cfg.cache_dir)
    payload = {
        "loader_version": 1,
        "dataset_cfg": asdict(cfg),
        "subjects": list(subjects),
    }
    key = sha1_of_jsonable(payload)
    return cache_dir / f"epochs_{key}.npz", cache_dir / f"meta_{key}.csv.gz"


def load_dataset(
    cfg: DatasetConfig,
    subjects: Optional[Sequence[str]] = None,
    return_debug: bool = False,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame] | Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    cfg.validate()
    subjects_list = list(subjects) if subjects is not None else (list(cfg.subjects) if cfg.subjects is not None else discover_subjects(cfg.data_root))
    if not subjects_list:
        raise ValueError("No subjects provided/found.")
    subjects_list = sorted(subjects_list)
    cache_npz, cache_meta = _cache_paths(cfg, subjects_list)
    if cfg.cache_enabled and cache_npz.exists() and cache_meta.exists():
        npz = np.load(cache_npz, allow_pickle=False)
        X = npz["X"].astype(np.float32, copy=False)
        y = npz["y"].astype(np.int64, copy=False)
        meta = pd.read_csv(cache_meta)
        meta = meta[META_COLUMNS].copy()
        picked_channels: List[str]
        if cfg.channels:
            picked_channels = [clean_channel_name(ch) for ch in cfg.channels]
        elif cfg.channel_mode == "motor23":
            picked_channels = list(DEFAULT_MOTOR_CHANNELS)
        else:
            # Reconstruct all64 channel order from the first available EDF header.
            first_file: Optional[Path] = None
            for subject in subjects_list:
                for run in ALL_RUN_IDS:
                    cand = subject_run_path(cfg.data_root, subject, run)
                    if cand.exists():
                        first_file = cand
                        break
                if first_file is not None:
                    break
            if first_file is None:
                raise FileNotFoundError("Could not reconstruct all64 channel order from cache: no EDF file found.")
            raw_head = mne.io.read_raw_edf(first_file, preload=False, verbose="ERROR")
            picked_channels, _ = _canonical_channel_map(raw_head.ch_names)
        debug = {
            "cache_hit": True,
            "cache_npz": str(cache_npz),
            "cache_meta": str(cache_meta),
            "run_previews": [],
            "picked_channels": picked_channels,
        }
        return (X, y, meta, debug) if return_debug else (X, y, meta)

    expected_n_times = compute_epoch_n_times(cfg.sfreq_expected, cfg.tmin, cfg.tmax)
    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    all_meta: List[pd.DataFrame] = []
    run_previews: List[Dict[str, Any]] = []
    expected_n_channels: Optional[int] = None
    picked_channels_ref: Optional[List[str]] = None
    tqdm = get_tqdm()
    for subject in tqdm(subjects_list, desc="Subjects"):
        for run in ALL_RUN_IDS:
            file_path = subject_run_path(cfg.data_root, subject, run)
            if not file_path.exists():
                raise FileNotFoundError(f"Missing EDF file: {file_path}")
            Xr, yr, mr, preview, picked = _load_single_run(file_path, subject, run, cfg, expected_n_times)
            if expected_n_channels is None:
                expected_n_channels = Xr.shape[1]
                picked_channels_ref = list(picked)
            elif Xr.shape[1] != expected_n_channels:
                raise ValueError(
                    f"Channel count mismatch before concatenation at {file_path}: expected {expected_n_channels}, got {Xr.shape[1]}"
                )
            if Xr.shape[2] != expected_n_times:
                raise ValueError(
                    f"Time length mismatch before concatenation at {file_path}: expected {expected_n_times}, got {Xr.shape[2]}"
                )
            if picked_channels_ref is not None and list(picked) != picked_channels_ref:
                raise ValueError(
                    f"Channel order mismatch at {file_path}. Expected {picked_channels_ref}, got {list(picked)}"
                )
            all_X.append(Xr.astype(np.float32, copy=False))
            all_y.append(yr.astype(np.int64, copy=False))
            all_meta.append(mr)
            run_previews.append(preview)

    X = np.concatenate(all_X, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(all_y, axis=0).astype(np.int64, copy=False)
    meta = pd.concat(all_meta, axis=0, ignore_index=True)[META_COLUMNS]

    if X.shape[0] != len(y) or X.shape[0] != len(meta):
        raise ValueError(f"Concatenation mismatch: X={X.shape}, y={y.shape}, meta={meta.shape}")
    if not np.isfinite(X).all():
        bad = np.argwhere(~np.isfinite(X))
        raise ValueError(f"X contains NaN/Inf, first bad index={bad[0].tolist() if len(bad) else 'unknown'}")

    if cfg.cache_enabled:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, X=X, y=y)
        meta.to_csv(cache_meta, index=False, compression="gzip")

    debug = {
        "cache_hit": False,
        "cache_npz": str(cache_npz),
        "cache_meta": str(cache_meta),
        "run_previews": run_previews,
        "picked_channels": picked_channels_ref or [],
    }
    return (X, y, meta, debug) if return_debug else (X, y, meta)


def preview_subject_shapes(cfg: DatasetConfig, subject: str) -> pd.DataFrame:
    cfg_no_cache = DatasetConfig(**{**asdict(cfg), "cache_enabled": False})
    _, _, _, debug = load_dataset(cfg_no_cache, subjects=[subject], return_debug=True)
    rows = [
        {
            "run": p["run"],
            "run_kind": p["run_kind"],
            "task_type": p["task_type"],
            "n_epochs": p["n_epochs"],
            "n_channels": p["n_channels"],
            "n_times": p["n_times"],
            "unique_event_descs": ",".join(p["unique_event_descs"]),
        }
        for p in debug["run_previews"]
    ]
    return pd.DataFrame(rows)


def audit_dataset(
    cfg: DatasetConfig,
    subjects: Optional[Sequence[str]] = None,
    preview_subject: Optional[str] = None,
) -> Dict[str, Any]:
    cfg.validate()
    subjects_list = list(subjects) if subjects is not None else (list(cfg.subjects) if cfg.subjects is not None else discover_subjects(cfg.data_root))
    subjects_list = sorted(subjects_list)
    if not subjects_list:
        raise ValueError("No subjects found for audit")

    missing_runs: Dict[str, List[str]] = {}
    file_counts: Dict[str, int] = {}
    unique_sfreqs = set()
    unique_nchan_pre = set()
    unique_nchan_post = set()
    channel_clean_preview: List[Tuple[str, str, str]] = []
    tqdm = get_tqdm()

    header_scan_subjects = subjects_list
    for si, subject in enumerate(tqdm(header_scan_subjects, desc="Audit headers")):
        sdir = Path(cfg.data_root) / subject
        expected = expected_subject_run_files(subject)
        present = sorted(p.name for p in sdir.glob("*.edf"))
        file_counts[subject] = len(present)
        missing = sorted(set(expected) - set(present))
        if missing:
            missing_runs[subject] = missing
        for run in ALL_RUN_IDS:
            f = subject_run_path(cfg.data_root, subject, run)
            if not f.exists():
                continue
            raw = mne.io.read_raw_edf(f, preload=False, verbose="ERROR")
            unique_sfreqs.add(float(raw.info["sfreq"]))
            unique_nchan_pre.add(int(raw.info["nchan"]))
            cleaned, _ = _canonical_channel_map(raw.ch_names)
            picks = _pick_channel_list(cleaned, cfg)
            unique_nchan_post.add(len(picks))
            if si == 0 and run == "R03":
                case_preview = canonical_to_montage_preview(cleaned[:10], cfg.montage_name)
                channel_clean_preview = [(raw.ch_names[i], cleaned[i], case_preview[i][1]) for i in range(min(10, len(cleaned)))]

    preview_subject = preview_subject or subjects_list[0]
    shape_preview_df = preview_subject_shapes(cfg, preview_subject)
    X, y, meta, debug = load_dataset(cfg, subjects=subjects_list, return_debug=True)
    label_counts = pd.Series(y).value_counts().sort_index().to_dict()
    label_counts_named = {LABEL_TO_NAME[int(k)]: int(v) for k, v in label_counts.items()}
    by_run_kind = (
        meta.groupby(["run_kind", "label_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["run_kind", "label_name"])
        .to_dict(orient="records")
    )
    report = {
        "subject_count": len(discover_subjects(cfg.data_root)),
        "audit_subject_count": len(subjects_list),
        "audited_subjects": subjects_list,
        "file_counts_by_subject": file_counts,
        "run_completeness_missing": missing_runs,
        "unique_sfreq_values": sorted(unique_sfreqs),
        "unique_channel_counts_pre": sorted(unique_nchan_pre),
        "unique_channel_counts_post_pick": sorted(unique_nchan_post),
        "channel_cleaning_preview": [
            {"raw": raw, "cleaned": cleaned, "montage_name": montage_name}
            for raw, cleaned, montage_name in channel_clean_preview
        ],
        "per_run_epoch_shape_preview_subject": preview_subject,
        "per_run_epoch_shape_preview": shape_preview_df.to_dict(orient="records"),
        "label_counts_overall": label_counts_named,
        "label_counts_by_run_kind": by_run_kind,
        "dtype_checks": {"X_dtype": str(X.dtype), "y_dtype": str(y.dtype)},
        "nan_inf_check": {
            "has_nan": bool(np.isnan(X).any()),
            "has_inf": bool(np.isinf(X).any()),
        },
        "dataset_shape": {"X": list(X.shape), "y": list(y.shape), "meta": [int(meta.shape[0]), int(meta.shape[1])]},
        "cache_info": {"cache_hit": bool(debug["cache_hit"]), "cache_npz": debug["cache_npz"], "cache_meta": debug["cache_meta"]},
        "picked_channels": debug.get("picked_channels", []),
    }
    return report
