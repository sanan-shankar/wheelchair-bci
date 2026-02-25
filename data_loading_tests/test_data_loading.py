from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import mne


# ----------------------------
# Configuration / Label schema
# ----------------------------

# We will use a unified 5-class scheme:
# 0 = REST/IDLE (T0 segments from task runs, plus baseline windows from R01/R02)
# 1 = LEFT_FIST
# 2 = RIGHT_FIST
# 3 = BOTH_FISTS
# 4 = BOTH_FEET
LABELS: Dict[int, str] = {
    0: "REST",
    1: "LEFT_FIST",
    2: "RIGHT_FIST",
    3: "BOTH_FISTS",
    4: "BOTH_FEET",
}

# Runs meaning (EEGMMIDB convention)
# Baseline: R01 (eyes open), R02 (eyes closed)
# Executed:  R03 (L/R), R05 (Fists/Feet), R07 (L/R), R09 (Fists/Feet), R11 (L/R), R13 (Fists/Feet)
# Imagined:  R04 (L/R), R06 (Fists/Feet), R08 (L/R), R10 (Fists/Feet), R12 (L/R), R14 (Fists/Feet)
BASELINE_RUNS = {1, 2}
EXECUTED_RUNS = {3, 5, 7, 9, 11, 13}
IMAGINED_RUNS = {4, 6, 8, 10, 12, 14}

LR_RUNS = {3, 4, 7, 8, 11, 12}          # T1=Left, T2=Right
FF_RUNS = {5, 6, 9, 10, 13, 14}          # T1=Fists, T2=Feet


@dataclass(frozen=True)
class EpochingConfig:
    sfreq_expected: float = 160.0
    bandpass: Tuple[float, float] = (8.0, 30.0)    # common MI band
    notch: Optional[float] = None                 # set to 50.0 if you see line noise
    tmin: float = 0.5                             # seconds after cue
    tmax: float = 4.0                             # seconds after cue
    baseline_kind: str = "t0+baseline"            # "t0+baseline" keeps both, as you requested

    # How to create REST examples from baseline runs:
    baseline_window_sec: float = 2.0
    baseline_step_sec: float = 2.0                # non-overlapping by default
    # For REST from task runs (T0 segments), we use the same epoch length as tmax-tmin:
    rest_from_t0: bool = True


@dataclass(frozen=True)
class ChannelConfig:
    # If None, use all channels in file.
    # Otherwise pick a motor-focused subset.
    pick_motor_subset: bool = True

    # Motor-focused subset (10-10 names).
    motor_chs: Tuple[str, ...] = (
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
        "Fz", "Pz"
    )


# ----------------------------
# Helpers: parsing + run types
# ----------------------------

_RUN_RE = re.compile(r"S(?P<subj>\d{3})R(?P<run>\d{2})\.edf$", re.IGNORECASE)

def parse_run_from_filename(edf_path: Path) -> Tuple[str, int]:
    """
    Extract subject like 'S001' and run number like 1..14 from filename 'S001R01.edf'.
    """
    m = _RUN_RE.search(edf_path.name)
    if not m:
        raise ValueError(f"Unexpected EDF filename: {edf_path.name}")
    subj = f"S{m.group('subj')}"
    run = int(m.group("run"))
    return subj, run

def _clean_channel_names(raw: mne.io.BaseRaw) -> None:
    """
    EEGMMIDB EDF files often have channel names with trailing dots like 'Fc5.' or 'C3..'.
    This normalises them to canonical 10-10 style, e.g. 'FC5', 'C3', 'FCZ', etc.
    """
    mapping = {}
    for ch in raw.ch_names:
        clean = ch.strip().replace(".", "")  # remove all dots
        clean = clean.upper()                # standardise case
        mapping[ch] = clean

    raw.rename_channels(mapping)        

def run_kind(run: int) -> str:
    if run in BASELINE_RUNS:
        return "baseline"
    if run in EXECUTED_RUNS:
        return "executed"
    if run in IMAGINED_RUNS:
        return "imagined"
    return "unknown"


def task_type(run: int) -> str:
    if run in LR_RUNS:
        return "LR"
    if run in FF_RUNS:
        return "FF"
    if run in BASELINE_RUNS:
        return "BL"
    return "UNK"


def label_from_event_id(run: int, event_id: int) -> Optional[int]:
    """
    Map EDF annotation event IDs to our unified labels.

    In EEGMMIDB:
    - T0 = rest
    - T1/T2 are task-specific:
        LR runs: T1=left, T2=right
        FF runs: T1=both fists, T2=both feet
    In MNE, annotations are often mapped via event_id dict, but we will use the integer
    codes after mne.events_from_annotations.
    """
    # Note: event_id numbers depend on the mapping produced by MNE.
    # We'll handle by looking at annotation descriptions instead of raw ints.
    raise NotImplementedError("We use description-based mapping; see load_one_edf().")


# ----------------------------
# Core loading functions
# ----------------------------

def _pick_channels(raw: mne.io.BaseRaw, ch_cfg: ChannelConfig) -> List[str]:
    if not ch_cfg.pick_motor_subset:
        return raw.ch_names

    available = set(raw.ch_names)
    picked = [ch for ch in ch_cfg.motor_chs if ch in available]
    if len(picked) < 10:
        # Fail loudly - if channel names don't match, you want to know immediately.
        raise RuntimeError(
            f"Motor subset picking failed; only picked {len(picked)} channels.\n"
            f"Example raw channels: {raw.ch_names[:10]} ...\n"
            f"Check montage / naming."
        )
    return picked


def _standardise_units_to_volts(raw: mne.io.BaseRaw) -> None:
    """
    MNE uses SI units (Volts) internally for EEG when loaded from EDF,
    but some datasets can come with scaling quirks. This is mostly a no-op,
    but kept here to emphasise that we operate in Volts.
    """
    # Nothing required; MNE raw.get_data() returns in Volts for EEG.
    return


def _apply_filters(raw: mne.io.BaseRaw, ep_cfg: EpochingConfig) -> None:
    l_freq, h_freq = ep_cfg.bandpass
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=False)
    if ep_cfg.notch is not None:
        raw.notch_filter(freqs=[ep_cfg.notch], verbose=False)


def _events_from_annotations_with_desc(raw: mne.io.BaseRaw):
    """
    Return events and a mapping dict {desc: code}.
    Descriptions are strings like 'T0', 'T1', 'T2'.
    """
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    # event_id maps desc -> int code
    return events, event_id


def _make_epochs_for_task_events(
    raw: mne.io.BaseRaw,
    run: int,
    events: np.ndarray,
    event_id: Dict[str, int],
    ep_cfg: EpochingConfig,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Create epochs for T1/T2 (and optionally T0) from a task run.
    Returns X, y, meta.
    """
    # Determine which descriptions exist
    inv_event_id = {v: k for k, v in event_id.items()}

    # Select event codes for T1/T2
    codes_t1 = [event_id["T1"]] if "T1" in event_id else []
    codes_t2 = [event_id["T2"]] if "T2" in event_id else []
    codes_t0 = [event_id["T0"]] if "T0" in event_id else []

    # Build list of (event_code, label)
    event_code_to_label: List[Tuple[int, int]] = []

    if run in LR_RUNS:
        # T1=Left, T2=Right
        if codes_t1: event_code_to_label.append((codes_t1[0], 1))
        if codes_t2: event_code_to_label.append((codes_t2[0], 2))
    elif run in FF_RUNS:
        # T1=Fists, T2=Feet
        if codes_t1: event_code_to_label.append((codes_t1[0], 3))
        if codes_t2: event_code_to_label.append((codes_t2[0], 4))

    # Build epochs for active classes
    active_event_ids = {inv_event_id[c]: c for c, _ in event_code_to_label}
    if len(active_event_ids) == 0:
        return np.empty((0, raw.info["nchan"], 0)), np.empty((0,), dtype=int), pd.DataFrame()

    epochs_active = mne.Epochs(
        raw,
        events=events,
        event_id=active_event_ids,
        tmin=ep_cfg.tmin,
        tmax=ep_cfg.tmax,
        baseline=None,
        preload=True,
        detrend=None,
        verbose=False,
    )

    X_active = epochs_active.get_data().astype(np.float32)  # (n, ch, t)
    # Map epoch event codes -> our labels
    y_active = []
    for e in epochs_active.events[:, 2]:
        desc = inv_event_id[e]  # 'T1'/'T2'
        if run in LR_RUNS:
            y_active.append(1 if desc == "T1" else 2)
        else:
            y_active.append(3 if desc == "T1" else 4)
    y_active = np.asarray(y_active, dtype=np.int64)

    meta_active = pd.DataFrame({
        "run": run,
        "run_kind": run_kind(run),
        "task_type": task_type(run),
        "event_desc": [inv_event_id[e] for e in epochs_active.events[:, 2]],
        "label": y_active,
        "label_name": [LABELS[i] for i in y_active],
        "tmin": ep_cfg.tmin,
        "tmax": ep_cfg.tmax,
    })

    # Optionally create REST epochs from T0 within task runs
    if ep_cfg.rest_from_t0 and ("T0" in event_id):
        # Create REST epochs of same length as active windows, aligned to T0 onsets.
        epochs_rest = mne.Epochs(
            raw,
            events=events,
            event_id={"T0": event_id["T0"]},
            tmin=ep_cfg.tmin,
            tmax=ep_cfg.tmax,
            baseline=None,
            preload=True,
            detrend=None,
            verbose=False,
        )
        X_rest = epochs_rest.get_data().astype(np.float32)
        y_rest = np.zeros((X_rest.shape[0],), dtype=np.int64)

        meta_rest = pd.DataFrame({
            "run": run,
            "run_kind": run_kind(run),
            "task_type": task_type(run),
            "event_desc": ["T0"] * X_rest.shape[0],
            "label": y_rest,
            "label_name": [LABELS[0]] * X_rest.shape[0],
            "tmin": ep_cfg.tmin,
            "tmax": ep_cfg.tmax,
        })

        X = np.concatenate([X_active, X_rest], axis=0)
        y = np.concatenate([y_active, y_rest], axis=0)
        meta = pd.concat([meta_active, meta_rest], ignore_index=True)
        return X, y, meta

    return X_active, y_active, meta_active


def _make_epochs_for_baseline_run(
    raw: mne.io.BaseRaw,
    run: int,
    ep_cfg: EpochingConfig,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Create REST windows from baseline runs (R01/R02).
    We do sliding windows of fixed length.
    """
    assert run in BASELINE_RUNS

    win = ep_cfg.baseline_window_sec
    step = ep_cfg.baseline_step_sec
    sf = raw.info["sfreq"]

    n_times_win = int(round(win * sf))
    n_times_step = int(round(step * sf))
    data = raw.get_data().astype(np.float32)  # (ch, t)

    X_list = []
    start = 0
    while start + n_times_win <= data.shape[1]:
        seg = data[:, start:start + n_times_win]
        X_list.append(seg)
        start += n_times_step

    if len(X_list) == 0:
        return np.empty((0, raw.info["nchan"], 0)), np.empty((0,), dtype=int), pd.DataFrame()

    X = np.stack(X_list, axis=0)  # (n, ch, t)
    y = np.zeros((X.shape[0],), dtype=np.int64)

    meta = pd.DataFrame({
        "run": run,
        "run_kind": run_kind(run),
        "task_type": task_type(run),
        "event_desc": ["BASELINE"] * X.shape[0],
        "label": y,
        "label_name": [LABELS[0]] * X.shape[0],
        "tmin": 0.0,
        "tmax": win,
    })
    return X, y, meta


def load_one_edf(
    edf_path: Path,
    ep_cfg: EpochingConfig,
    ch_cfg: ChannelConfig,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load one EDF, apply channel picking + filtering, then epoch into (X, y, meta).
    """
    subj, run = parse_run_from_filename(edf_path)

    raw = mne.io.read_raw_edf(edf_path.as_posix(), preload=True, verbose=False)
    _clean_channel_names(raw)

    # Basic sanity: sampling rate
    sf = float(raw.info["sfreq"])
    if abs(sf - ep_cfg.sfreq_expected) > 1e-3:
        raise RuntimeError(f"Unexpected sfreq {sf} in {edf_path.name}; expected {ep_cfg.sfreq_expected}")

    _standardise_units_to_volts(raw)

    # Set montage if possible (optional, helps later for topomaps).
    # EDF channel names should match standard 10-10 strings.
    try:
        montage = mne.channels.make_standard_montage("standard_1020")
        raw.set_montage(montage, match_case=False, on_missing="ignore", verbose=False)
    except Exception:
        pass

    picks = _pick_channels(raw, ch_cfg)
    raw.pick(picks)

    # Filtering
    _apply_filters(raw, ep_cfg)

    # Epoching
    if run in BASELINE_RUNS:
        X, y, meta = _make_epochs_for_baseline_run(raw, run, ep_cfg)
    else:
        events, event_id = _events_from_annotations_with_desc(raw)
        X, y, meta = _make_epochs_for_task_events(raw, run, events, event_id, ep_cfg)

    # Add subject + file info
    if len(meta) > 0:
        meta.insert(0, "subject", subj)
        meta.insert(1, "edf_file", edf_path.name)

    return X, y, meta


def load_dataset(
    files_dir: str | Path,
    ep_cfg: Optional[EpochingConfig] = None,
    ch_cfg: Optional[ChannelConfig] = None,
    subjects: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load many EDF files and concatenate into one big (X, y, meta).

    - files_dir should contain S001, S002, ...
    - If subjects is provided, restrict to those subject IDs like ['S001','S002'].
    """
    ep_cfg = ep_cfg or EpochingConfig()
    ch_cfg = ch_cfg or ChannelConfig()

    files_dir = Path(files_dir)
    if not files_dir.exists():
        raise FileNotFoundError(f"files_dir not found: {files_dir}")

    edf_paths: List[Path] = []
    for subj_dir in sorted(files_dir.glob("S[0-9][0-9][0-9]")):
        subj = subj_dir.name
        if subjects is not None and subj not in set(subjects):
            continue
        edf_paths.extend(sorted(subj_dir.glob(f"{subj}R*.edf")))

    if len(edf_paths) == 0:
        raise RuntimeError(f"No EDF files found under {files_dir}")

    X_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    meta_all: List[pd.DataFrame] = []

    for p in edf_paths:
        X, y, meta = load_one_edf(p, ep_cfg, ch_cfg)
        if X.shape[0] == 0:
            continue
        X_all.append(X)
        y_all.append(y)
        meta_all.append(meta)

    X_cat = np.concatenate(X_all, axis=0).astype(np.float32)
    y_cat = np.concatenate(y_all, axis=0).astype(np.int64)
    meta_cat = pd.concat(meta_all, ignore_index=True)

    return X_cat, y_cat, meta_cat


# ----------------------------
# Verification utilities
# ----------------------------

def summarise_loaded_data(X: np.ndarray, y: np.ndarray, meta: pd.DataFrame) -> None:
    print("X shape:", X.shape, "(n_epochs, n_channels, n_times)")
    print("y shape:", y.shape)
    print("Channels:", meta.iloc[0]["edf_file"], "example subject:", meta.iloc[0]["subject"])
    print("\nLabel counts:")
    vc = pd.Series(y).value_counts().sort_index()
    for k, v in vc.items():
        print(f"  {k} ({LABELS.get(int(k), 'UNK')}): {v}")

    print("\nRun_kind counts:")
    print(meta["run_kind"].value_counts())

    print("\nTask_type counts:")
    print(meta["task_type"].value_counts())

    # Executed vs Imagined counts for ACTIVE labels only
    active = meta[meta["label"] != 0]
    print("\nActive-only run_kind counts:")
    print(active["run_kind"].value_counts())


def quick_event_sanity_check(files_dir: str | Path, subject: str = "S001", run: int = 4) -> None:
    """
    Prints the annotation descriptions and a small sample of event times for a specific run,
    so you can confirm T0/T1/T2 look sane.
    """
    files_dir = Path(files_dir)
    edf = files_dir / subject / f"{subject}R{run:02d}.edf"
    raw = mne.io.read_raw_edf(edf.as_posix(), preload=False, verbose=False)
    _clean_channel_names(raw)

    print("File:", edf)
    print("sfreq:", raw.info["sfreq"])
    print("channels:", len(raw.ch_names))
    print("first 10 channel names:", raw.ch_names[:10])

    ann = raw.annotations
    print("\nAnnotations summary:")
    # Show unique descriptions
    descs = sorted(set(ann.description))
    print("unique descriptions:", descs)
    # Show first few annotation rows
    for i in range(min(10, len(ann))):
        print(f"{i:02d}: onset={ann.onset[i]:.3f}s duration={ann.duration[i]:.3f}s desc={ann.description[i]}")


def plot_psd_check(files_dir: str | Path, subject: str = "S001", run: int = 4, picks: Optional[List[str]] = None) -> None:
    import matplotlib.pyplot as plt

    files_dir = Path(files_dir)
    edf = files_dir / subject / f"{subject}R{run:02d}.edf"
    raw = mne.io.read_raw_edf(edf.as_posix(), preload=True, verbose=False)

    _clean_channel_names(raw)  # <-- IMPORTANT

    if picks is not None:
        # Compatible across MNE versions:
        raw.pick(picks)

    raw.compute_psd(fmin=1, fmax=40).plot(show=False)
    plt.show()

