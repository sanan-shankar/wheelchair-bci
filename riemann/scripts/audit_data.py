"""Audit EEGMMIDB files and loader assumptions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from riemann_eeg.config import resolve_config
from riemann_eeg.constants import FF_RUNS, LR_RUNS, SFREQ, event_desc_to_label, normalize_subjects
from riemann_eeg.dataset import load_eegmmidb_epochs
from riemann_eeg.epochs import n_times_from_window
from riemann_eeg.preprocess import clean_channel_names


PAIN_POINTS = [
    "1) Channel cleaning: strip dots + uppercase, then assert no duplicates.",
    "2) Baseline/task mismatch: baseline windows are sliced to exactly 561 samples.",
    "3) LR/FF mapping: central run map enforces T1/T2 semantics per run family.",
    "4) Subject leakage: all splits are by subject IDs only with overlap checks.",
    "5) REST imbalance: baseline retained; balanced metrics and class weights used.",
    "6) Covariance stability: shrinkage + SPD symmetrization/eigenvalue flooring.",
    "7) Filter-bank choices: TS-concat default, MDM fusion selectable.",
    "8) Reproducibility: seeds, saved split, resolved config, hashed caches.",
    "9) CPU speed: epoch/cov caches and subject-level loading.",
    "10) Error clarity: per-file context wrappers and shape/sfreq assertions.",
]


def _inspect_sample_channels(data_root: Path, subjects: list[str]) -> None:
    import mne

    for s in subjects[:1]:
        p = sorted((data_root / s).glob("*.edf"))[0]
        raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
        print("Sample EDF:", p)
        print("First 10 raw channels:", raw.ch_names[:10])
        print("First 10 cleaned:", clean_channel_names(raw.ch_names[:10]))
        break


def _mapping_sanity() -> None:
    checks = [("R03", "T1"), ("R03", "T2"), ("R05", "T1"), ("R05", "T2"), ("R04", "T1"), ("R06", "T2")]
    print("Label mapping sanity:")
    for run, desc in checks:
        lab, name = event_desc_to_label(run, desc)
        print(f"  {run} {desc} -> {lab} {name}")
    assert all(event_desc_to_label(r, "T1")[1] in {"LEFT", "FISTS"} for r in (LR_RUNS | FF_RUNS))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit EEGMMIDB dataset and loader assumptions.")
    p.add_argument("--subjects", nargs="*", default=["S001", "S002", "S003"], help="Subjects to audit")
    p.add_argument("--data-root", type=str, default=os.environ.get("EEGMMIDB_ROOT", "data/eegmmidb"))
    p.add_argument("--config", type=str, default=None, help="Optional config to merge")
    p.add_argument("--no-load", action="store_true", help="Skip full loader pass; only inspect raw files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    subjects = normalize_subjects(args.subjects)
    data_root = Path(args.data_root)
    print(f"Audit subjects: {subjects}")
    print(f"Data root: {data_root}")
    print(f"Expected sfreq: {SFREQ}")
    print(f"Epoch n_times (0.5..4.0s): {n_times_from_window(SFREQ, 0.5, 4.0)}")
    _inspect_sample_channels(data_root, subjects)
    _mapping_sanity()
    print("\nPain points handled:")
    for line in PAIN_POINTS:
        print(" ", line)

    if args.no_load:
        return

    cfg = resolve_config(args.config) if args.config else resolve_config()
    cfg["paths"]["data_root"] = str(data_root)
    cfg["data"]["subjects"] = subjects
    X, y, meta = load_eegmmidb_epochs(cfg, subjects=subjects)
    print("\nLoader contract:")
    print(" X:", X.shape, X.dtype)
    print(" y:", y.shape, y.dtype, "labels:", {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})
    print(" meta columns:", list(meta.columns))
    unique_events = sorted(meta["event_desc"].astype(str).str.upper().unique().tolist())
    print(" unique events in extracted epochs:", unique_events)
    summary = (
        meta.groupby(["subject", "run_kind", "task_type", "label_name"], dropna=False)
        .size()
        .reset_index(name="n_epochs")
        .sort_values(["subject", "run_kind", "task_type", "label_name"])
    )
    with pd.option_context("display.max_rows", 200, "display.max_columns", 20, "display.width", 140):
        print("\nEpoch summary:")
        print(summary)
    by_run_kind = (
        meta.groupby(["run_kind", "label_name"], dropna=False)
        .size()
        .reset_index(name="n_epochs")
        .sort_values(["run_kind", "label_name"])
    )
    with pd.option_context("display.max_rows", 50, "display.max_columns", 10, "display.width", 120):
        print("\nLabel counts by run_kind:")
        print(by_run_kind)
    if "baseline_dropped_samples" in meta.columns:
        dropped = meta.loc[meta["run_kind"] == "baseline", "baseline_dropped_samples"].dropna()
        if len(dropped):
            print("\nBaseline dropped samples (per baseline run epoch rows; identical within run):", sorted(set(map(int, dropped.tolist()))))


if __name__ == "__main__":
    main()
