"""Preprocessing helpers for EEGMMIDB EDF recordings."""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence

import numpy as np

from .constants import SFREQ


def clean_channel_name(name: str) -> str:
    """Normalize EEGMMIDB EDF channel names like 'C3..' -> 'C3'."""
    return re.sub(r"\.", "", str(name)).upper().strip()


def clean_channel_names(names: Sequence[str]) -> List[str]:
    cleaned = [clean_channel_name(n) for n in names]
    if len(set(cleaned)) != len(cleaned):
        dupes = sorted({c for c in cleaned if cleaned.count(c) > 1})
        raise ValueError(f"Duplicate channels after cleaning: {dupes}")
    return cleaned


def validate_and_select_channels(raw, channel_cfg: dict) -> List[str]:
    cleaned = clean_channel_names(raw.ch_names)
    rename_map = {old: new for old, new in zip(raw.ch_names, cleaned)}
    raw.rename_channels(rename_map)
    montage = raw.get_montage()
    if montage is None:
        import mne

        raw.set_montage(
            mne.channels.make_standard_montage("standard_1005"),
            on_missing="raise",
            match_case=False,
            verbose="ERROR",
        )
    mode = channel_cfg.get("mode", "motor23")
    if mode == "all":
        return list(raw.ch_names)
    selected = list(channel_cfg.get("names", []))
    missing = [ch for ch in selected if ch not in raw.ch_names]
    if missing and channel_cfg.get("require_all", True):
        raise ValueError(f"Missing required channels after cleaning: {missing}")
    selected = [ch for ch in selected if ch in raw.ch_names]
    raw.pick(selected)
    return list(raw.ch_names)


def assert_sfreq(raw, expected: float = SFREQ, tol: float = 1e-6) -> None:
    sfreq = float(raw.info["sfreq"])
    if abs(sfreq - expected) > tol:
        raise ValueError(f"Unexpected sfreq={sfreq}; expected {expected}")


def apply_reference(raw, reference: str = "average") -> None:
    if reference in ("none", None, ""):
        return
    if reference == "average":
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
        return
    raise ValueError(f"Unsupported reference option: {reference}")


def apply_filters(raw, l_freq=None, h_freq=None, notch_freqs: Iterable[float] | None = None) -> None:
    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq=l_freq, h_freq=h_freq, method="iir", verbose="ERROR")
    notch_freqs = [float(x) for x in (notch_freqs or [])]
    if notch_freqs:
        raw.notch_filter(freqs=notch_freqs, method="iir", verbose="ERROR")


def rest_segment_sample_ranges(raw) -> List[tuple[int, int]]:
    sfreq = float(raw.info["sfreq"])
    ranges: List[tuple[int, int]] = []
    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        if str(desc).upper() != "T0":
            continue
        start = max(0, int(round(float(onset) * sfreq)))
        stop = min(raw.n_times, int(round((float(onset) + float(dur)) * sfreq)))
        if stop > start:
            ranges.append((start, stop))
    if not ranges and len(raw.annotations) == 0:
        ranges.append((0, raw.n_times))
    return ranges


def apply_rest_zscore_inplace(raw, eps: float = 1e-6) -> dict:
    ranges = rest_segment_sample_ranges(raw)
    if not ranges:
        return {"applied": False, "reason": "no_rest_segments"}
    pieces = [raw.get_data(start=s, stop=e, picks="eeg") for s, e in ranges if e > s]
    if not pieces:
        return {"applied": False, "reason": "empty_rest_segments"}
    ref = np.concatenate(pieces, axis=1)
    mu = ref.mean(axis=1, keepdims=True)
    sigma = ref.std(axis=1, keepdims=True)
    sigma = np.where(sigma < eps, 1.0, sigma)
    raw._data[:] = (raw._data - mu) / sigma  # noqa: SLF001 (intentional in-place normalization)
    return {"applied": True, "n_rest_samples": int(ref.shape[1])}
