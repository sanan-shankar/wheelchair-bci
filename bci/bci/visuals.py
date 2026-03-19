from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import os
import matplotlib
if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

from .utils import ensure_dir


def _canonical_to_montage_names(channel_names: Sequence[str], montage_name: str = "standard_1005") -> List[str]:
    montage = mne.channels.make_standard_montage(montage_name)
    upper_map = {ch.upper(): ch for ch in montage.ch_names}
    out = []
    for ch in channel_names:
        up = str(ch).upper()
        if up not in upper_map:
            raise ValueError(f"Channel {ch} not found in montage {montage_name} (after uppercase remap).")
        out.append(upper_map[up])
    return out


def make_plot_info(channel_names: Sequence[str], sfreq: float, montage_name: str = "standard_1005") -> mne.Info:
    plot_names = _canonical_to_montage_names(channel_names, montage_name=montage_name)
    info = mne.create_info(ch_names=plot_names, sfreq=float(sfreq), ch_types=["eeg"] * len(plot_names))
    info.set_montage(mne.channels.make_standard_montage(montage_name), on_missing="warn")
    return info


def _mean_psd_curve(X: np.ndarray, sfreq: float) -> Tuple[np.ndarray, np.ndarray]:
    if X.size == 0:
        return np.array([]), np.array([])
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1)
    curve = psd.mean(axis=(0, 1))
    return freqs, curve


def save_psd_rest_vs_active(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    sfreq: float,
    out_dir: str | Path,
    per_subject: bool = True,
    max_subjects: int = 3,
) -> List[str]:
    out_dir = ensure_dir(out_dir)
    saved: List[str] = []
    y = np.asarray(y)
    rest_mask = y == 0
    active_mask = y != 0
    fr, pr = _mean_psd_curve(X[rest_mask], sfreq)
    fa, pa = _mean_psd_curve(X[active_mask], sfreq)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    if fr.size:
        ax.semilogy(fr, pr + 1e-12, label="REST")
    if fa.size:
        ax.semilogy(fa, pa + 1e-12, label="ACTIVE")
    ax.set_xlim(4, 40)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (a.u.)")
    ax.set_title("PSD Rest vs Active (averaged)")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    out_path = out_dir / "psd_rest_vs_active_avg.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(out_path))

    if per_subject:
        subjects = sorted(meta["subject"].astype(str).unique().tolist())[: int(max_subjects)]
        for subject in subjects:
            sm = (meta["subject"].astype(str) == subject).to_numpy()
            fr, pr = _mean_psd_curve(X[sm & rest_mask], sfreq)
            fa, pa = _mean_psd_curve(X[sm & active_mask], sfreq)
            if fr.size == 0 and fa.size == 0:
                continue
            fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
            if fr.size:
                ax.semilogy(fr, pr + 1e-12, label="REST")
            if fa.size:
                ax.semilogy(fa, pa + 1e-12, label="ACTIVE")
            ax.set_xlim(4, 40)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("PSD (a.u.)")
            ax.set_title(f"PSD Rest vs Active ({subject})")
            ax.legend()
            ax.grid(True, alpha=0.2)
            fig.tight_layout()
            p = out_dir / f"psd_rest_vs_active_{subject}.png"
            fig.savefig(p, bbox_inches="tight")
            plt.close(fig)
            saved.append(str(p))
    return saved


def _bandpower_per_epoch_channel(X: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    if X.size == 0:
        return np.empty((0, X.shape[1] if X.ndim >= 2 else 0), dtype=np.float32)
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return np.zeros((X.shape[0], X.shape[1]), dtype=np.float32)
    trap = getattr(np, "trapezoid", None)
    if trap is None:
        trap = np.trapz
    bp = trap(psd[..., mask], freqs[mask], axis=-1)
    return bp.astype(np.float32, copy=False)


def save_erd_topomaps(
    X: np.ndarray,
    y: np.ndarray,
    channel_names: Sequence[str],
    sfreq: float,
    out_dir: str | Path,
    montage_name: str = "standard_1005",
) -> List[str]:
    out_dir = ensure_dir(out_dir)
    info = make_plot_info(channel_names, sfreq, montage_name=montage_name)
    y = np.asarray(y)
    rest_mask = y == 0
    active_mask = y != 0
    if not np.any(rest_mask) or not np.any(active_mask):
        return []
    mu_rest = _bandpower_per_epoch_channel(X[rest_mask], sfreq, 8.0, 13.0).mean(axis=0)
    mu_act = _bandpower_per_epoch_channel(X[active_mask], sfreq, 8.0, 13.0).mean(axis=0)
    be_rest = _bandpower_per_epoch_channel(X[rest_mask], sfreq, 13.0, 30.0).mean(axis=0)
    be_act = _bandpower_per_epoch_channel(X[active_mask], sfreq, 13.0, 30.0).mean(axis=0)
    mu_diff = (mu_act - mu_rest).astype(float)
    be_diff = (be_act - be_rest).astype(float)
    vmax = float(max(np.max(np.abs(mu_diff)), np.max(np.abs(be_diff)), 1e-12))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=140)
    mne.viz.plot_topomap(mu_diff, info, axes=axes[0], show=False, contours=0, vlim=(-vmax, vmax))
    axes[0].set_title("ERD proxy (Active - Rest) mu 8-13 Hz")
    mne.viz.plot_topomap(be_diff, info, axes=axes[1], show=False, contours=0, vlim=(-vmax, vmax))
    axes[1].set_title("ERD proxy (Active - Rest) beta 13-30 Hz")
    fig.tight_layout()
    out_path = out_dir / "erd_topomaps_mu_beta_active_minus_rest.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return [str(out_path)]


def _patterns_as_rows(patterns: np.ndarray, n_channels: int) -> np.ndarray:
    p = np.asarray(patterns)
    if p.ndim != 2:
        raise ValueError(f"Unexpected CSP patterns shape: {p.shape}")
    if p.shape[1] == n_channels:
        return p
    if p.shape[0] == n_channels:
        return p.T
    raise ValueError(f"Could not align CSP patterns shape {p.shape} to n_channels={n_channels}")


def _save_csp_patterns(csp, info: mne.Info, out_path: Path, title: str, max_components: int = 4) -> str | None:
    if csp is None or not hasattr(csp, "patterns_"):
        return None
    patterns = _patterns_as_rows(np.asarray(csp.patterns_), len(info.ch_names))
    n_comp = min(max_components, patterns.shape[0])
    fig, axes = plt.subplots(1, n_comp, figsize=(3.2 * n_comp, 3.2), dpi=140)
    if n_comp == 1:
        axes = [axes]
    vmax = float(np.max(np.abs(patterns[:n_comp])) or 1.0)
    for i in range(n_comp):
        mne.viz.plot_topomap(patterns[i], info, axes=axes[i], show=False, contours=0, vlim=(-vmax, vmax))
        axes[i].set_title(f"C{i + 1}")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def save_csp_pattern_topomaps(
    model,
    X: np.ndarray,
    y: np.ndarray,
    channel_names: Sequence[str],
    sfreq: float,
    out_dir: str | Path,
    montage_name: str = "standard_1005",
) -> List[str]:
    out_dir = ensure_dir(out_dir)
    info = make_plot_info(channel_names, sfreq, montage_name=montage_name)
    saved: List[str] = []
    stage_a_csp = None
    stage_b_csp = None
    try:
        stage_a_csp = model.get_stage_csp("stage_a")
    except Exception:
        stage_a_csp = None
    try:
        stage_b_csp = model.get_stage_csp("stage_b")
    except Exception:
        stage_b_csp = None

    if stage_a_csp is None or stage_b_csp is None:
        try:
            from mne.decoding import CSP
        except Exception:
            CSP = None
        if CSP is not None:
            if stage_a_csp is None:
                ya = (np.asarray(y) != 0).astype(int)
                stage_a_csp = CSP(n_components=min(4, len(channel_names)), reg="oas", log=True, transform_into="average_power")
                stage_a_csp.fit(X, ya)
            if stage_b_csp is None:
                mask = np.asarray(y) != 0
                if np.any(mask):
                    stage_b_csp = CSP(n_components=min(6, len(channel_names)), reg="oas", log=True, transform_into="average_power")
                    stage_b_csp.fit(X[mask], np.asarray(y)[mask])

    p1 = _save_csp_patterns(stage_a_csp, info, Path(out_dir) / "csp_patterns_stage_a.png", "CSP Patterns - Stage A (REST vs ACTIVE)")
    p2 = _save_csp_patterns(stage_b_csp, info, Path(out_dir) / "csp_patterns_stage_b.png", "CSP Patterns - Stage B (4-class ACTIVE)")
    for p in [p1, p2]:
        if p:
            saved.append(p)
    return saved
