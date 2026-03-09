"""Plotting utilities for sanity checks and explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from .constants import LABEL_NAMES, LABEL_REST
from .io_utils import ensure_dir


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], out_path: str | Path, title: str = "Confusion Matrix") -> Path:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cov_eigenspectra(class_mean_covs: Dict[int, np.ndarray], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for label, cov in sorted(class_mean_covs.items()):
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(eigvals, 1e-12)
        ax.plot(np.log10(eigvals[::-1]), label=LABEL_NAMES.get(int(label), str(label)))
    ax.set_title("Class-Mean Covariance Eigenspectra (log10)")
    ax.set_xlabel("Eigenvalue Rank")
    ax.set_ylabel("log10(eigenvalue)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _build_mne_info(channel_names: Sequence[str], sfreq: float):
    import mne

    info = mne.create_info(ch_names=list(channel_names), sfreq=float(sfreq), ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
    return info


def plot_logvar_topomaps(class_mean_covs: Dict[int, np.ndarray], channel_names: Sequence[str], sfreq: float, out_path: str | Path):
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    try:
        import mne
    except ImportError:  # pragma: no cover
        return None
    info = _build_mne_info(channel_names, sfreq)
    labels = sorted(class_mean_covs)
    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 3), dpi=150)
    if len(labels) == 1:
        axes = [axes]
    for ax, lab in zip(axes, labels):
        cov = class_mean_covs[lab]
        vals = np.log(np.maximum(np.diag(cov), 1e-12))
        mne.viz.plot_topomap(vals, info, axes=ax, show=False)
        ax.set_title(LABEL_NAMES.get(int(lab), str(lab)))
    fig.suptitle("Class Mean Log-Variance Topomaps")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_psd_erd_sanity(
    X: np.ndarray,
    y: np.ndarray,
    channel_names: Sequence[str],
    sfreq: float,
    channels: Iterable[str],
    out_path: str | Path,
):
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    idx_map = {c: i for i, c in enumerate(channel_names)}
    chosen = [c for c in channels if c in idx_map]
    if not chosen:
        return None
    rest_mask = np.asarray(y) == LABEL_REST
    active_mask = np.asarray(y) != LABEL_REST
    if not rest_mask.any() or not active_mask.any():
        return None
    fig, axes = plt.subplots(len(chosen), 1, figsize=(6, 2.5 * len(chosen)), dpi=150, sharex=True)
    if len(chosen) == 1:
        axes = [axes]
    for ax, ch in zip(axes, chosen):
        ci = idx_map[ch]
        f_r, p_r = welch(X[rest_mask, ci, :].reshape(-1, X.shape[-1]), fs=sfreq, axis=-1, nperseg=min(256, X.shape[-1]))
        f_a, p_a = welch(X[active_mask, ci, :].reshape(-1, X.shape[-1]), fs=sfreq, axis=-1, nperseg=min(256, X.shape[-1]))
        psd_r = p_r.mean(axis=0)
        psd_a = p_a.mean(axis=0)
        ax.plot(f_r, 10 * np.log10(np.maximum(psd_r, 1e-12)), label="REST")
        ax.plot(f_a, 10 * np.log10(np.maximum(psd_a, 1e-12)), label="ACTIVE")
        ax.set_title(f"PSD Sanity: {ch}")
        ax.set_ylabel("dB")
        ax.set_xlim(0, min(40, sfreq / 2))
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Hz")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_confusion_matrices_from_metrics(metrics_bundle: Dict, output_dir: str | Path) -> Dict[str, str]:
    output_dir = ensure_dir(output_dir)
    saved: Dict[str, str] = {}
    for stage, stage_metrics in metrics_bundle.items():
        for subset, vals in stage_metrics.items():
            cm = vals.get("confusion_matrix")
            if cm is None:
                continue
            labels = vals.get("label_names") or [str(x) for x in vals.get("labels", [])]
            out_path = output_dir / f"cm_{stage}_{subset}.png"
            plot_confusion_matrix(np.asarray(cm), labels, out_path, title=f"{stage} | {subset}")
            saved[f"{stage}:{subset}"] = str(out_path)
    return saved
