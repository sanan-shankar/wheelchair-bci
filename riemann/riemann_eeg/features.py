"""Riemannian feature extraction and covariance helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _require_pyriemann():
    try:
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError("pyriemann is required. Install with `pip install pyriemann`.") from exc
    return Covariances, TangentSpace


def bandpass_epochs(X: np.ndarray, sfreq: float, band: Sequence[float], order: int = 4) -> np.ndarray:
    """Apply zero-phase IIR band-pass to epoch array (n,ch,t)."""
    if X.ndim != 3:
        raise ValueError(f"Expected X shape (n,ch,t), got {X.shape}")
    l_freq, h_freq = float(band[0]), float(band[1])
    if not (0 < l_freq < h_freq < sfreq / 2):
        raise ValueError(f"Invalid band {band} for sfreq={sfreq}")
    sos = butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    Y = sosfiltfilt(sos, X, axis=-1)
    return Y.astype(np.float32, copy=False)


def ensure_spd_cov(cov: np.ndarray, eps: float = 1e-6, tol: float = 1e-10) -> tuple[np.ndarray, bool]:
    cov = 0.5 * (cov + cov.T)
    eigvals = np.linalg.eigvalsh(cov)
    min_eig = float(eigvals.min())
    if min_eig > tol:
        return cov, False
    shift = max(float(eps), float(tol - min_eig + eps))
    cov = cov + np.eye(cov.shape[0], dtype=cov.dtype) * shift
    return cov, True


def ensure_spd_covs(covs: np.ndarray, eps: float = 1e-6, tol: float = 1e-10) -> tuple[np.ndarray, int]:
    covs = np.asarray(covs)
    fixed = np.empty_like(covs, dtype=np.float64 if covs.dtype == np.float64 else np.float32)
    n_fixed = 0
    for i in range(covs.shape[0]):
        fixed[i], changed = ensure_spd_cov(covs[i], eps=eps, tol=tol)
        n_fixed += int(changed)
    return fixed, n_fixed


def compute_covariances(X: np.ndarray, estimator: str = "oas", spd_epsilon: float = 1e-6, spd_tol: float = 1e-10):
    Covariances, _ = _require_pyriemann()
    if X.ndim != 3:
        raise ValueError(f"Expected X shape (n,ch,t), got {X.shape}")
    covs = Covariances(estimator=estimator).fit_transform(X)
    covs = 0.5 * (covs + np.swapaxes(covs, -1, -2))
    covs, n_fixed = ensure_spd_covs(covs, eps=spd_epsilon, tol=spd_tol)
    return covs.astype(np.float32, copy=False), {"n_spd_fixed": int(n_fixed), "estimator": estimator}


@dataclass
class TangentSpaceBandModel:
    """Per-band covariance + tangent-space models."""

    sfreq: float
    bands: List[Tuple[float, float]]
    order: int = 4
    cov_estimator: str = "oas"
    spd_epsilon: float = 1e-6
    spd_tol: float = 1e-10
    ts_models: list = field(default_factory=list)
    fitted_: bool = False
    spd_fix_counts_: List[int] = field(default_factory=list)

    def _compute_band_covs(self, X: np.ndarray, band: Tuple[float, float]):
        Xb = bandpass_epochs(X, self.sfreq, band, order=self.order)
        covs, info = compute_covariances(
            Xb,
            estimator=self.cov_estimator,
            spd_epsilon=self.spd_epsilon,
            spd_tol=self.spd_tol,
        )
        return covs, info

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        _, TangentSpace = _require_pyriemann()
        self.ts_models = []
        self.spd_fix_counts_ = []
        feats = []
        for band in self.bands:
            covs, info = self._compute_band_covs(X, band)
            ts = TangentSpace(metric="riemann")
            feats.append(ts.fit_transform(covs))
            self.ts_models.append(ts)
            self.spd_fix_counts_.append(info["n_spd_fixed"])
        self.fitted_ = True
        return np.concatenate(feats, axis=1).astype(np.float32, copy=False)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TangentSpaceBandModel must be fit before transform.")
        feats = []
        for band, ts in zip(self.bands, self.ts_models):
            covs, _ = self._compute_band_covs(X, band)
            feats.append(ts.transform(covs))
        return np.concatenate(feats, axis=1).astype(np.float32, copy=False)


def filter_bank_covariances(
    X: np.ndarray,
    sfreq: float,
    bands: Sequence[Sequence[float]],
    order: int = 4,
    estimator: str = "oas",
    spd_epsilon: float = 1e-6,
    spd_tol: float = 1e-10,
):
    covs_by_band = []
    infos = []
    for band in bands:
        Xb = bandpass_epochs(X, sfreq, band, order=order)
        covs, info = compute_covariances(Xb, estimator=estimator, spd_epsilon=spd_epsilon, spd_tol=spd_tol)
        covs_by_band.append(covs)
        infos.append(info)
    return covs_by_band, infos
