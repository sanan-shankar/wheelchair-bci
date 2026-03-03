"""Classifier wrappers for Riemannian pipelines."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .features import compute_covariances, tangent_space_fit_transform


def _require_sklearn():
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError("scikit-learn is required. Install with `pip install scikit-learn`.") from exc
    return LogisticRegression, StandardScaler, Pipeline


def _sanitize_logreg_params(LogisticRegression, params: Dict) -> Dict:
    sig = inspect.signature(LogisticRegression.__init__)
    accepted = set(sig.parameters)
    return {k: v for k, v in params.items() if k in accepted}


class BaseClassifierWrapper:
    classes_: np.ndarray

    def fit(self, X: np.ndarray, y: np.ndarray):  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class TSLogRegClassifier(BaseClassifierWrapper):
    sfreq: float
    cov_estimator: str
    spd_epsilon: float
    spd_tol: float
    logreg_params: Dict
    cov_info_: Dict = field(default_factory=dict)
    pipe_: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        LogisticRegression, StandardScaler, Pipeline = _require_sklearn()
        self.classes_ = np.unique(y)
        covs, cov_info = compute_covariances(
            X, estimator=self.cov_estimator, spd_epsilon=self.spd_epsilon, spd_tol=self.spd_tol
        )
        self.cov_info_ = {"mode": "single_band_ts", **cov_info}
        self._ts, Xf = tangent_space_fit_transform(covs)
        lr = LogisticRegression(**_sanitize_logreg_params(LogisticRegression, self.logreg_params))
        self.pipe_ = Pipeline([("scaler", StandardScaler()), ("clf", lr)])
        self.pipe_.fit(Xf, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        covs, _ = compute_covariances(
            X, estimator=self.cov_estimator, spd_epsilon=self.spd_epsilon, spd_tol=self.spd_tol
        )
        return self._ts.transform(covs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.pipe_ is None:
            raise RuntimeError("Model not fit")
        return self.pipe_.predict_proba(self._transform(X))


def make_classifier(stage_cfg: Dict, cfg: Dict, sfreq: float) -> BaseClassifierWrapper:
    kind = stage_cfg.get("kind", "ts_logreg")
    if kind != "ts_logreg":
        raise ValueError(f"Unsupported classifier kind: {kind}")
    feat_cfg = cfg["features"]
    return TSLogRegClassifier(
        sfreq=float(sfreq),
        cov_estimator=feat_cfg.get("cov_estimator", "oas"),
        spd_epsilon=float(feat_cfg.get("spd_epsilon", 1e-6)),
        spd_tol=float(feat_cfg.get("spd_tol", 1e-10)),
        logreg_params=cfg["model"]["logreg"],
    )
