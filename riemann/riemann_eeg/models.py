"""Classifier wrappers for Riemannian pipelines."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from .features import TangentSpaceBandModel, compute_covariances, filter_bank_covariances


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
    clean = {k: v for k, v in params.items() if k in accepted}
    return clean


def _require_pyriemann_mdm():
    try:
        from pyriemann.classification import MDM
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pyriemann is required. Install with `pip install pyriemann`.") from exc
    return MDM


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
    bands: Sequence[Sequence[float]]
    filter_bank_enabled: bool
    filter_order: int
    cov_estimator: str
    spd_epsilon: float
    spd_tol: float
    logreg_params: Dict
    ts_band_model_: TangentSpaceBandModel | None = None
    cov_info_: Dict = field(default_factory=dict)
    pipe_: object | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        LogisticRegression, StandardScaler, Pipeline = _require_sklearn()
        self.classes_ = np.unique(y)
        if self.filter_bank_enabled:
            self.ts_band_model_ = TangentSpaceBandModel(
                sfreq=self.sfreq,
                bands=[tuple(map(float, b)) for b in self.bands],
                order=int(self.filter_order),
                cov_estimator=self.cov_estimator,
                spd_epsilon=float(self.spd_epsilon),
                spd_tol=float(self.spd_tol),
            )
            Xf = self.ts_band_model_.fit_transform(X)
            self.cov_info_ = {"mode": "filter_bank_ts_concat", "spd_fix_counts": self.ts_band_model_.spd_fix_counts_}
        else:
            covs, cov_info = compute_covariances(X, estimator=self.cov_estimator, spd_epsilon=self.spd_epsilon, spd_tol=self.spd_tol)
            self.cov_info_ = {"mode": "single_band_ts", **cov_info}
            from pyriemann.tangentspace import TangentSpace

            ts = TangentSpace(metric="riemann")
            Xf = ts.fit_transform(covs)
            self.ts_band_model_ = None
            self._single_ts = ts
        lr = LogisticRegression(**_sanitize_logreg_params(LogisticRegression, self.logreg_params))
        self.pipe_ = Pipeline([("scaler", StandardScaler()), ("clf", lr)])
        self.pipe_.fit(Xf, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if self.filter_bank_enabled:
            assert self.ts_band_model_ is not None
            return self.ts_band_model_.transform(X)
        covs, _ = compute_covariances(X, estimator=self.cov_estimator, spd_epsilon=self.spd_epsilon, spd_tol=self.spd_tol)
        return self._single_ts.transform(covs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.pipe_ is None:
            raise RuntimeError("Model not fit")
        Xf = self._transform(X)
        return self.pipe_.predict_proba(Xf)


@dataclass
class MDMClassifier(BaseClassifierWrapper):
    sfreq: float
    bands: Sequence[Sequence[float]]
    filter_bank_enabled: bool
    filter_order: int
    cov_estimator: str
    spd_epsilon: float
    spd_tol: float
    mdm_metric: str = "riemann"
    mdm_models_: List[object] = field(default_factory=list)

    def fit(self, X: np.ndarray, y: np.ndarray):
        MDM = _require_pyriemann_mdm()
        self.classes_ = np.unique(y)
        self.mdm_models_ = []
        if self.filter_bank_enabled:
            covs_by_band, _ = filter_bank_covariances(
                X,
                self.sfreq,
                self.bands,
                order=self.filter_order,
                estimator=self.cov_estimator,
                spd_epsilon=self.spd_epsilon,
                spd_tol=self.spd_tol,
            )
            for covs in covs_by_band:
                mdm = MDM(metric=self.mdm_metric)
                mdm.fit(covs, y)
                self.mdm_models_.append(mdm)
        else:
            covs, _ = compute_covariances(X, estimator=self.cov_estimator, spd_epsilon=self.spd_epsilon, spd_tol=self.spd_tol)
            mdm = MDM(metric=self.mdm_metric)
            mdm.fit(covs, y)
            self.mdm_models_.append(mdm)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.mdm_models_:
            raise RuntimeError("Model not fit")
        if self.filter_bank_enabled:
            covs_by_band, _ = filter_bank_covariances(
                X,
                self.sfreq,
                self.bands,
                order=self.filter_order,
                estimator=self.cov_estimator,
                spd_epsilon=self.spd_epsilon,
                spd_tol=self.spd_tol,
            )
            scores = []
            for covs, mdm in zip(covs_by_band, self.mdm_models_):
                d = mdm.transform(covs)  # distances, lower is better
                d = np.asarray(d, dtype=float)
                inv = np.exp(-(d - d.min(axis=1, keepdims=True)))
                inv /= inv.sum(axis=1, keepdims=True)
                scores.append(inv)
            return np.mean(scores, axis=0)
        covs, _ = compute_covariances(X, estimator=self.cov_estimator, spd_epsilon=self.spd_epsilon, spd_tol=self.spd_tol)
        d = self.mdm_models_[0].transform(covs)
        d = np.asarray(d, dtype=float)
        inv = np.exp(-(d - d.min(axis=1, keepdims=True)))
        inv /= inv.sum(axis=1, keepdims=True)
        return inv


def make_classifier(stage_cfg: Dict, cfg: Dict, sfreq: float) -> BaseClassifierWrapper:
    feat_cfg = cfg["features"]
    fb_cfg = feat_cfg["filter_bank"]
    bands = fb_cfg.get("bands", [])
    fusion = fb_cfg.get("fusion", "ts_concat")
    kind = stage_cfg.get("kind", "ts_logreg")
    if kind == "fb_mdm_fusion":
        kind = "mdm"
        filter_bank_enabled = True
    elif kind == "mdm":
        filter_bank_enabled = bool(fb_cfg.get("enabled", False) and fusion == "mdm_fusion")
    elif kind == "ts_logreg":
        filter_bank_enabled = bool(fb_cfg.get("enabled", False) and fusion == "ts_concat")
    else:
        raise ValueError(f"Unsupported classifier kind: {kind}")

    common = dict(
        sfreq=float(sfreq),
        bands=bands,
        filter_bank_enabled=filter_bank_enabled,
        filter_order=int(fb_cfg.get("order", 4)),
        cov_estimator=feat_cfg.get("cov_estimator", "oas"),
        spd_epsilon=float(feat_cfg.get("spd_epsilon", 1e-6)),
        spd_tol=float(feat_cfg.get("spd_tol", 1e-10)),
    )
    if kind == "ts_logreg":
        return TSLogRegClassifier(logreg_params=cfg["model"]["logreg"], **common)
    return MDMClassifier(mdm_metric=cfg["model"]["mdm"].get("metric", "riemann"), **common)
