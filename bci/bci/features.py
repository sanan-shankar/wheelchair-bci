from __future__ import annotations

import inspect
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
except ModuleNotFoundError:  # pragma: no cover - import guard for environments without sklearn
    class BaseEstimator:  # type: ignore[no-redef]
        pass

    class ClassifierMixin:  # type: ignore[no-redef]
        pass

    class TransformerMixin:  # type: ignore[no-redef]
        pass


class LDAWithWeights(BaseEstimator, ClassifierMixin):
    """LDA wrapper with sklearn-compatible params and best-effort sample-weight support."""

    def __init__(self, solver: str = "lsqr", shrinkage: str | float | None = "auto"):
        self.solver = solver
        self.shrinkage = shrinkage

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {"solver": self.solver, "shrinkage": self.shrinkage}

    def set_params(self, **params: Any):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        fit_sig = inspect.signature(LinearDiscriminantAnalysis.fit)
        supports_sw = "sample_weight" in fit_sig.parameters
        priors = None
        if sample_weight is not None and not supports_sw:
            classes = np.unique(y)
            w_sums = np.array([float(np.sum(sample_weight[np.asarray(y) == c])) for c in classes], dtype=float)
            priors = (w_sums / w_sums.sum()) if w_sums.sum() > 0 else None
        self.model_ = LinearDiscriminantAnalysis(
            solver=self.solver,
            shrinkage=None if self.shrinkage == "none" else self.shrinkage,
            priors=priors,
        )
        if sample_weight is not None and supports_sw:
            self.model_.fit(X, y, sample_weight=sample_weight)
            self.sample_weight_mode_ = "native"
        else:
            self.model_.fit(X, y)
            self.sample_weight_mode_ = "priors_fallback" if sample_weight is not None else "none"
        self.classes_ = getattr(self.model_, "classes_", np.unique(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model_, "predict_proba"):
            return self.model_.predict_proba(X)
        scores = self.decision_function(X)
        if scores.ndim == 1:
            probs1 = 1.0 / (1.0 + np.exp(-scores))
            return np.column_stack([1.0 - probs1, probs1])
        ex = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        return ex / np.sum(ex, axis=1, keepdims=True)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.model_, "decision_function"):
            return self.model_.decision_function(X)
        if hasattr(self.model_, "predict_proba"):
            proba = self.model_.predict_proba(X)
            return proba if proba.shape[1] > 2 else proba[:, 1]
        raise AttributeError("Wrapped LDA model exposes neither decision_function nor predict_proba")


class TemporalDecimator(BaseEstimator, TransformerMixin):
    """Simple epoch-wise temporal decimator for 3D EEG arrays."""

    def __init__(self, decim: int = 1):
        self.decim = int(decim)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        if int(self.decim) < 1:
            raise ValueError("decim must be >= 1")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"TemporalDecimator expects 3D input, got shape={X.shape}")
        if self.decim == 1:
            return X
        return np.asarray(X[..., :: self.decim], dtype=np.float32)


class TemporalCropper(BaseEstimator, TransformerMixin):
    """Crop a 3D EEG epoch tensor in time using seconds relative to epoch start."""

    def __init__(self, sfreq: float, tmin_sec: Optional[float] = None, tmax_sec: Optional[float] = None):
        self.sfreq = float(sfreq)
        self.tmin_sec = tmin_sec
        self.tmax_sec = tmax_sec

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        self._indices_ = self._compute_indices(X)
        return self

    def _compute_indices(self, X: np.ndarray) -> slice:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"TemporalCropper expects 3D input, got shape={X.shape}")
        n_times = int(X.shape[-1])
        start = 0 if self.tmin_sec is None else int(round(float(self.tmin_sec) * self.sfreq))
        stop_inclusive = (n_times - 1) if self.tmax_sec is None else int(round(float(self.tmax_sec) * self.sfreq))
        if start < 0 or stop_inclusive < 0:
            raise ValueError(f"TemporalCropper indices must be >=0, got start={start}, stop={stop_inclusive}")
        if stop_inclusive >= n_times:
            stop_inclusive = n_times - 1
        if start > stop_inclusive:
            raise ValueError(
                f"TemporalCropper invalid crop for n_times={n_times}: start={start}, stop_inclusive={stop_inclusive}"
            )
        return slice(start, stop_inclusive + 1)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"TemporalCropper expects 3D input, got shape={X.shape}")
        sl = getattr(self, "_indices_", None)
        if sl is None:
            sl = self._compute_indices(X)
        return np.asarray(X[..., sl], dtype=np.float32)


class FilterBankCSPFeatures(BaseEstimator, TransformerMixin):
    """Filter-bank CSP transformer that outputs concatenated log-power CSP features."""

    def __init__(
        self,
        sfreq: float,
        bands: Sequence[Sequence[float]],
        n_components: int = 4,
        csp_reg: str | float | None = "oas",
        butter_order: int = 4,
        random_state: Optional[int] = None,
    ):
        self.sfreq = float(sfreq)
        self.bands = [tuple(map(float, b)) for b in bands]
        self.n_components = int(n_components)
        self.csp_reg = csp_reg
        self.butter_order = int(butter_order)
        self.random_state = random_state

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            "sfreq": self.sfreq,
            "bands": [tuple(b) for b in self.bands],
            "n_components": self.n_components,
            "csp_reg": self.csp_reg,
            "butter_order": self.butter_order,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def _bandpass(self, X: np.ndarray, l_freq: float, h_freq: float) -> np.ndarray:
        nyq = 0.5 * self.sfreq
        l = max(0.01, float(l_freq))
        h = min(float(h_freq), nyq - 0.01)
        if l >= h:
            raise ValueError(f"Invalid band for sfreq={self.sfreq}: ({l_freq}, {h_freq})")
        sos = butter(self.butter_order, [l, h], btype="bandpass", fs=self.sfreq, output="sos")
        return sosfiltfilt(sos, X, axis=-1).astype(np.float32, copy=False)

    def fit(self, X: np.ndarray, y: np.ndarray):
        from mne.decoding import CSP

        self.csp_models_: List[Any] = []
        self.bands_ = [tuple(b) for b in self.bands]
        for band in self.bands_:
            Xb = self._bandpass(X, band[0], band[1])
            csp = CSP(
                n_components=self.n_components,
                reg=self.csp_reg,
                log=True,
                transform_into="average_power",
                cov_est="epoch",
                rank="full",
                norm_trace=False,
            )
            csp.fit(Xb, y)
            self.csp_models_.append(csp)
        self.n_features_out_ = len(self.csp_models_) * self.n_components
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = []
        for band, csp in zip(self.bands_, self.csp_models_):
            Xb = self._bandpass(X, band[0], band[1])
            feats.append(np.asarray(csp.transform(Xb), dtype=np.float32))
        return np.concatenate(feats, axis=1).astype(np.float32, copy=False)

    def get_representative_csp(self):
        if not getattr(self, "csp_models_", None):
            return None
        mid = len(self.csp_models_) // 2
        return self.csp_models_[mid]


def _build_classifier(stage_cfg, random_state: int):
    if stage_cfg.classifier == "linear_svm":
        from sklearn.svm import LinearSVC

        return LinearSVC(C=float(stage_cfg.svm_c), class_weight="balanced", random_state=random_state)
    if stage_cfg.classifier == "lda_shrinkage":
        return LDAWithWeights(solver=stage_cfg.lda_solver, shrinkage=stage_cfg.lda_shrinkage)
    raise ValueError(f"Unsupported classifier: {stage_cfg.classifier}")


def build_stage_pipeline(stage_cfg, sfreq: float, random_state: int):
    from sklearn.pipeline import Pipeline

    ft = stage_cfg.feature_type
    decim = int(getattr(stage_cfg, "decim", 1))
    crop_tmin_sec = getattr(stage_cfg, "crop_tmin_sec", None)
    crop_tmax_sec = getattr(stage_cfg, "crop_tmax_sec", None)
    if crop_tmin_sec is not None or crop_tmax_sec is not None:
        if crop_tmin_sec is not None and crop_tmax_sec is not None:
            cropped_len = int(round((float(crop_tmax_sec) - float(crop_tmin_sec)) * float(sfreq))) + 1
        else:
            cropped_len = None
    else:
        cropped_len = None
    if cropped_len is not None and cropped_len <= 1:
        raise ValueError(
            f"Temporal crop too short for stage pipeline: crop_tmin_sec={crop_tmin_sec}, crop_tmax_sec={crop_tmax_sec}"
        )
    eff_sfreq = float(sfreq) / float(decim)
    pre_steps = []
    if crop_tmin_sec is not None or crop_tmax_sec is not None:
        pre_steps.append(
            ("crop", TemporalCropper(sfreq=float(sfreq), tmin_sec=crop_tmin_sec, tmax_sec=crop_tmax_sec))
        )
    if decim > 1:
        pre_steps.append(("decim", TemporalDecimator(decim=decim)))
    if ft in {"csp", "csp_lda"}:
        from mne.decoding import CSP

        clf_kind = "lda_shrinkage" if ft == "csp_lda" else stage_cfg.classifier
        if ft == "csp_lda" and clf_kind != "lda_shrinkage":
            clf_kind = "lda_shrinkage"
        if clf_kind != stage_cfg.classifier:
            stage_cfg = type(stage_cfg)(**{**stage_cfg.__dict__, "classifier": clf_kind})
        csp = CSP(
            n_components=stage_cfg.csp_n_components,
            reg=stage_cfg.csp_reg,
            log=True,
            transform_into="average_power",
            cov_est="epoch",
            rank="full",
            norm_trace=False,
        )
        clf = _build_classifier(stage_cfg, random_state)
        steps = list(pre_steps)
        steps.extend([("csp", csp), ("clf", clf)])
        return Pipeline(steps)
    if ft == "fbcsp":
        fb = FilterBankCSPFeatures(
            sfreq=eff_sfreq,
            bands=stage_cfg.bands,
            n_components=stage_cfg.csp_n_components,
            csp_reg=stage_cfg.csp_reg,
            random_state=random_state,
        )
        clf = _build_classifier(stage_cfg, random_state)
        steps = list(pre_steps)
        steps.extend([("fb", fb), ("clf", clf)])
        return Pipeline(steps)
    raise ValueError(f"Unsupported feature_type: {ft}")


def fit_pipeline_with_sample_weight(pipeline, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
    if sample_weight is None:
        return pipeline.fit(X, y)
    final_name, final_est = pipeline.steps[-1]
    sig = inspect.signature(final_est.fit)
    if "sample_weight" in sig.parameters:
        return pipeline.fit(X, y, **{f"{final_name}__sample_weight": sample_weight})
    return pipeline.fit(X, y)


def extract_representative_csp(pipeline):
    steps = getattr(pipeline, "named_steps", {})
    if "csp" in steps:
        return steps["csp"]
    if "fb" in steps and hasattr(steps["fb"], "get_representative_csp"):
        return steps["fb"].get_representative_csp()
    return None
