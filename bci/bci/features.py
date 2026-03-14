from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

import numpy as np

try:
    from sklearn.base import BaseEstimator, ClassifierMixin
except ModuleNotFoundError:  # pragma: no cover - import guard for environments without sklearn
    class BaseEstimator:  # type: ignore[no-redef]
        pass

    class ClassifierMixin:  # type: ignore[no-redef]
        pass


class LDAWithWeights(BaseEstimator, ClassifierMixin):
    """LDA wrapper with sklearn-compatible params and best-effort sample-weight support.

    Older sklearn versions do not accept `sample_weight` in
    `LinearDiscriminantAnalysis.fit`, so fall back to setting class priors from
    the weight mass instead of silently ignoring the weights.
    """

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
        return self.model_.predict_proba(X)


def _build_classifier(stage_cfg, random_state: int):
    if stage_cfg.classifier == "linear_svm":
        from sklearn.svm import LinearSVC

        return LinearSVC(C=float(stage_cfg.svm_c), class_weight="balanced", random_state=random_state)
    if stage_cfg.classifier == "lda_shrinkage":
        return LDAWithWeights(solver=stage_cfg.lda_solver, shrinkage=stage_cfg.lda_shrinkage)
    raise ValueError(f"Unsupported classifier: {stage_cfg.classifier}")


def build_stage_pipeline(stage_cfg, sfreq: float, random_state: int):
    """CSP spatial filters -> log variance -> linear classifier."""
    from mne.decoding import CSP
    from sklearn.pipeline import Pipeline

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
    return Pipeline([("csp", csp), ("clf", clf)])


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
    return steps.get("csp")
