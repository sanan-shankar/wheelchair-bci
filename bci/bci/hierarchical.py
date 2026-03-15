from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from .utils import balanced_sample_weights


def stitch_hierarchical_predictions(stage_a_pred: np.ndarray, stage_b_pred: np.ndarray) -> np.ndarray:
    """Stage A gates Stage B: anything Stage A calls REST stays REST."""
    stage_a_pred = np.asarray(stage_a_pred).astype(int, copy=False)
    stage_b_pred = np.asarray(stage_b_pred).astype(int, copy=False)
    if stage_a_pred.shape[0] != stage_b_pred.shape[0]:
        raise ValueError(
            f"Stage prediction length mismatch: stage_a={stage_a_pred.shape}, stage_b={stage_b_pred.shape}"
        )
    y_pred = stage_b_pred.copy()
    y_pred[stage_a_pred == 0] = 0
    return y_pred.astype(np.int64, copy=False)


class HierarchicalBCIModel:
    def __init__(
        self,
        stage_a_cfg: Any,
        stage_b_cfg: Any,
        sfreq: float,
        channel_names: Sequence[str],
        random_state: int = 42,
    ):
        self.stage_a_cfg = stage_a_cfg
        self.stage_b_cfg = stage_b_cfg
        self.sfreq = float(sfreq)
        self.channel_names = list(channel_names)
        self.random_state = int(random_state)

    def fit(self, X: np.ndarray, y: np.ndarray, meta=None):
        from .features import build_stage_pipeline, fit_pipeline_with_sample_weight

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 3:
            raise ValueError(f"Expected X shape (n_epochs, n_channels, n_times), got {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X/y length mismatch: {len(X)} vs {len(y)}")
        active_mask = y != 0
        if not np.any(active_mask):
            raise ValueError("No active epochs (labels 1..4) found for Stage B training.")

        y_stage_a = active_mask.astype(np.int64)  # 0=REST, 1=ACTIVE
        self.stage_a_pipeline_ = build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state)
        self.stage_b_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)

        w_a = balanced_sample_weights(y_stage_a)
        print(
            f"[hierarchical] Stage A fit start: X={tuple(X.shape)} "
            f"REST={int(np.sum(~active_mask))} ACTIVE={int(np.sum(active_mask))}",
            flush=True,
        )
        fit_pipeline_with_sample_weight(self.stage_a_pipeline_, X, y_stage_a, sample_weight=w_a)

        X_active = X[active_mask]
        y_active = y[active_mask]
        w_b = balanced_sample_weights(y_active)
        print(f"[hierarchical] Stage B fit start: n_active={int(np.sum(active_mask))}", flush=True)
        fit_pipeline_with_sample_weight(self.stage_b_pipeline_, X_active, y_active, sample_weight=w_b)
        print("[hierarchical] Stage A/B fit complete", flush=True)

        self.is_fitted_ = True
        self.classes_ = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        self.n_channels_ = int(X.shape[1])
        self.n_times_ = int(X.shape[2])
        self.meta_fit_info_ = {
            "n_epochs": int(X.shape[0]),
            "n_active_epochs": int(np.sum(active_mask)),
            "n_rest_epochs": int(np.sum(~active_mask)),
            "n_channels": self.n_channels_,
            "n_times": self.n_times_,
        }
        return self

    def _check_fitted(self):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("Model is not fitted.")

    def predict_stages(self, X: np.ndarray, meta=None):
        self._check_fitted()
        X = np.asarray(X, dtype=np.float32)
        stage_a_pred = np.asarray(self.stage_a_pipeline_.predict(X), dtype=np.int64)
        stage_b_pred = np.asarray(self.stage_b_pipeline_.predict(X), dtype=np.int64)
        return stage_a_pred, stage_b_pred

    def predict(self, X: np.ndarray, meta=None) -> np.ndarray:
        stage_a_pred, stage_b_pred = self.predict_stages(X, meta=meta)
        return stitch_hierarchical_predictions(stage_a_pred, stage_b_pred)

    def evaluate(self, X: np.ndarray, y: np.ndarray, meta):
        from .metrics import evaluate_hierarchical_predictions

        stage_a_pred, stage_b_pred = self.predict_stages(X, meta=meta)
        return evaluate_hierarchical_predictions(np.asarray(y), stage_a_pred, stage_b_pred, meta)

    def get_stage_csp(self, stage: str):
        from .features import extract_representative_csp

        self._check_fitted()
        if stage == "stage_a":
            return extract_representative_csp(self.stage_a_pipeline_)
        if stage == "stage_b":
            return extract_representative_csp(self.stage_b_pipeline_)
        raise ValueError(f"Unknown stage: {stage}")

    def to_metadata(self) -> Dict[str, Any]:
        self._check_fitted()
        return {
            "sfreq": self.sfreq,
            "channel_names": list(self.channel_names),
            "random_state": self.random_state,
            "fit_info": dict(self.meta_fit_info_),
            "stage_a_cfg": dict(self.stage_a_cfg.__dict__),
            "stage_b_cfg": dict(self.stage_b_cfg.__dict__),
        }


def save_model_bundle(bundle: Dict[str, Any], path: str | Path) -> None:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model_bundle(path: str | Path) -> Dict[str, Any]:
    import joblib

    return joblib.load(path)
