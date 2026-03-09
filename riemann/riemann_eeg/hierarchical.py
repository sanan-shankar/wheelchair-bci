"""Hierarchical REST-vs-ACTIVE + ACTIVE-4-class model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .constants import ACTIVE_LABELS_4, ALL_LABELS_5, LABEL_REST, SFREQ
from .io_utils import ensure_dir
from .models import make_classifier


def combine_stage_probabilities(
    stage_a_proba: np.ndarray,
    stage_a_classes: np.ndarray,
    stage_b_proba: np.ndarray,
    stage_b_classes: np.ndarray,
) -> np.ndarray:
    """Combine Stage A and B probabilities into 5-class probabilities."""
    pa = np.asarray(stage_a_proba, dtype=float)
    pb = np.asarray(stage_b_proba, dtype=float)
    cls_a = np.asarray(stage_a_classes)
    cls_b = np.asarray(stage_b_classes)
    idx_rest = int(np.where(cls_a == 0)[0][0])
    idx_act = int(np.where(cls_a == 1)[0][0])
    out = np.zeros((pa.shape[0], 5), dtype=float)
    out[:, LABEL_REST] = pa[:, idx_rest]
    for lab in ACTIVE_LABELS_4:
        j = int(np.where(cls_b == lab)[0][0])
        out[:, lab] = pa[:, idx_act] * pb[:, j]
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    out /= row_sum
    return out


@dataclass
class HierarchicalRiemannModel:
    cfg: Dict
    sfreq: float = SFREQ
    stage_a_: object | None = None
    stage_b_: object | None = None
    is_fit_: bool = False
    train_summary_: Dict = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray, meta=None):
        y = np.asarray(y, dtype=np.int64)
        y_a = (y != LABEL_REST).astype(np.int64)
        if np.unique(y_a).size < 2:
            raise ValueError("Stage A requires both REST and ACTIVE samples in training data.")
        active_mask = y != LABEL_REST
        y_b = y[active_mask]
        if set(np.unique(y_b)) != set(ACTIVE_LABELS_4):
            missing = sorted(set(ACTIVE_LABELS_4) - set(np.unique(y_b)))
            if missing:
                raise ValueError(f"Stage B training is missing active classes: {missing}")

        self.stage_a_ = make_classifier(self.cfg["model"]["stage_a"], self.cfg, self.sfreq)
        self.stage_b_ = make_classifier(self.cfg["model"]["stage_b"], self.cfg, self.sfreq)
        self.stage_a_.fit(X, y_a)
        self.stage_b_.fit(X[active_mask], y_b)
        self.is_fit_ = True
        self.train_summary_ = {
            "n_train": int(len(y)),
            "n_rest": int((y == LABEL_REST).sum()),
            "n_active": int(active_mask.sum()),
            "active_class_counts": {int(k): int((y_b == k).sum()) for k in ACTIVE_LABELS_4},
        }
        return self

    def predict_proba(self, X: np.ndarray, meta=None) -> np.ndarray:
        if not self.is_fit_:
            raise RuntimeError("Model must be fit before predict.")
        pa = self.stage_a_.predict_proba(X)
        pb = self.stage_b_.predict_proba(X)
        return combine_stage_probabilities(pa, self.stage_a_.classes_, pb, self.stage_b_.classes_)

    def predict(self, X: np.ndarray, meta=None) -> np.ndarray:
        proba = self.predict_proba(X, meta=meta)
        return np.asarray(ALL_LABELS_5, dtype=np.int64)[np.argmax(proba, axis=1)]

    def stage_a_predict(self, X: np.ndarray):
        if not self.is_fit_:
            raise RuntimeError("Model must be fit before predict.")
        return self.stage_a_.predict(X), self.stage_a_.predict_proba(X)

    def stage_b_predict(self, X: np.ndarray):
        if not self.is_fit_:
            raise RuntimeError("Model must be fit before predict.")
        return self.stage_b_.predict(X), self.stage_b_.predict_proba(X)

    def save(self, path: str | Path, extra_artifacts: Optional[Dict] = None) -> Path:
        try:
            import joblib
        except ImportError as exc:  # pragma: no cover
            raise ImportError("joblib is required. Install with `pip install joblib`.") from exc
        payload = {"model": self, "extra_artifacts": extra_artifacts or {}}
        path = Path(path)
        ensure_dir(path.parent)
        joblib.dump(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path):
        try:
            import joblib
        except ImportError as exc:  # pragma: no cover
            raise ImportError("joblib is required. Install with `pip install joblib`.") from exc
        payload = joblib.load(path)
        model = payload["model"]
        extra = payload.get("extra_artifacts", {})
        return model, extra
