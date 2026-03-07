"""Metrics and evaluation summaries (balanced accuracy, macro-F1, confusion matrices)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from .constants import ACTIVE_LABELS_4, ALL_LABELS_5, LABEL_NAMES, LABEL_REST
from .io_utils import ensure_dir, save_json


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    labels = list(labels)
    idx = {int(l): i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        if int(t) in idx and int(p) in idx:
            cm[idx[int(t)], idx[int(p)]] += 1
    return cm


def balanced_accuracy_np(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> float:
    cm = confusion_matrix_np(y_true, y_pred, labels)
    recalls = []
    for i in range(cm.shape[0]):
        denom = cm[i].sum()
        if denom > 0:
            recalls.append(cm[i, i] / denom)
    return float(np.mean(recalls)) if recalls else 0.0


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> float:
    cm = confusion_matrix_np(y_true, y_pred, labels)
    f1s = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = (2 * tp + fp + fn)
        f1s.append(0.0 if denom == 0 else (2 * tp) / denom)
    return float(np.mean(f1s)) if f1s else 0.0


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int], label_names: Dict[int, str] | None = None):
    labels = list(labels)
    names = label_names or LABEL_NAMES
    cm = confusion_matrix_np(y_true, y_pred, labels)
    metrics = {
        "n_samples": int(len(y_true)),
        "balanced_accuracy": balanced_accuracy_np(y_true, y_pred, labels),
        "macro_f1": macro_f1_np(y_true, y_pred, labels),
        "labels": [int(x) for x in labels],
        "label_names": [names[int(x)] for x in labels],
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm


def subset_mask(meta: pd.DataFrame, subset: str) -> np.ndarray:
    subset = subset.lower()
    if subset == "combined":
        return np.ones(len(meta), dtype=bool)
    if subset == "executed_only":
        return (meta["run_kind"].astype(str).str.lower() == "executed").to_numpy()
    if subset == "imagery_only":
        return (meta["run_kind"].astype(str).str.lower() == "imagined").to_numpy()
    raise ValueError(f"Unknown subset: {subset}")


def evaluate_all_subsets(y_true: np.ndarray, y_pred: np.ndarray, meta: pd.DataFrame, subsets: Iterable[str], labels: Sequence[int]):
    out: Dict[str, Dict] = {}
    for subset in subsets:
        mask = subset_mask(meta, subset)
        if mask.sum() == 0:
            out[subset] = {"n_samples": 0, "balanced_accuracy": None, "macro_f1": None, "labels": list(labels), "confusion_matrix": None}
            continue
        m, _ = evaluate_predictions(y_true[mask], y_pred[mask], labels)
        out[subset] = m
    return out


def hierarchical_eval_bundle(model, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, subsets: Sequence[str]):
    y = np.asarray(y, dtype=np.int64)
    y_hat = model.predict(X, meta=meta)
    out = {"end_to_end": evaluate_all_subsets(y, y_hat, meta, subsets, ALL_LABELS_5)}

    y_a_true = (y != LABEL_REST).astype(np.int64)
    y_a_pred, _ = model.stage_a_predict(X)
    out["stage_a"] = evaluate_all_subsets(y_a_true, np.asarray(y_a_pred, dtype=np.int64), meta, subsets, [0, 1])

    active_mask = y != LABEL_REST
    if active_mask.any():
        y_b_true = y[active_mask]
        y_b_pred, _ = model.stage_b_predict(X[active_mask])
        out["stage_b_active_only"] = evaluate_all_subsets(
            y_b_true,
            np.asarray(y_b_pred, dtype=np.int64),
            meta.loc[active_mask].reset_index(drop=True),
            subsets,
            ACTIVE_LABELS_4,
        )
    else:
        out["stage_b_active_only"] = {}
    return out, y_hat


def flatten_metrics_for_csv(metrics_bundle: Dict) -> pd.DataFrame:
    rows = []
    for stage, stage_metrics in metrics_bundle.items():
        for subset, vals in stage_metrics.items():
            rows.append(
                {
                    "stage": stage,
                    "subset": subset,
                    "n_samples": vals.get("n_samples"),
                    "balanced_accuracy": vals.get("balanced_accuracy"),
                    "macro_f1": vals.get("macro_f1"),
                }
            )
    return pd.DataFrame(rows)


def save_metrics_bundle(output_dir: str | Path, metrics_bundle: Dict) -> Dict[str, str]:
    out_dir = ensure_dir(output_dir)
    json_path = out_dir / "metrics.json"
    csv_path = out_dir / "metrics.csv"
    save_json(json_path, metrics_bundle)
    flatten_metrics_for_csv(metrics_bundle).to_csv(csv_path, index=False)
    return {"metrics_json": str(json_path), "metrics_csv": str(csv_path)}
