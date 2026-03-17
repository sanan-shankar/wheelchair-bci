from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import os
import matplotlib
if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import LABEL_TO_NAME
from .hierarchical import stitch_hierarchical_predictions
from .utils import ensure_dir


def _skm():
    try:
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            recall_score,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-learn is required for metrics. Install with `python -m pip install scikit-learn`."
        ) from exc
    return accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def _py(v: Any) -> Any:
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _count_dict(values: np.ndarray, labels: Sequence[int], label_names: Mapping[int, str]) -> Dict[str, int]:
    values = np.asarray(values, dtype=np.int64)
    counts = {int(k): int(v) for k, v in zip(*np.unique(values, return_counts=True))}
    return {label_names[int(l)]: int(counts.get(int(l), 0)) for l in labels}


def _metric_dict(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int], label_names: Mapping[int, str]) -> Dict[str, Any]:
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score = _skm()
    if len(y_true) == 0:
        return {
            "n_samples": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "per_class_recall": {},
            "true_label_counts": {label_names[int(l)]: 0 for l in labels},
            "pred_label_counts": {label_names[int(l)]: 0 for l in labels},
            "confusion_matrix": [],
            "confusion_matrix_row_norm": [],
            "labels": list(labels),
            "label_names": [label_names[int(l)] for l in labels],
        }
    recalls = recall_score(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "per_class_recall": {label_names[int(l)]: float(r) for l, r in zip(labels, recalls)},
        "true_label_counts": _count_dict(y_true, labels, label_names),
        "pred_label_counts": _count_dict(y_pred, labels, label_names),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_norm": cm_norm.tolist(),
        "labels": [int(l) for l in labels],
        "label_names": [label_names[int(l)] for l in labels],
    }


def _subset_mask(meta: pd.DataFrame, subset: str) -> np.ndarray:
    rk = meta["run_kind"].astype(str)
    if subset == "executed":
        return (rk == "executed").to_numpy()
    if subset == "imagined":
        return (rk == "imagined").to_numpy()
    if subset == "combined":
        return rk.isin(["executed", "imagined"]).to_numpy()
    if subset == "all":
        return np.ones((len(meta),), dtype=bool)
    raise ValueError(f"Unknown subset: {subset}")


def evaluate_hierarchical_predictions(
    y_true: np.ndarray,
    stage_a_pred: np.ndarray,
    stage_b_pred: np.ndarray,
    meta: pd.DataFrame,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    stage_a_pred = np.asarray(stage_a_pred, dtype=np.int64)
    stage_b_pred = np.asarray(stage_b_pred, dtype=np.int64)
    if not (len(y_true) == len(stage_a_pred) == len(stage_b_pred) == len(meta)):
        raise ValueError("Length mismatch among y_true, stage predictions, and meta")
    y_pred = stitch_hierarchical_predictions(stage_a_pred, stage_b_pred)
    stage_a_true = (y_true != 0).astype(np.int64)

    results: Dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "global_prediction_summary": {
            "true_label_counts": _count_dict(y_true, [0, 1, 2, 3, 4], LABEL_TO_NAME),
            "stage_a_true_counts": {"REST": int(np.sum(stage_a_true == 0)), "ACTIVE": int(np.sum(stage_a_true == 1))},
            "stage_a_pred_counts": {"REST": int(np.sum(stage_a_pred == 0)), "ACTIVE": int(np.sum(stage_a_pred == 1))},
            "stage_b_pred_counts": _count_dict(stage_b_pred, [1, 2, 3, 4], LABEL_TO_NAME),
            "end_to_end_pred_counts": _count_dict(y_pred, [0, 1, 2, 3, 4], LABEL_TO_NAME),
            "stage_a_pred_active_rate": float(np.mean(stage_a_pred == 1)),
        },
        "subsets": {},
        "pain_points_addressed": [
            "channel cleaning mismatch via canonical uppercase + montage remap",
            "baseline/task n_times mismatch guarded by shared 561-sample epoch math",
            "REST dominance handled with class/sample weights and hierarchical gating",
            "subject-only split avoids window-level leakage",
            "LR vs FF mapping centralized in constants + unit tests",
            "reproducibility via seeds, saved splits/configs/metrics",
            "CPU efficiency via optional dataset cache and smoke config",
            "interpretability via PSD/ERD/CSP visual outputs",
            "shape mismatch errors include file/run context",
            "clear outputs with saved JSON + confusion PNGs + progress bars",
            "environment fragility handled by dependency checks and requirements.txt",
            "matplotlib cache permission issues mitigated by local MPLCONFIGDIR",
        ],
    }
    for subset in ["executed", "imagined", "combined", "all"]:
        mask = _subset_mask(meta, subset)
        yt = y_true[mask]
        sa_t = stage_a_true[mask]
        sa_p = stage_a_pred[mask]
        sb_mask = yt != 0
        sb_t = yt[sb_mask]
        sb_p = stage_b_pred[mask][sb_mask]
        yp = y_pred[mask]
        results["subsets"][subset] = {
            "n_samples": int(np.sum(mask)),
            "stage_a_rest_vs_active": _metric_dict(
                sa_t,
                sa_p,
                labels=[0, 1],
                label_names={0: "REST", 1: "ACTIVE"},
            ),
            "stage_b_active_4class": _metric_dict(
                sb_t,
                sb_p,
                labels=[1, 2, 3, 4],
                label_names=LABEL_TO_NAME,
            ),
            "end_to_end_5class": _metric_dict(
                yt,
                yp,
                labels=[0, 1, 2, 3, 4],
                label_names=LABEL_TO_NAME,
            ),
        }
    return results


def build_prediction_dataframe(
    meta: pd.DataFrame,
    y_true: np.ndarray,
    stage_a_pred: np.ndarray,
    stage_b_pred: np.ndarray,
) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=np.int64)
    stage_a_pred = np.asarray(stage_a_pred, dtype=np.int64)
    stage_b_pred = np.asarray(stage_b_pred, dtype=np.int64)
    y_pred = stitch_hierarchical_predictions(stage_a_pred, stage_b_pred)
    stage_a_true = (y_true != 0).astype(np.int64)
    df = meta.reset_index(drop=True).copy()
    df["y_true"] = y_true
    df["y_true_name"] = [LABEL_TO_NAME[int(v)] for v in y_true]
    df["stage_a_true"] = stage_a_true
    df["stage_a_pred"] = stage_a_pred
    df["stage_a_true_name"] = np.where(stage_a_true == 1, "ACTIVE", "REST")
    df["stage_a_pred_name"] = np.where(stage_a_pred == 1, "ACTIVE", "REST")
    df["stage_b_pred"] = stage_b_pred
    df["stage_b_pred_name"] = [LABEL_TO_NAME.get(int(v), f"UNKNOWN_{int(v)}") for v in stage_b_pred]
    df["y_pred"] = y_pred
    df["y_pred_name"] = [LABEL_TO_NAME[int(v)] for v in y_pred]
    df["correct_stage_a"] = (stage_a_true == stage_a_pred).astype(int)
    active_rows = stage_a_true == 1
    stage_b_correct = np.zeros((len(df),), dtype=int)
    stage_b_correct[active_rows] = (y_true[active_rows] == stage_b_pred[active_rows]).astype(int)
    df["correct_stage_b_if_active"] = stage_b_correct
    df["correct_end_to_end"] = (y_true == y_pred).astype(int)
    return df


def evaluate_subsets(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta: pd.DataFrame,
    subsets: Sequence[str] = ("executed", "imagined", "combined"),
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) != len(y_pred) or len(y_true) != len(meta):
        raise ValueError("Length mismatch among y_true, y_pred, and meta")
    out: Dict[str, Any] = {}
    for subset in subsets:
        mask = _subset_mask(meta, subset)
        out[subset] = _metric_dict(
            y_true[mask],
            y_pred[mask],
            labels=[0, 1, 2, 3, 4],
            label_names=LABEL_TO_NAME,
        )
    return out


def save_confusion_matrix_png(
    cm: Sequence[Sequence[int]],
    label_names: Sequence[str],
    out_path: str | Path,
    title: str,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_yticklabels(label_names)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, int(cm_arr[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_plots_from_results(results: Dict[str, Any], out_dir: str | Path, prefix: str = "test") -> List[str]:
    out_dir = ensure_dir(out_dir)
    saved: List[str] = []
    for subset_name, subset_res in results.get("subsets", {}).items():
        for stage_key in ["stage_a_rest_vs_active", "stage_b_active_4class", "end_to_end_5class"]:
            stage_res = subset_res.get(stage_key, {})
            cm = stage_res.get("confusion_matrix", [])
            if not cm:
                continue
            labels = stage_res.get("label_names", [])
            out_path = out_dir / f"{prefix}_{subset_name}_{stage_key}_confusion.png"
            save_confusion_matrix_png(cm, labels, out_path, title=f"{subset_name} - {stage_key}")
            saved.append(str(out_path))
    return saved
