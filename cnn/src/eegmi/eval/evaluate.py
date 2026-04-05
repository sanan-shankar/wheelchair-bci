from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from eegmi.constants import LABEL_TO_NAME, STAGE_A_LABELS, STAGE_B_LABELS
from eegmi.data.dataset import EEGEpochDataset, subset_indices
from eegmi.data.loader import load_eegmmidb_epochs
from eegmi.eval.plots import save_confusion_matrix_png
from eegmi.models.heads import build_model
from eegmi.train.metrics import classification_metrics
from eegmi.utils import ensure_dir, write_json


def _predict_dataset(model: torch.nn.Module, dataset: EEGEpochDataset, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds.append(torch.argmax(model(x.to(device)), dim=1).cpu().numpy())
    if not preds:
        return np.empty((0,), dtype=np.int64)
    return np.concatenate(preds).astype(np.int64, copy=False)


def stitch_predictions(stage_a_pred: np.ndarray, stage_b_pred: np.ndarray) -> np.ndarray:
    """Stage A decides REST vs ACTIVE; Stage B only gets to speak when A says ACTIVE.

    Stage B outputs are 0..3 over the active classes, so shift them back to 1..4.
    """
    y_pred = (np.asarray(stage_b_pred, dtype=np.int64) + 1).copy()
    y_pred[np.asarray(stage_a_pred, dtype=np.int64) == 0] = 0
    return y_pred


def evaluate_end_to_end(
    models: dict[str, torch.nn.Module],
    X: np.ndarray,
    y: np.ndarray,
    meta,
    *,
    subjects: list[str],
    run_kind: str | None,
    device: str = "cpu",
) -> dict[str, Any]:
    idx = subset_indices(y, meta, subjects=subjects, run_kind=run_kind)
    if idx.size == 0:
        return {}
    ds_all = EEGEpochDataset(X, y, meta, stage="stage_a", add_channel_dim=True, indices=idx)
    y_true = y[idx]

    a_pred = _predict_dataset(models["stage_a"], ds_all, device)
    ds_b = EEGEpochDataset(X, y, meta, stage="multiclass5", add_channel_dim=True, indices=idx)
    b_pred = _predict_dataset(models["stage_b"], ds_b, device)
    y_pred = stitch_predictions(a_pred, b_pred)

    stage_a_metrics = classification_metrics(
        (y_true > 0).astype(np.int64), a_pred, labels=[0, 1], label_names=[STAGE_A_LABELS[i] for i in range(2)]
    )
    active = y_true > 0
    stage_b_metrics = classification_metrics(
        (y_true[active] - 1).astype(np.int64),
        b_pred[active],
        labels=list(range(4)),
        label_names=[STAGE_B_LABELS[i] for i in range(4)],
    )
    e2e_metrics = classification_metrics(
        y_true, y_pred, labels=list(range(5)), label_names=[LABEL_TO_NAME[i] for i in range(5)]
    )
    return {
        "n_samples": int(idx.size),
        "stage_a": {"metrics": stage_a_metrics.to_dict()},
        "stage_b_active_only": {"metrics": stage_b_metrics.to_dict()},
        "end_to_end": {"metrics": e2e_metrics.to_dict()},
    }


def _load_models_from_checkpoint(ckpt: dict[str, Any], device: str = "cpu") -> dict[str, torch.nn.Module]:
    cfg = ckpt["config"]
    n_chans = int(ckpt["n_chans"])
    n_times = int(ckpt["n_times"])
    model_a = build_model(cfg["model"], n_chans=n_chans, n_times=n_times, n_classes=2)
    model_a.load_state_dict(ckpt["stage_a"]["model_state_dict"])
    model_b = build_model(cfg["model"], n_chans=n_chans, n_times=n_times, n_classes=4)
    model_b.load_state_dict(ckpt["stage_b"]["model_state_dict"])
    return {"stage_a": model_a.to(device), "stage_b": model_b.to(device)}


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    data_root: str | None = None,
    output_dir: str | Path | None = None,
    with_plots: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if data_root:
        cfg["data"]["data_root"] = data_root
    test_subjects = list(ckpt["split"]["test_9"])

    X, y, meta = load_eegmmidb_epochs(cfg, subjects=test_subjects)
    models = _load_models_from_checkpoint(ckpt, device=device)

    out_dir = ensure_dir(output_dir or (Path(checkpoint_path).parent / "evaluation"))
    results: dict[str, Any] = {}
    for run_kind in cfg["eval"]["run_kinds"]:
        rk = None if run_kind == "combined" else run_kind
        res = evaluate_end_to_end(models, X, y, meta, subjects=test_subjects, run_kind=rk, device=device)
        results[run_kind] = res
        if with_plots and res:
            save_confusion_matrix_png(
                np.asarray(res["end_to_end"]["metrics"]["confusion_matrix"]),
                [LABEL_TO_NAME[i] for i in range(5)],
                out_dir / f"confusion_{run_kind}.png",
                title=f"End-to-end 5-class ({run_kind})",
                normalize=True,
            )
    write_json(out_dir / "evaluation_metrics.json", results)
    return results
