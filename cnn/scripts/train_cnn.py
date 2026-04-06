from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

from eegmi.config import config_hash, load_config
from eegmi.constants import LABEL_TO_NAME, STAGE_A_LABELS, STAGE_B_LABELS
from eegmi.data.augment import build_augmenter
from eegmi.data.dataset import EEGEpochDataset, subset_indices
from eegmi.data.loader import load_eegmmidb_epochs
from eegmi.data.splits import discover_subjects, load_subject_split, make_subject_split, save_subject_split, split_hash
from eegmi.models.heads import build_model
from eegmi.repro import seed_everything
from eegmi.train.checkpointing import save_checkpoint
from eegmi.train.engine import train_stage
from eegmi.utils import ensure_dir, now_stamp, write_json


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train compact CNNs for EEGMMIDB hierarchical decoding")
    p.add_argument("--config", required=True, help="Path to JSON-compatible YAML config")
    return p


def _stage_train_cfg(train_cfg: dict[str, Any], stage_key: str) -> dict[str, Any]:
    merged = dict(train_cfg)
    merged.update(train_cfg.get(stage_key, {}))
    return merged


def _save_split(run_dir: Path, cfg: dict[str, Any]):
    split_cfg = cfg["split"]
    if split_cfg.get("path"):
        split = load_subject_split(split_cfg["path"])
    else:
        subjects = discover_subjects(cfg["data"]["data_root"])
        split = make_subject_split(
            subjects,
            seed=int(split_cfg["seed"]),
            n_train_pool=int(split_cfg["n_train_pool"]),
            n_test=int(split_cfg["n_test"]),
            inner_val_count=int(split_cfg["inner_val_count"]),
        )
    save_subject_split(run_dir / "subject_split.json", split)
    return split


def _make_dataset(X, y, meta, *, subjects, stage, active_only=False, run_kind=None,
                  cfg=None, train=False):
    idx = subset_indices(y, meta, subjects=subjects, run_kind=run_kind, active_only=active_only)
    augmenter = build_augmenter(cfg.get("augmentation"), seed=int(cfg["experiment"]["seed"])) if (train and cfg) else None
    return EEGEpochDataset(X, y, meta, stage=stage, add_channel_dim=True, indices=idx,
                           augmenter=augmenter)


def _train_all_stages(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    split = _save_split(run_dir, cfg)
    print(f"[split] hash={split_hash(split)} train={len(split.train_inner)} val={len(split.val_inner)} test={len(split.test_9)}")

    X, y, meta = load_eegmmidb_epochs(cfg, subjects=sorted(set(split.train_pool_100)))
    print(f"[data] X={X.shape} y={y.shape}")

    device = str(cfg["experiment"]["device"])
    train_cfg = cfg["train"]
    n_times = int(X.shape[2])
    n_chans = int(X.shape[1])

    # ---- Stage A: REST vs ACTIVE -------------------------------------------------
    a_train = _make_dataset(X, y, meta, subjects=split.train_inner, stage="stage_a", cfg=cfg, train=True)
    a_val = _make_dataset(X, y, meta, subjects=split.val_inner, stage="stage_a")
    stage_a_names = [STAGE_A_LABELS[i] for i in range(2)]
    model_a = build_model(cfg["model"], n_chans=n_chans, n_times=n_times, n_classes=2)
    res_a = train_stage(
        model_a,
        stage_name="stage_a",
        class_names=stage_a_names,
        train_dataset=a_train,
        val_dataset=a_val,
        train_cfg=_stage_train_cfg(train_cfg, "stage_a"),
        output_dir=run_dir / "stage_a",
        device=device,
        weighted_loss=bool(train_cfg["weighted_loss"]),
        use_balanced_sampler=bool(train_cfg["use_balanced_sampler"]),
    )
    gc.collect()

    # ---- Stage B: 4-class active only --------------------------------------------
    b_train = _make_dataset(X, y, meta, subjects=split.train_inner, stage="stage_b", active_only=True, cfg=cfg, train=True)
    b_val = _make_dataset(X, y, meta, subjects=split.val_inner, stage="stage_b", active_only=True)
    stage_b_names = [STAGE_B_LABELS[i] for i in range(4)]
    model_b = build_model(cfg["model"], n_chans=n_chans, n_times=n_times, n_classes=4)
    res_b = train_stage(
        model_b,
        stage_name="stage_b",
        class_names=stage_b_names,
        train_dataset=b_train,
        val_dataset=b_val,
        train_cfg=_stage_train_cfg(train_cfg, "stage_b"),
        output_dir=run_dir / "stage_b",
        device=device,
        weighted_loss=bool(train_cfg["weighted_loss"]),
        use_balanced_sampler=bool(train_cfg["use_balanced_sampler"]),
    )
    gc.collect()

    save_checkpoint(
        run_dir / "best.pt",
        {
            "config": cfg,
            "split": split.to_dict(),
            "stage_a": {
                "model_state_dict": res_a["model"].state_dict(),
                "class_names": res_a["class_names"],
                "best_metrics": res_a["best_metrics"],
            },
            "stage_b": {
                "model_state_dict": res_b["model"].state_dict(),
                "class_names": res_b["class_names"],
                "best_metrics": res_b["best_metrics"],
            },
            "n_chans": n_chans,
            "n_times": n_times,
        },
    )

    return {
        "run_dir": str(run_dir),
        "split_hash": split_hash(split),
        "stage_a": {"best_epoch": res_a["best_epoch"], "best_metrics": res_a["best_metrics"]},
        "stage_b": {"best_epoch": res_b["best_epoch"], "best_metrics": res_b["best_metrics"]},
    }


def main() -> None:
    args = build_argparser().parse_args()
    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"]["seed"]))
    run_dir = ensure_dir(
        Path(cfg["experiment"]["output_root"])
        / f"{now_stamp()}_{cfg['experiment']['name']}_{config_hash(cfg)[:8]}"
    )
    print(f"[run] {run_dir}")
    write_json(run_dir / "config_snapshot.json", cfg)
    summary = _train_all_stages(cfg, run_dir)
    write_json(run_dir / "run_summary.json", summary)
    print("[done] stage_a:", summary["stage_a"]["best_metrics"])
    print("[done] stage_b:", summary["stage_b"]["best_metrics"])


if __name__ == "__main__":
    main()
