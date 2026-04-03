from __future__ import annotations

import argparse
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
from eegmi.constants import LABEL_TO_NAME
from eegmi.data.dataset import EEGEpochDataset, subset_indices
from eegmi.data.loader import load_eegmmidb_epochs
from eegmi.data.splits import discover_subjects, make_subject_split, save_subject_split, split_hash
from eegmi.models.heads import build_model
from eegmi.repro import seed_everything
from eegmi.train.engine import train_stage
from eegmi.utils import ensure_dir, now_stamp, write_json


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train compact CNNs on EEGMMIDB")
    p.add_argument("--config", required=True, help="Path to JSON-compatible YAML config")
    return p


def _save_split(run_dir: Path, cfg: dict[str, Any]):
    split_cfg = cfg["split"]
    if split_cfg.get("path"):
        from eegmi.data.splits import load_subject_split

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

    split = _save_split(run_dir, cfg)
    print(f"[split] hash={split_hash(split)} train={len(split.train_inner)} val={len(split.val_inner)} test={len(split.test_9)}")

    X, y, meta = load_eegmmidb_epochs(cfg, subjects=sorted(set(split.train_pool_100)))
    print(f"[data] X={X.shape} y={y.shape}")

    train_idx = subset_indices(y, meta, subjects=split.train_inner)
    val_idx = subset_indices(y, meta, subjects=split.val_inner)

    train_ds = EEGEpochDataset(X, y, meta, add_channel_dim=True, indices=train_idx)
    val_ds = EEGEpochDataset(X, y, meta, add_channel_dim=True, indices=val_idx)

    class_names = [LABEL_TO_NAME[i] for i in range(5)]
    model = build_model(cfg["model"], n_chans=X.shape[1], n_times=X.shape[2], n_classes=5)

    result = train_stage(
        model,
        stage_name="flat5",
        class_names=class_names,
        train_dataset=train_ds,
        val_dataset=val_ds,
        train_cfg=cfg["train"],
        output_dir=run_dir / "flat5",
        device=str(cfg["experiment"]["device"]),
        weighted_loss=bool(cfg["train"]["weighted_loss"]),
        use_balanced_sampler=bool(cfg["train"]["use_balanced_sampler"]),
    )

    summary = {
        "run_dir": str(run_dir),
        "best_epoch": result["best_epoch"],
        "best_metrics": result["best_metrics"],
        "class_weights": result["class_weights"],
    }
    write_json(run_dir / "run_summary.json", summary)
    print("[done]", summary["best_metrics"])


if __name__ == "__main__":
    main()
