from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict

import numpy as np

from bci.config import load_train_config, save_train_config_yaml
from bci.data import discover_subjects, load_dataset
from bci.hierarchical import HierarchicalBCIModel, save_model_bundle
from bci.split import make_subject_split, save_split_json
from bci.utils import (
    collect_versions,
    json_dump,
    make_run_dir,
    require_modules,
    set_global_seed,
    set_mpl_configdir,
)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train hierarchical classical BCI model on EEGMMIDB with subject-independent split.")
    p.add_argument("--config", type=str, required=True, help="YAML config path (e.g., configs/classical.yaml)")
    return p


def _summarize_key_metrics(metrics: Dict) -> str:
    lines = []
    for subset in ["executed", "imagined", "combined"]:
        m = metrics["subsets"].get(subset, {}).get("end_to_end_5class", {})
        if not m:
            continue
        lines.append(
            f"{subset}: n={m.get('n_samples')} bal_acc={m.get('balanced_accuracy')} "
            f"macro_f1={m.get('macro_f1')} acc={m.get('accuracy')}"
        )
    return "\n".join(lines)


def _phase(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    args = build_argparser().parse_args()
    require_modules(["yaml", "sklearn", "joblib"])
    set_mpl_configdir("outputs")

    cfg = load_train_config(args.config)
    set_global_seed(cfg.seed)
    run_dir = make_run_dir(cfg.output_root, cfg.experiment_name, cfg.seed)
    _phase(f"Run directory created: {run_dir}")
    save_train_config_yaml(cfg, run_dir / "config.yaml")
    json_dump(collect_versions(), run_dir / "versions.json")

    subjects_all = sorted(cfg.dataset.subjects) if cfg.dataset.subjects is not None else discover_subjects(cfg.dataset.data_root)
    split = make_subject_split(
        subjects_all,
        n_train=cfg.split.n_train_subjects,
        n_test=cfg.split.n_test_subjects,
        seed=cfg.split.seed,
    )
    split_global_path = Path(cfg.output_root) / f"splits_{cfg.split.seed}.json"
    save_split_json(split, split_global_path)
    save_split_json(split, run_dir / "split.json")

    train_subjects = split["train_subjects"]
    test_subjects = split["test_subjects"]
    _phase(f"Loading train dataset ({len(train_subjects)} subjects)")
    X_train, y_train, meta_train, debug_train = load_dataset(cfg.dataset, subjects=train_subjects, return_debug=True)
    if X_train.shape[0] == 0:
        raise RuntimeError("Train dataset is empty after subject-level loading.")
    _phase(f"Train loaded: X={tuple(X_train.shape)} y={tuple(y_train.shape)}")

    picked_channels = debug_train.get("picked_channels") or []
    if not picked_channels:
        from bci.constants import DEFAULT_MOTOR_CHANNELS

        picked_channels = list(DEFAULT_MOTOR_CHANNELS)

    model = HierarchicalBCIModel(
        stage_a_cfg=cfg.model.stage_a,
        stage_b_cfg=cfg.model.stage_b,
        sfreq=cfg.dataset.sfreq_expected,
        channel_names=picked_channels,
        random_state=cfg.seed,
    )
    _phase("Fitting hierarchical model (Stage A then Stage B)")
    model.fit(X_train, y_train, meta_train)
    train_shape_payload = {
        "X": list(X_train.shape),
        "y": list(y_train.shape),
        "meta": [int(meta_train.shape[0]), int(meta_train.shape[1])],
    }
    # Free the training arrays before loading test data; both together do not fit
    # comfortably in memory on this laptop.
    del X_train, y_train, meta_train
    gc.collect()

    _phase(f"Loading held-out test dataset ({len(test_subjects)} subjects)")
    X_test, y_test, meta_test, _ = load_dataset(cfg.dataset, subjects=test_subjects, return_debug=True)
    _phase("Evaluating held-out test set (stage-wise + end-to-end)")
    metrics = model.evaluate(X_test, y_test, meta_test)

    metrics_payload = {
        "run_dir": str(run_dir),
        "config_path": str(Path(args.config).resolve()),
        "train_subjects": split["train_subjects"],
        "test_subjects": split["test_subjects"],
        "train_shape": train_shape_payload,
        "test_shape": {"X": list(X_test.shape), "y": list(y_test.shape)},
        "metrics": metrics,
    }
    json_dump(metrics_payload, run_dir / "metrics.json")

    bundle = {
        "model": model,
        "config": cfg.to_dict(),
        "split": split,
        "versions": collect_versions(),
    }
    save_model_bundle(bundle, run_dir / "model.joblib")

    _phase("Training run complete")
    print(f"Run directory: {run_dir}")
    print("Held-out end-to-end metrics (balanced, to avoid inflated claims):")
    print(_summarize_key_metrics(metrics))


if __name__ == "__main__":
    main()
