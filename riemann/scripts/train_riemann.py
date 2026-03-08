"""Train hierarchical Riemannian model on EEGMMIDB."""

from __future__ import annotations

import argparse

from riemann_eeg.config import resolve_config
from riemann_eeg.constants import LABEL_NAMES
from riemann_eeg.dataset import load_eegmmidb_epochs
from riemann_eeg.hierarchical import HierarchicalRiemannModel
from riemann_eeg.io_utils import package_versions, save_json, save_yaml, set_global_seed
from riemann_eeg.metrics import hierarchical_eval_bundle, save_metrics_bundle
from riemann_eeg.paths import make_run_output_dir
from riemann_eeg.splits import assert_no_subject_overlap, discover_subjects, make_subject_split, save_subject_split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train hierarchical Riemannian EEG decoder on EEGMMIDB.")
    p.add_argument("--config", type=str, default="configs/riemann.yaml")
    return p.parse_args()


def _choose_split(cfg: dict) -> dict:
    split_cfg = cfg["split"]
    if split_cfg.get("train_subjects") and split_cfg.get("test_subjects"):
        train = split_cfg["train_subjects"]
        test = split_cfg["test_subjects"]
        assert_no_subject_overlap(train, test)
        return {"train_subjects": train, "test_subjects": test}
    subjects = discover_subjects(cfg["paths"]["data_root"])
    return make_subject_split(
        subjects,
        n_test=int(split_cfg.get("n_test_subjects", 9)),
        seed=int(split_cfg.get("seed", cfg["seed"])),
    )


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args.config)
    set_global_seed(int(cfg["seed"]))
    split = _choose_split(cfg)
    train_subjects = split["train_subjects"]
    test_subjects = split["test_subjects"]

    out_dir = make_run_output_dir(cfg["paths"]["project_root"], {"cfg": cfg, "split": split})
    print("Output dir:", out_dir)
    save_subject_split(out_dir / "split.json", split, seed=int(cfg["split"].get("seed", cfg["seed"])))
    save_yaml(out_dir / "config_resolved.yaml", cfg)
    save_json(out_dir / "versions.json", package_versions())

    print("Loading train subjects:", len(train_subjects))
    X_train, y_train, meta_train = load_eegmmidb_epochs(cfg, subjects=train_subjects)
    print("Loading test subjects:", len(test_subjects))
    X_test, y_test, meta_test = load_eegmmidb_epochs(cfg, subjects=test_subjects)
    assert_no_subject_overlap(meta_train["subject"].unique(), meta_test["subject"].unique())

    model = HierarchicalRiemannModel(cfg=cfg).fit(X_train, y_train, meta_train)
    metrics_bundle, y_pred = hierarchical_eval_bundle(model, X_test, y_test, meta_test, cfg["evaluation"]["subsets"])
    save_metrics_bundle(out_dir, metrics_bundle)

    pred_df = meta_test.copy()
    pred_df["y_true"] = y_test.astype(int)
    pred_df["y_pred"] = y_pred.astype(int)
    pred_df["y_true_name"] = pred_df["y_true"].map(LABEL_NAMES)
    pred_df["y_pred_name"] = pred_df["y_pred"].map(LABEL_NAMES)
    pred_df.to_csv(out_dir / "predictions_test.csv", index=False)

    print("\nMetrics summary:")
    for stage, stage_metrics in metrics_bundle.items():
        for subset, vals in stage_metrics.items():
            print(
                f" {stage:20s} {subset:14s} n={vals.get('n_samples',0):6} "
                f"bal_acc={vals.get('balanced_accuracy')} macro_f1={vals.get('macro_f1')}"
            )


if __name__ == "__main__":
    main()
