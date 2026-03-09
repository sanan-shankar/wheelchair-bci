"""Train hierarchical Riemannian model on EEGMMIDB."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from riemann_eeg.cache import build_cache_key, load_npy_cache, save_npy_cache
from riemann_eeg.config import resolve_config
from riemann_eeg.constants import LABEL_NAMES
from riemann_eeg.dataset import load_eegmmidb_epochs
from riemann_eeg.features import compute_covariances
from riemann_eeg.hierarchical import HierarchicalRiemannModel
from riemann_eeg.io_utils import package_versions, save_json, save_yaml, set_global_seed
from riemann_eeg.metrics import hierarchical_eval_bundle, save_metrics_bundle
from riemann_eeg.paths import ensure_standard_output_dirs, make_run_output_dir
from riemann_eeg.plots import (
    plot_cov_eigenspectra,
    plot_logvar_topomaps,
    plot_psd_erd_sanity,
    save_confusion_matrices_from_metrics,
)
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
    split = make_subject_split(subjects, n_test=int(split_cfg.get("n_test_subjects", 9)), seed=int(split_cfg.get("seed", cfg["seed"])))
    return split


def _class_mean_covs(X: np.ndarray, y: np.ndarray, cfg: dict, cache_tag: str) -> dict[int, np.ndarray]:
    cache_dirs = ensure_standard_output_dirs(cfg["paths"]["project_root"])
    key = build_cache_key(
        "covs",
        {
            "tag": cache_tag,
            "shape": list(X.shape),
            "cov_estimator": cfg["features"]["cov_estimator"],
            "spd_epsilon": cfg["features"]["spd_epsilon"],
            "spd_tol": cfg["features"]["spd_tol"],
        },
    )
    cov_path = cache_dirs["covs_cache"] / f"{key}.npy"
    covs = load_npy_cache(cov_path)
    if covs is None:
        covs, _ = compute_covariances(
            X,
            estimator=cfg["features"]["cov_estimator"],
            spd_epsilon=cfg["features"]["spd_epsilon"],
            spd_tol=cfg["features"]["spd_tol"],
        )
        save_npy_cache(cov_path, covs.astype(np.float32, copy=False))
    out = {}
    for lab in sorted(np.unique(y)):
        out[int(lab)] = covs[y == lab].mean(axis=0)
    return out


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args.config)
    set_global_seed(int(cfg["seed"]))
    split = _choose_split(cfg)
    train_subjects = split["train_subjects"]
    test_subjects = split["test_subjects"]
    explicit_split = bool(cfg["split"].get("train_subjects") and cfg["split"].get("test_subjects"))
    if not explicit_split:
        assert len(test_subjects) == 9, f"Expected 9 held-out subjects, got {len(test_subjects)}"
        assert len(train_subjects) == 100, f"Expected 100 train subjects, got {len(train_subjects)}"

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
    save_confusion_matrices_from_metrics(metrics_bundle, out_dir / "confusions")

    pred_df = meta_test.copy()
    pred_df["y_true"] = y_test.astype(int)
    pred_df["y_pred"] = y_pred.astype(int)
    pred_df["y_true_name"] = pred_df["y_true"].map(LABEL_NAMES)
    pred_df["y_pred_name"] = pred_df["y_pred"].map(LABEL_NAMES)
    pred_df.to_csv(out_dir / "predictions_test.csv", index=False)

    try:
        ch_names = meta_train.iloc[0]["channels"].split(",")
        class_covs = _class_mean_covs(X_train, y_train, cfg, cache_tag="train_class_means")
        plot_cov_eigenspectra(class_covs, out_dir / "plots" / "cov_eigenspectra.png")
        plot_logvar_topomaps(class_covs, ch_names, sfreq=160.0, out_path=out_dir / "plots" / "class_logvar_topomaps.png")
        plot_psd_erd_sanity(
            X_train,
            y_train,
            ch_names,
            sfreq=160.0,
            channels=cfg["evaluation"]["plot_channels"],
            out_path=out_dir / "plots" / "psd_erd_sanity.png",
        )
    except Exception as exc:
        print(f"Plot generation warning: {exc}")

    model.save(
        out_dir / "model.joblib",
        extra_artifacts={
            "config": cfg,
            "split": split,
            "output_dir": str(out_dir),
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
        },
    )

    print("\nMetrics summary:")
    for stage, stage_metrics in metrics_bundle.items():
        for subset, vals in stage_metrics.items():
            print(
                f" {stage:20s} {subset:14s} n={vals.get('n_samples',0):6} "
                f"bal_acc={vals.get('balanced_accuracy')} macro_f1={vals.get('macro_f1')}"
            )


if __name__ == "__main__":
    main()
