"""Re-evaluate a saved model on its held-out EEGMMIDB subjects."""

from __future__ import annotations

import argparse
from pathlib import Path

from riemann_eeg.config import resolve_config
from riemann_eeg.dataset import load_eegmmidb_epochs
from riemann_eeg.hierarchical import HierarchicalRiemannModel
from riemann_eeg.metrics import hierarchical_eval_bundle, save_metrics_bundle
from riemann_eeg.plots import save_confusion_matrices_from_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a saved hierarchical Riemannian model.")
    p.add_argument("--model-path", required=True, type=str)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    model, extra = HierarchicalRiemannModel.load(model_path)
    cfg = extra.get("config") or resolve_config()
    split = extra.get("split")
    if not split or not split.get("test_subjects"):
        split_file = model_path.parent / "split.json"
        if split_file.exists():
            from riemann_eeg.io_utils import load_json

            split = load_json(split_file)
        else:
            raise ValueError("No split information found in model artifacts or adjacent split.json")
    X_test, y_test, meta_test = load_eegmmidb_epochs(cfg, subjects=split["test_subjects"])
    metrics_bundle, _ = hierarchical_eval_bundle(model, X_test, y_test, meta_test, cfg["evaluation"]["subsets"])
    eval_dir = model_path.parent / "evaluation_rerun"
    save_metrics_bundle(eval_dir, metrics_bundle)
    save_confusion_matrices_from_metrics(metrics_bundle, eval_dir / "confusions")
    print("Re-evaluation written to:", eval_dir)
    for stage, stage_metrics in metrics_bundle.items():
        for subset, vals in stage_metrics.items():
            print(stage, subset, vals.get("n_samples"), vals.get("balanced_accuracy"), vals.get("macro_f1"))


if __name__ == "__main__":
    main()
