from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

from bci.config import train_config_from_dict
from bci.data import load_dataset
from bci.hierarchical import load_model_bundle
from bci.utils import json_dump, require_modules, set_mpl_configdir, timestamp_str


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Re-evaluate saved hierarchical BCI model on held-out subjects.")
    p.add_argument("--model-path", type=str, required=True, help="Path to saved model.joblib")
    p.add_argument("--data-root", type=str, default=None, help="Optional override for dataset.data_root")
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
    require_modules(["joblib", "sklearn"])
    set_mpl_configdir("outputs")

    from bci.metrics import build_prediction_dataframe, save_confusion_plots_from_results
    from bci.visuals import save_csp_pattern_topomaps, save_erd_topomaps, save_psd_rest_vs_active

    model_path = Path(args.model_path)
    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    cfg = train_config_from_dict(bundle["config"])
    if args.data_root:
        cfg.dataset.data_root = args.data_root
    split = bundle.get("split")
    if split is None:
        raise KeyError("Model bundle missing split; cannot perform leakage-safe evaluation.")

    test_subjects = split["test_subjects"]
    _phase(f"Loading held-out dataset ({len(test_subjects)} subjects) with progress bar")
    X_test, y_test, meta_test, _ = load_dataset(cfg.dataset, subjects=test_subjects, return_debug=True)
    if X_test.shape[0] == 0:
        raise RuntimeError("No held-out test epochs found for split in the current dataset load.")

    _phase("Running stage-wise + end-to-end evaluation")
    metrics = model.evaluate(X_test, y_test, meta_test)
    _phase("Building per-epoch prediction diagnostics CSV")
    stage_a_pred, stage_b_pred = model.predict_stages(X_test, meta=meta_test)
    pred_df = build_prediction_dataframe(meta_test, y_test, stage_a_pred, stage_b_pred)
    eval_dir = model_path.parent / f"reeval_{timestamp_str()}"
    eval_dir.mkdir(parents=True, exist_ok=False)
    pred_csv_path = eval_dir / "heldout_predictions.csv.gz"
    pred_df.to_csv(pred_csv_path, index=False, compression="gzip")
    _phase("Saving confusion matrices and plots")
    conf_paths = save_confusion_plots_from_results(metrics, eval_dir / "plots", prefix="heldout_reeval")
    plot_paths = []
    if cfg.plots.enabled:
        plot_paths.extend(
            save_psd_rest_vs_active(
                X_test, y_test, meta_test,
                sfreq=cfg.dataset.sfreq_expected,
                out_dir=eval_dir / "plots",
                per_subject=cfg.plots.psd_per_subject,
                max_subjects=cfg.plots.max_psd_subjects,
            )
        )
        plot_paths.extend(
            save_erd_topomaps(
                X_test, y_test, model.channel_names,
                sfreq=cfg.dataset.sfreq_expected,
                out_dir=eval_dir / "plots",
                montage_name=cfg.dataset.montage_name,
            )
        )
        plot_paths.extend(
            save_csp_pattern_topomaps(
                model, X_test, y_test, model.channel_names,
                sfreq=cfg.dataset.sfreq_expected,
                out_dir=eval_dir / "plots",
                montage_name=cfg.dataset.montage_name,
            )
        )
    payload = {
        "model_path": str(model_path),
        "eval_dir": str(eval_dir),
        "test_subjects": split["test_subjects"],
        "test_shape": {"X": list(X_test.shape), "y": list(y_test.shape), "meta": [int(meta_test.shape[0]), int(meta_test.shape[1])]},
        "heldout_predictions_csv": str(pred_csv_path),
        "metrics": metrics,
        "confusion_pngs": conf_paths,
        "plot_paths": plot_paths,
    }
    json_dump(payload, eval_dir / "metrics.json")
    print(f"Re-evaluation directory: {eval_dir}")
    print(_summarize_key_metrics(metrics))


if __name__ == "__main__":
    main()
