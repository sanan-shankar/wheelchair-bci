from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .utils import balanced_sample_weights


def stitch_hierarchical_predictions(stage_a_pred: np.ndarray, stage_b_pred: np.ndarray) -> np.ndarray:
    stage_a_pred = np.asarray(stage_a_pred).astype(int, copy=False)
    stage_b_pred = np.asarray(stage_b_pred).astype(int, copy=False)
    if stage_a_pred.shape[0] != stage_b_pred.shape[0]:
        raise ValueError(
            f"Stage prediction length mismatch: stage_a={stage_a_pred.shape}, stage_b={stage_b_pred.shape}"
        )
    y_pred = stage_b_pred.copy()
    y_pred[stage_a_pred == 0] = 0
    return y_pred.astype(np.int64, copy=False)


class HierarchicalBCIModel:
    def __init__(
        self,
        stage_a_cfg: Any,
        stage_b_cfg: Any,
        sfreq: float,
        channel_names: Sequence[str],
        random_state: int = 42,
    ):
        self.stage_a_cfg = stage_a_cfg
        self.stage_b_cfg = stage_b_cfg
        self.sfreq = float(sfreq)
        self.channel_names = list(channel_names)
        self.random_state = int(random_state)
        self.stage_a_strategy = str(getattr(stage_a_cfg, "rest_active_strategy", "direct_binary"))
        self.stage_b_strategy = str(getattr(stage_b_cfg, "active_strategy", "direct_4class"))

    @staticmethod
    def _active_family_labels(y_active: np.ndarray) -> np.ndarray:
        y_active = np.asarray(y_active, dtype=np.int64)
        out = np.empty_like(y_active)
        lr_mask = np.isin(y_active, [1, 2])
        ff_mask = np.isin(y_active, [3, 4])
        if not np.all(lr_mask | ff_mask):
            bad = np.unique(y_active[~(lr_mask | ff_mask)]).tolist()
            raise ValueError(f"Unexpected active labels for family mapping: {bad}")
        out[lr_mask] = 0  # LR family
        out[ff_mask] = 1  # FF family
        return out

    def _stage_a_weights(self, y: np.ndarray, meta) -> np.ndarray:
        y_stage_a = (np.asarray(y) != 0).astype(np.int64)
        w_a = balanced_sample_weights(y_stage_a)
        if meta is None:
            return w_a
        if len(meta) != len(y):
            return w_a
        run_kind = np.asarray(meta["run_kind"].astype(str))
        is_rest = np.asarray(y) == 0
        baseline_w = float(getattr(self.stage_a_cfg, "baseline_rest_weight", 1.0))
        task_rest_w = float(getattr(self.stage_a_cfg, "task_rest_weight", 1.0))
        baseline_rest_mask = is_rest & (run_kind == "baseline")
        task_rest_mask = is_rest & (run_kind != "baseline")
        if baseline_w != 1.0:
            w_a[baseline_rest_mask] *= baseline_w
        if task_rest_w != 1.0:
            w_a[task_rest_mask] *= task_rest_w
        return w_a

    @staticmethod
    def _run_kind_task_masks(meta_df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if meta_df is None:
            raise ValueError("runkind_routed_binary Stage A requires meta with run_kind.")
        rk = np.asarray(meta_df["run_kind"].astype(str))
        exec_mask = rk == "executed"
        imag_mask = rk == "imagined"
        base_mask = rk == "baseline"
        if not np.any(exec_mask) or not np.any(imag_mask):
            raise ValueError("Stage A runkind_routed_binary requires both executed and imagined rows.")
        return exec_mask, imag_mask, base_mask

    @staticmethod
    def _run_kind_tasktype_route_masks(meta_df) -> tuple[Dict[str, np.ndarray], np.ndarray]:
        if meta_df is None:
            raise ValueError("runkind_tasktype_routed_binary Stage A requires meta with run_kind/task_type.")
        rk = np.asarray(meta_df["run_kind"].astype(str))
        tt = np.asarray(meta_df["task_type"].astype(str))
        routes = {
            "executed_LR": (rk == "executed") & (tt == "LR"),
            "executed_FF": (rk == "executed") & (tt == "FF"),
            "imagined_LR": (rk == "imagined") & (tt == "LR"),
            "imagined_FF": (rk == "imagined") & (tt == "FF"),
        }
        for name, mask in routes.items():
            if not np.any(mask):
                raise ValueError(f"Stage A route {name} has no samples.")
        baseline_mask = rk == "baseline"
        return routes, baseline_mask

    @staticmethod
    def _task_type_active_masks(y_active: np.ndarray, meta_active) -> tuple[np.ndarray, np.ndarray]:
        if meta_active is None:
            raise ValueError("Stage B tasktype_routed_binary requires meta with task_type for active epochs.")
        task_type = np.asarray(meta_active["task_type"].astype(str))
        lr_mask = task_type == "LR"
        ff_mask = task_type == "FF"
        valid_labels_lr = np.isin(y_active[lr_mask], [1, 2]) if np.any(lr_mask) else True
        valid_labels_ff = np.isin(y_active[ff_mask], [3, 4]) if np.any(ff_mask) else True
        if np.any(lr_mask) and not np.all(valid_labels_lr):
            bad = np.unique(y_active[lr_mask][~valid_labels_lr]).tolist()
            raise ValueError(f"LR task_type rows contain non-LR active labels: {bad}")
        if np.any(ff_mask) and not np.all(valid_labels_ff):
            bad = np.unique(y_active[ff_mask][~valid_labels_ff]).tolist()
            raise ValueError(f"FF task_type rows contain non-FF active labels: {bad}")
        if not np.any(lr_mask) or not np.any(ff_mask):
            raise ValueError("Both LR and FF active epochs are required for tasktype_routed_binary Stage B.")
        return lr_mask, ff_mask

    @staticmethod
    def _route_stage_b_tasktype_predictions(meta, n_samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if meta is None:
            raise ValueError("Stage B tasktype_routed_binary prediction requires meta with task_type.")
        if len(meta) != n_samples:
            raise ValueError(f"Meta length {len(meta)} does not match n_samples={n_samples}.")
        task_type = np.asarray(meta["task_type"].astype(str))
        lr_idx = np.where(task_type == "LR")[0]
        ff_idx = np.where(task_type == "FF")[0]
        other_idx = np.where(~np.isin(task_type, ["LR", "FF"]))[0]
        return lr_idx, ff_idx, other_idx

    def fit(self, X: np.ndarray, y: np.ndarray, meta=None):
        from .features import build_stage_pipeline, fit_pipeline_with_sample_weight

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 3:
            raise ValueError(f"Expected X shape (n_epochs, n_channels, n_times), got {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X/y length mismatch: {len(X)} vs {len(y)}")
        active_mask = y != 0
        if not np.any(active_mask):
            raise ValueError("No active epochs (labels 1..4) found for Stage B training.")

        y_stage_a = active_mask.astype(np.int64)  # 0=REST, 1=ACTIVE
        stage_a_strategy = str(getattr(self, "stage_a_strategy", "direct_binary"))
        if stage_a_strategy == "direct_binary":
            self.stage_a_pipeline_ = build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state)
        elif stage_a_strategy == "runkind_routed_binary":
            if meta is None:
                raise ValueError("Stage A runkind_routed_binary requires meta (run_kind) during fit.")
            self.stage_a_exec_pipeline_ = build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_a_imag_pipeline_ = build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_a_pipeline_ = None
        elif stage_a_strategy == "runkind_tasktype_routed_binary":
            if meta is None:
                raise ValueError("Stage A runkind_tasktype_routed_binary requires meta during fit.")
            self.stage_a_route_pipelines_ = {
                "executed_LR": build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state),
                "executed_FF": build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state),
                "imagined_LR": build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state),
                "imagined_FF": build_stage_pipeline(self.stage_a_cfg, sfreq=self.sfreq, random_state=self.random_state),
            }
            self.stage_a_pipeline_ = None
        else:
            raise ValueError(f"Unsupported stage_a rest_active_strategy: {stage_a_strategy}")
        stage_b_strategy = str(getattr(self, "stage_b_strategy", "direct_4class"))
        if stage_b_strategy == "direct_4class":
            self.stage_b_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)
        elif stage_b_strategy == "factorized_binary":
            self.stage_b_family_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_b_lr_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_b_ff_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_b_pipeline_ = None  # placeholder for backward compatibility
        elif stage_b_strategy == "tasktype_routed_binary":
            if meta is None:
                raise ValueError("Stage B tasktype_routed_binary requires meta (task_type) during fit.")
            self.stage_b_lr_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_b_ff_pipeline_ = build_stage_pipeline(self.stage_b_cfg, sfreq=self.sfreq, random_state=self.random_state)
            self.stage_b_pipeline_ = None
        else:
            raise ValueError(f"Unsupported stage_b active_strategy: {stage_b_strategy}")

        w_a = self._stage_a_weights(y, meta)
        print(
            f"[hierarchical] Stage A fit start: X={tuple(X.shape)} "
            f"REST={int(np.sum(~active_mask))} ACTIVE={int(np.sum(active_mask))}",
            flush=True,
        )
        if stage_a_strategy == "direct_binary":
            fit_pipeline_with_sample_weight(self.stage_a_pipeline_, X, y_stage_a, sample_weight=w_a)
        elif stage_a_strategy == "runkind_routed_binary":
            exec_mask, imag_mask, base_mask = self._run_kind_task_masks(meta)
            # Train task-specific Stage A detectors on their own run_kind only.
            y_exec = y_stage_a[exec_mask]
            y_imag = y_stage_a[imag_mask]
            w_exec = balanced_sample_weights(y_exec)
            w_imag = balanced_sample_weights(y_imag)
            print(f"[hierarchical] Stage A-executed fit start: n={int(np.sum(exec_mask))}", flush=True)
            fit_pipeline_with_sample_weight(self.stage_a_exec_pipeline_, X[exec_mask], y_exec, sample_weight=w_exec)
            print(f"[hierarchical] Stage A-imagined fit start: n={int(np.sum(imag_mask))}", flush=True)
            fit_pipeline_with_sample_weight(self.stage_a_imag_pipeline_, X[imag_mask], y_imag, sample_weight=w_imag)
        else:
            route_masks, _ = self._run_kind_tasktype_route_masks(meta)
            self.stage_a_route_names_ = list(route_masks.keys())
            for route_name, route_mask in route_masks.items():
                y_route = y_stage_a[route_mask]
                w_route = balanced_sample_weights(y_route)
                print(f"[hierarchical] Stage A-{route_name} fit start: n={int(np.sum(route_mask))}", flush=True)
                fit_pipeline_with_sample_weight(
                    self.stage_a_route_pipelines_[route_name],
                    X[route_mask],
                    y_route,
                    sample_weight=w_route,
                )
        X_active = X[active_mask]
        y_active = y[active_mask]
        meta_active = None if meta is None else meta.loc[active_mask].reset_index(drop=True)
        print(
            f"[hierarchical] Stage B fit start: X_active={(int(np.sum(active_mask)), int(X.shape[1]), int(X.shape[2]))} "
            f"classes={sorted(np.unique(y_active).tolist())} strategy={stage_b_strategy}",
            flush=True,
        )
        if stage_b_strategy == "direct_4class":
            w_b = balanced_sample_weights(y_active)
            fit_pipeline_with_sample_weight(self.stage_b_pipeline_, X_active, y_active, sample_weight=w_b)
        elif stage_b_strategy == "factorized_binary":
            y_family = self._active_family_labels(y_active)  # 0=LR, 1=FF
            w_family = balanced_sample_weights(y_family)
            print("[hierarchical] Stage B-family fit start: LR-vs-FF", flush=True)
            fit_pipeline_with_sample_weight(self.stage_b_family_pipeline_, X_active, y_family, sample_weight=w_family)

            lr_mask = np.isin(y_active, [1, 2])
            ff_mask = np.isin(y_active, [3, 4])
            w_lr = balanced_sample_weights(y_active[lr_mask])
            w_ff = balanced_sample_weights(y_active[ff_mask])
            print(f"[hierarchical] Stage B-LR fit start: n={int(np.sum(lr_mask))} (LEFT vs RIGHT)", flush=True)
            fit_pipeline_with_sample_weight(self.stage_b_lr_pipeline_, X_active[lr_mask], y_active[lr_mask], sample_weight=w_lr)
            print(f"[hierarchical] Stage B-FF fit start: n={int(np.sum(ff_mask))} (BOTH_FISTS vs BOTH_FEET)", flush=True)
            fit_pipeline_with_sample_weight(self.stage_b_ff_pipeline_, X_active[ff_mask], y_active[ff_mask], sample_weight=w_ff)
        else:  # tasktype_routed_binary
            lr_mask, ff_mask = self._task_type_active_masks(y_active, meta_active)
            w_lr = balanced_sample_weights(y_active[lr_mask])
            w_ff = balanced_sample_weights(y_active[ff_mask])
            print(f"[hierarchical] Stage B-LR(tasktype-routed) fit start: n={int(np.sum(lr_mask))}", flush=True)
            fit_pipeline_with_sample_weight(self.stage_b_lr_pipeline_, X_active[lr_mask], y_active[lr_mask], sample_weight=w_lr)
            print(f"[hierarchical] Stage B-FF(tasktype-routed) fit start: n={int(np.sum(ff_mask))}", flush=True)
            fit_pipeline_with_sample_weight(self.stage_b_ff_pipeline_, X_active[ff_mask], y_active[ff_mask], sample_weight=w_ff)
        print("[hierarchical] Stage A/B fit complete", flush=True)

        self.is_fitted_ = True
        self.classes_ = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        self.stage_a_classes_ = np.array([0, 1], dtype=np.int64)
        self.stage_b_classes_ = np.unique(y[active_mask]).astype(np.int64)
        self.n_channels_ = int(X.shape[1])
        self.n_times_ = int(X.shape[2])
        self.meta_fit_info_ = {
            "n_epochs": int(X.shape[0]),
            "n_active_epochs": int(np.sum(active_mask)),
            "n_rest_epochs": int(np.sum(~active_mask)),
            "n_channels": self.n_channels_,
            "n_times": self.n_times_,
            "has_meta": bool(meta is not None),
            "stage_a_strategy": stage_a_strategy,
            "stage_b_strategy": stage_b_strategy,
        }
        self.stage_a_strategy = stage_a_strategy
        self.stage_b_strategy = stage_b_strategy
        return self

    def _check_fitted(self):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("Model is not fitted.")

    def predict_stages(self, X: np.ndarray, meta=None):
        self._check_fitted()
        X = np.asarray(X, dtype=np.float32)
        stage_a_strategy = str(getattr(self, "stage_a_strategy", "direct_binary"))
        if stage_a_strategy == "direct_binary":
            stage_a_pred = np.asarray(self.stage_a_pipeline_.predict(X), dtype=np.int64)
        elif stage_a_strategy == "runkind_routed_binary":
            stage_a_pred = np.zeros((len(X),), dtype=np.int64)
            exec_idx, imag_idx, base_idx = self._run_kind_task_masks(meta)
            exec_rows = np.where(exec_idx)[0]
            imag_rows = np.where(imag_idx)[0]
            base_rows = np.where(base_idx)[0]
            if len(exec_rows):
                stage_a_pred[exec_rows] = np.asarray(self.stage_a_exec_pipeline_.predict(X[exec_rows]), dtype=np.int64)
            if len(imag_rows):
                stage_a_pred[imag_rows] = np.asarray(self.stage_a_imag_pipeline_.predict(X[imag_rows]), dtype=np.int64)
            if len(base_rows):
                stage_a_pred[base_rows] = 0
        else:
            stage_a_pred = np.zeros((len(X),), dtype=np.int64)
            route_masks, baseline_mask = self._run_kind_tasktype_route_masks(meta)
            for route_name, route_mask in route_masks.items():
                rows = np.where(route_mask)[0]
                if len(rows):
                    stage_a_pred[rows] = np.asarray(
                        self.stage_a_route_pipelines_[route_name].predict(X[rows]),
                        dtype=np.int64,
                    )
            if np.any(baseline_mask):
                stage_a_pred[np.where(baseline_mask)[0]] = 0
        stage_b_strategy = str(getattr(self, "stage_b_strategy", "direct_4class"))
        if stage_b_strategy == "direct_4class":
            stage_b_pred = np.asarray(self.stage_b_pipeline_.predict(X), dtype=np.int64)
        elif stage_b_strategy == "factorized_binary":
            family_pred = np.asarray(self.stage_b_family_pipeline_.predict(X), dtype=np.int64)  # 0=LR,1=FF
            stage_b_pred = np.empty((len(X),), dtype=np.int64)
            lr_idx = np.where(family_pred == 0)[0]
            ff_idx = np.where(family_pred == 1)[0]
            if len(lr_idx):
                stage_b_pred[lr_idx] = np.asarray(self.stage_b_lr_pipeline_.predict(X[lr_idx]), dtype=np.int64)
            if len(ff_idx):
                stage_b_pred[ff_idx] = np.asarray(self.stage_b_ff_pipeline_.predict(X[ff_idx]), dtype=np.int64)
            self._last_stage_b_family_pred_ = family_pred
        else:  # tasktype_routed_binary
            stage_b_pred = np.empty((len(X),), dtype=np.int64)
            lr_idx, ff_idx, other_idx = self._route_stage_b_tasktype_predictions(meta, len(X))
            if len(lr_idx):
                stage_b_pred[lr_idx] = np.asarray(self.stage_b_lr_pipeline_.predict(X[lr_idx]), dtype=np.int64)
            if len(ff_idx):
                stage_b_pred[ff_idx] = np.asarray(self.stage_b_ff_pipeline_.predict(X[ff_idx]), dtype=np.int64)
            if len(other_idx):
                # Baseline runs (task_type=BL) are REST in ground truth, but Stage B predictions are only used when Stage A predicts ACTIVE.
                stage_b_pred[other_idx] = 1
        return stage_a_pred, stage_b_pred

    def predict(self, X: np.ndarray, meta=None) -> np.ndarray:
        stage_a_pred, stage_b_pred = self.predict_stages(X, meta=meta)
        return stitch_hierarchical_predictions(stage_a_pred, stage_b_pred)

    def evaluate(self, X: np.ndarray, y: np.ndarray, meta):
        from .metrics import evaluate_hierarchical_predictions

        stage_a_pred, stage_b_pred = self.predict_stages(X, meta=meta)
        return evaluate_hierarchical_predictions(np.asarray(y), stage_a_pred, stage_b_pred, meta)

    def get_stage_csp(self, stage: str):
        from .features import extract_representative_csp

        self._check_fitted()
        if stage == "stage_a":
            if str(getattr(self, "stage_a_strategy", "direct_binary")) == "direct_binary":
                return extract_representative_csp(self.stage_a_pipeline_)
            if str(getattr(self, "stage_a_strategy", "direct_binary")) == "runkind_routed_binary":
                return extract_representative_csp(self.stage_a_exec_pipeline_)
            route_names = getattr(self, "stage_a_route_names_", ["executed_LR"])
            return extract_representative_csp(self.stage_a_route_pipelines_[route_names[0]])
        if stage == "stage_a_imagined" and str(getattr(self, "stage_a_strategy", "direct_binary")) == "runkind_routed_binary":
            return extract_representative_csp(self.stage_a_imag_pipeline_)
        if stage == "stage_b":
            stage_b_strategy = str(getattr(self, "stage_b_strategy", "direct_4class"))
            if stage_b_strategy == "direct_4class":
                return extract_representative_csp(self.stage_b_pipeline_)
            if stage_b_strategy == "factorized_binary":
                return extract_representative_csp(self.stage_b_family_pipeline_)
            return extract_representative_csp(self.stage_b_lr_pipeline_)
        if stage == "stage_b_lr" and str(getattr(self, "stage_b_strategy", "direct_4class")) == "factorized_binary":
            return extract_representative_csp(self.stage_b_lr_pipeline_)
        if stage == "stage_b_ff" and str(getattr(self, "stage_b_strategy", "direct_4class")) == "factorized_binary":
            return extract_representative_csp(self.stage_b_ff_pipeline_)
        raise ValueError(f"Unknown stage: {stage}")

    def to_metadata(self) -> Dict[str, Any]:
        self._check_fitted()
        return {
            "sfreq": self.sfreq,
            "channel_names": list(self.channel_names),
            "random_state": self.random_state,
            "fit_info": dict(self.meta_fit_info_),
            "stage_a_cfg": dict(self.stage_a_cfg.__dict__),
            "stage_b_cfg": dict(self.stage_b_cfg.__dict__),
            "stage_a_strategy": str(getattr(self, "stage_a_strategy", "direct_binary")),
            "stage_b_strategy": str(getattr(self, "stage_b_strategy", "direct_4class")),
        }


def save_model_bundle(bundle: Dict[str, Any], path: str | Path) -> None:
    try:
        import joblib
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "joblib is required to save model bundles. Install with `python -m pip install joblib`."
        ) from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model_bundle(path: str | Path) -> Dict[str, Any]:
    try:
        import joblib
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "joblib is required to load model bundles. Install with `python -m pip install joblib`."
        ) from exc
    return joblib.load(path)
