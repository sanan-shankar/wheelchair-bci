from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DatasetConfig:
    data_root: str
    subjects: Optional[List[str]] = None
    channel_mode: str = "motor23"  # "motor23" or "all64"
    channels: Optional[List[str]] = None
    tmin: float = 0.5
    tmax: float = 4.0
    baseline_stride_sec: float = 0.5
    sfreq_expected: float = 160.0
    l_freq: float = 8.0
    h_freq: float = 30.0
    notch_freqs: List[float] = field(default_factory=list)
    reref: str = "average"  # "average" or "none"
    montage_name: str = "standard_1005"
    cache_enabled: bool = True
    cache_dir: str = "outputs/cache"
    preload: bool = True

    def validate(self) -> None:
        if self.tmax <= self.tmin:
            raise ValueError(f"tmax must be > tmin, got tmin={self.tmin}, tmax={self.tmax}")
        if self.baseline_stride_sec <= 0:
            raise ValueError("baseline_stride_sec must be > 0")
        if self.channel_mode not in {"motor23", "all64"}:
            raise ValueError(f"Unsupported channel_mode: {self.channel_mode}")
        if self.reref not in {"average", "none"}:
            raise ValueError(f"Unsupported reref: {self.reref}")


@dataclass
class StageModelConfig:
    feature_type: str = "csp"  # csp | csp_lda
    classifier: str = "lda_shrinkage"  # linear_svm | lda_shrinkage
    csp_n_components: int = 4
    csp_reg: str = "oas"
    svm_c: float = 1.0
    lda_solver: str = "lsqr"
    lda_shrinkage: str = "auto"

    def validate(self) -> None:
        if self.feature_type not in {"csp", "csp_lda"}:
            raise ValueError(f"Unsupported feature_type: {self.feature_type}")
        if self.classifier not in {"linear_svm", "lda_shrinkage"}:
            raise ValueError(f"Unsupported classifier: {self.classifier}")
        if self.csp_n_components <= 0:
            raise ValueError("csp_n_components must be > 0")


@dataclass
class ModelConfig:
    stage_a: StageModelConfig = field(default_factory=StageModelConfig)
    stage_b: StageModelConfig = field(default_factory=lambda: StageModelConfig(csp_n_components=6))

    def validate(self) -> None:
        self.stage_a.validate()
        self.stage_b.validate()


@dataclass
class SplitConfig:
    seed: int = 42
    n_train_subjects: int = 100
    n_test_subjects: int = 9

    def validate(self) -> None:
        if self.n_train_subjects <= 0 or self.n_test_subjects <= 0:
            raise ValueError("Split sizes must be positive.")


@dataclass
class PlotConfig:
    enabled: bool = True
    psd_per_subject: bool = True
    max_psd_subjects: int = 3


@dataclass
class RuntimeConfig:
    n_jobs: int = 1
    verbose: bool = False


@dataclass
class TrainConfig:
    seed: int = 42
    experiment_name: str = "eegmmidb_classical"
    output_root: str = "outputs"
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig(data_root=""))
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    plots: PlotConfig = field(default_factory=PlotConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self) -> None:
        if not self.dataset.data_root:
            raise ValueError("dataset.data_root is required")
        self.dataset.validate()
        self.split.validate()
        self.model.validate()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _stage_from_dict(d: Dict[str, Any]) -> StageModelConfig:
    return StageModelConfig(
        feature_type=d.get("feature_type", "csp"),
        classifier=d.get("classifier", "lda_shrinkage"),
        csp_n_components=int(d.get("csp_n_components", 4)),
        csp_reg=str(d.get("csp_reg", "oas")),
        svm_c=float(d.get("svm_c", 1.0)),
        lda_solver=str(d.get("lda_solver", "lsqr")),
        lda_shrinkage=str(d.get("lda_shrinkage", "auto")),
    )


def train_config_from_dict(d: Dict[str, Any]) -> TrainConfig:
    dataset_d = dict(d.get("dataset", {}))
    model_d = dict(d.get("model", {}))
    split_d = dict(d.get("split", {}))
    plots_d = dict(d.get("plots", {}))
    runtime_d = dict(d.get("runtime", {}))
    dataset = DatasetConfig(
        data_root=str(dataset_d.get("data_root", "")),
        subjects=list(dataset_d["subjects"]) if dataset_d.get("subjects") is not None else None,
        channel_mode=str(dataset_d.get("channel_mode", "motor23")),
        channels=list(dataset_d["channels"]) if dataset_d.get("channels") is not None else None,
        tmin=float(dataset_d.get("tmin", 0.5)),
        tmax=float(dataset_d.get("tmax", 4.0)),
        baseline_stride_sec=float(dataset_d.get("baseline_stride_sec", 0.5)),
        sfreq_expected=float(dataset_d.get("sfreq_expected", 160.0)),
        l_freq=float(dataset_d.get("l_freq", 8.0)),
        h_freq=float(dataset_d.get("h_freq", 30.0)),
        notch_freqs=[float(x) for x in dataset_d.get("notch_freqs", [])],
        reref=str(dataset_d.get("reref", "average")),
        montage_name=str(dataset_d.get("montage_name", "standard_1005")),
        cache_enabled=bool(dataset_d.get("cache_enabled", True)),
        cache_dir=str(dataset_d.get("cache_dir", "outputs/cache")),
        preload=bool(dataset_d.get("preload", True)),
    )
    model = ModelConfig(
        stage_a=_stage_from_dict(dict(model_d.get("stage_a", {}))),
        stage_b=_stage_from_dict(dict(model_d.get("stage_b", {}))),
    )
    split = SplitConfig(
        seed=int(split_d.get("seed", d.get("seed", 42))),
        n_train_subjects=int(split_d.get("n_train_subjects", 100)),
        n_test_subjects=int(split_d.get("n_test_subjects", 9)),
    )
    plots = PlotConfig(
        enabled=bool(plots_d.get("enabled", True)),
        psd_per_subject=bool(plots_d.get("psd_per_subject", True)),
        max_psd_subjects=int(plots_d.get("max_psd_subjects", 3)),
    )
    runtime = RuntimeConfig(
        n_jobs=int(runtime_d.get("n_jobs", 1)),
        verbose=bool(runtime_d.get("verbose", False)),
    )
    cfg = TrainConfig(
        seed=int(d.get("seed", split.seed)),
        experiment_name=str(d.get("experiment_name", "eegmmidb_classical")),
        output_root=str(d.get("output_root", "outputs")),
        dataset=dataset,
        split=split,
        model=model,
        plots=plots,
        runtime=runtime,
    )
    cfg.validate()
    return cfg


def load_train_config(path: str | Path) -> TrainConfig:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return train_config_from_dict(data)


def save_train_config_yaml(cfg: TrainConfig, path: str | Path) -> None:
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
