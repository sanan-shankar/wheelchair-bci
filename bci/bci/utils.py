from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def timestamp_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_run_dir(output_root: str | Path, experiment_name: str, seed: int) -> Path:
    root = ensure_dir(output_root)
    run_dir = root / f"{timestamp_str()}_{experiment_name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def json_dump(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def json_load(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def copy_file(src: str | Path, dst: str | Path) -> None:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def sha1_of_jsonable(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(data).hexdigest()[:16]


def get_tqdm():
    try:
        from tqdm import tqdm
    except ModuleNotFoundError:
        def tqdm(iterable: Iterable, **_: Any) -> Iterable:
            return iterable
    return tqdm


def _safe_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"MISSING ({type(exc).__name__})"


def collect_versions() -> Dict[str, str]:
    return {
        "python": os.sys.version.split()[0],
        "numpy": _safe_version("numpy"),
        "pandas": _safe_version("pandas"),
        "scipy": _safe_version("scipy"),
        "mne": _safe_version("mne"),
        "sklearn": _safe_version("sklearn"),
        "matplotlib": _safe_version("matplotlib"),
        "yaml": _safe_version("yaml"),
        "joblib": _safe_version("joblib"),
    }


def set_mpl_configdir(base_dir: str | Path = "outputs") -> Path:
    mpl_dir = ensure_dir(Path(base_dir) / ".mplconfig")
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("MPLBACKEND", "Agg")
    return mpl_dir


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    n = len(y)
    n_classes = len(classes)
    class_w = {c: n / (n_classes * cnt) for c, cnt in zip(classes, counts)}
    return np.asarray([class_w[c] for c in y], dtype=np.float64)


def require_modules(module_names: Iterable[str]) -> None:
    missing = []
    for name in module_names:
        try:
            __import__(name)
        except ModuleNotFoundError:
            missing.append(name)
    if missing:
        raise ModuleNotFoundError(
            "Missing required packages: "
            + ", ".join(missing)
            + ". Install with `python -m pip install -r requirements.txt`."
        )
