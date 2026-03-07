"""Subject-level splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from .constants import normalize_subjects, subject_id_sort_key
from .io_utils import save_json


def discover_subjects(data_root: str | Path) -> List[str]:
    root = Path(data_root)
    subjects = [p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("S") and len(p.name) == 4]
    return sorted(subjects, key=subject_id_sort_key)


def make_subject_split(subjects: Iterable[str], n_test: int = 9, seed: int = 0) -> Dict[str, List[str]]:
    subjects = normalize_subjects(subjects)
    if len(subjects) < n_test + 1:
        raise ValueError(f"Need at least {n_test+1} subjects, got {len(subjects)}")
    rng = np.random.default_rng(int(seed))
    order = np.array(subjects, dtype=object)
    rng.shuffle(order)
    test = sorted(order[:n_test].tolist(), key=subject_id_sort_key)
    train = sorted(order[n_test:].tolist(), key=subject_id_sort_key)
    assert_no_subject_overlap(train, test)
    return {"train_subjects": train, "test_subjects": test}


def assert_no_subject_overlap(train_subjects: Iterable[str], test_subjects: Iterable[str]) -> None:
    train = set(normalize_subjects(train_subjects))
    test = set(normalize_subjects(test_subjects))
    overlap = sorted(train & test)
    if overlap:
        raise ValueError(f"Subject leakage detected (train/test overlap): {overlap}")


def save_subject_split(path: str | Path, split: Dict[str, List[str]], seed: int | None = None) -> Path:
    payload = dict(split)
    if seed is not None:
        payload["seed"] = int(seed)
    return save_json(path, payload)
