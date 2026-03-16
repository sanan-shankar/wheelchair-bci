from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .utils import json_dump, json_load


def make_subject_split(
    subjects: Iterable[str],
    n_train: int = 100,
    n_test: int = 9,
    seed: int = 42,
) -> Dict[str, object]:
    subjects_sorted = sorted(set(subjects))
    if len(subjects_sorted) != len(list(set(subjects_sorted))):
        raise ValueError("Duplicate subject IDs in split input.")
    if n_train + n_test > len(subjects_sorted):
        raise ValueError(
            f"Requested n_train+n_test={n_train+n_test} exceeds available subjects={len(subjects_sorted)}"
        )
    rng = np.random.default_rng(seed)
    perm = np.array(subjects_sorted, dtype=object)
    rng.shuffle(perm)
    train_subjects = sorted(perm[:n_train].tolist())
    test_subjects = sorted(perm[n_train:n_train + n_test].tolist())
    overlap = sorted(set(train_subjects) & set(test_subjects))
    if overlap:
        raise AssertionError(f"Subject leakage in split: {overlap}")
    return {
        "seed": int(seed),
        "n_total_subjects": int(len(subjects_sorted)),
        "n_train_subjects": int(len(train_subjects)),
        "n_test_subjects": int(len(test_subjects)),
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
    }


def save_split_json(split: Dict[str, object], path: str | Path) -> None:
    json_dump(split, path)


def load_split_json(path: str | Path) -> Dict[str, object]:
    split = json_load(path)
    train = set(split["train_subjects"])
    test = set(split["test_subjects"])
    if train & test:
        raise ValueError(f"Split file contains overlapping subjects: {sorted(train & test)}")
    return split


def subject_masks_from_meta(meta: pd.DataFrame, split: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    train = set(split["train_subjects"])
    test = set(split["test_subjects"])
    subj = meta["subject"].astype(str).to_numpy()
    train_mask = np.array([s in train for s in subj], dtype=bool)
    test_mask = np.array([s in test for s in subj], dtype=bool)
    if np.any(train_mask & test_mask):
        raise AssertionError("Meta contains rows that belong to both train and test masks.")
    return train_mask, test_mask


def slice_dataset(
    X: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    return X[mask], y[mask], meta.loc[mask].reset_index(drop=True)

