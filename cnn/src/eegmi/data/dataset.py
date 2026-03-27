from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def mask_by_subjects(meta: pd.DataFrame, subjects: Sequence[str] | None) -> np.ndarray:
    if not subjects:
        return np.ones(len(meta), dtype=bool)
    return meta["subject"].isin(list(subjects)).to_numpy(dtype=bool)


def mask_by_run_kind(meta: pd.DataFrame, run_kind: str | None) -> np.ndarray:
    if run_kind is None or run_kind == "combined":
        return np.ones(len(meta), dtype=bool)
    if run_kind not in {"baseline", "executed", "imagined"}:
        raise ValueError(f"Unsupported run_kind filter: {run_kind}")
    return (meta["run_kind"].astype(str) == run_kind).to_numpy(dtype=bool)


def subset_indices(
    y: np.ndarray,
    meta: pd.DataFrame,
    *,
    subjects: Sequence[str] | None = None,
    run_kind: str | None = None,
    active_only: bool = False,
) -> np.ndarray:
    mask = mask_by_subjects(meta, subjects) & mask_by_run_kind(meta, run_kind)
    if active_only:
        mask &= (y > 0)
    return np.flatnonzero(mask).astype(np.int64, copy=False)


class EEGEpochDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta: pd.DataFrame,
        *,
        add_channel_dim: bool = False,
        indices: np.ndarray | Sequence[int] | None = None,
    ) -> None:
        assert X.ndim == 3, f"X must be [n,C,T], got {X.shape}"
        assert y.ndim == 1, f"y must be [n], got {y.shape}"
        assert len(meta) == len(y) == X.shape[0], "Dataset arrays/meta length mismatch"
        self.X_full = X.astype(np.float32, copy=False)
        self.y_full = y.astype(np.int64, copy=False)
        self.meta_full = meta.reset_index(drop=True)
        if indices is None:
            self.indices = np.arange(self.X_full.shape[0], dtype=np.int64)
        else:
            self.indices = np.asarray(indices, dtype=np.int64)
            if self.indices.size and (int(self.indices.min()) < 0 or int(self.indices.max()) >= self.X_full.shape[0]):
                raise IndexError("Dataset indices out of bounds")
        self.y = self.y_full[self.indices]
        self.meta = self.meta_full.iloc[self.indices].reset_index(drop=True)
        self.add_channel_dim = add_channel_dim
        self.targets = self.y.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, index: int):
        x = self.X_full[int(self.indices[index])]
        if self.add_channel_dim:
            x = x[None, :, :]
        return torch.from_numpy(x.astype(np.float32, copy=False)), int(self.targets[index])


@dataclass
class EEGDataModule:
    train_dataset: EEGEpochDataset
    val_dataset: EEGEpochDataset
    test_dataset: EEGEpochDataset | None = None

    def train_loader(self, **kwargs) -> DataLoader:
        return DataLoader(self.train_dataset, **kwargs)

    def val_loader(self, **kwargs) -> DataLoader:
        return DataLoader(self.val_dataset, **kwargs)

    def test_loader(self, **kwargs) -> DataLoader:
        if self.test_dataset is None:
            raise ValueError("No test_dataset configured")
        return DataLoader(self.test_dataset, **kwargs)
