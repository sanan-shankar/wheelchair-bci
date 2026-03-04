"""EEGMMIDB Riemannian decoding package."""

from .dataset import load_eegmmidb_epochs
from .hierarchical import HierarchicalRiemannModel

__all__ = ["load_eegmmidb_epochs", "HierarchicalRiemannModel"]
