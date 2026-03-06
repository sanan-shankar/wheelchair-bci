"""EEGMMIDB Riemannian decoding package."""

from .config import resolve_config
from .dataset import load_eegmmidb_epochs
from .hierarchical import HierarchicalRiemannModel

__all__ = ["resolve_config", "load_eegmmidb_epochs", "HierarchicalRiemannModel"]
