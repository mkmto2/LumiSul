"""Tabular, ensemble, and modern PyTorch Geometric GNN model factories."""

from lumisul_training.models.ensembles import build_nested_ensembles
from lumisul_training.models.tabular import (
    TREE_MODEL_NAMES,
    build_tabular_pipeline,
    is_scale_sensitive,
    suggest_tabular_params,
)

__all__ = [
    "TREE_MODEL_NAMES",
    "build_tabular_pipeline",
    "build_nested_ensembles",
    "is_scale_sensitive",
    "suggest_tabular_params",
]
