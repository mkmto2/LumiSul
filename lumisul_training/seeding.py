"""Deterministic random seeding utilities across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs deterministically."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def derive_seed(base_seed: int, *offsets: int) -> int:
    """Derive a reproducible child seed from a base seed and integer coordinates."""
    acc = int(base_seed) & 0xFFFFFFFF
    for offset in offsets:
        acc = ((acc * 1664525) + int(offset) + 1013904223) & 0x7FFFFFFF
    return int(acc)
