"""Runtime utilities for CUDA acceleration, warning suppression, and live per-training output."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any
import warnings

_CUDA_AVAILABLE_CACHE: bool | None = None


def suppress_all_warnings() -> None:
    """Suppress Python, RDKit, Optuna, Matplotlib, and PyG warnings cleanly."""
    os.environ["PYTHONWARNINGS"] = "ignore"
    warnings.filterwarnings("ignore")

    for logger_name in ("optuna", "matplotlib", "pyparsing", "torch_geometric", "lightgbm"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)

    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
    except Exception:
        pass


def is_cuda_available() -> bool:
    """Return True if PyTorch detects an accessible CUDA GPU."""
    global _CUDA_AVAILABLE_CACHE
    if _CUDA_AVAILABLE_CACHE is not None:
        return _CUDA_AVAILABLE_CACHE
    try:
        import torch

        _CUDA_AVAILABLE_CACHE = bool(torch.cuda.is_available())
    except Exception:
        _CUDA_AVAILABLE_CACHE = False
    return _CUDA_AVAILABLE_CACHE


def resolve_xgboost_device(device_spec: str = "cuda") -> str:
    """Resolve ``device`` argument for XGBoost (``'cuda'`` when requested/auto and available)."""
    spec = (device_spec or "cuda").strip().lower()
    if spec.startswith("cuda") or spec == "auto":
        return "cuda" if is_cuda_available() else "cpu"
    return "cpu"


def configure_cuda_acceleration(device_spec: str = "cuda", enable_tf32: bool = True):
    """Resolve PyTorch device (preferring CUDA) and enable high-throughput CUDA flags."""
    import torch

    spec = (device_spec or "cuda").strip().lower()
    if spec == "auto" or spec.startswith("cuda"):
        if torch.cuda.is_available():
            device = torch.device("cuda" if spec == "auto" else spec)
            if enable_tf32:
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    torch.set_float32_matmul_precision("high")
                except Exception:
                    pass
            return device
        return torch.device("cpu")
    return torch.device(spec)


def get_device_label(device_spec: str = "cuda") -> str:
    """Return a concise human-readable hardware label (e.g. ``cuda:0 (RTX 5080 ...)``)."""
    spec = (device_spec or "cuda").strip().lower()
    if (spec == "auto" or spec.startswith("cuda")) and is_cuda_available():
        try:
            import torch

            idx = 0
            if ":" in spec:
                idx = int(spec.split(":", 1)[1])
            return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
        except Exception:
            return "cuda"
    return "cpu"


def format_metrics_inline(task: str, metrics: dict[str, Any]) -> str:
    """Format regression or classification metrics into a concise single-line summary."""
    if task == "regression":
        parts = [
            f"R²={metrics['r2']:.4f}" if metrics.get("r2") is not None else "R²=nan",
            f"MAE={metrics['mae']:.4f}",
            f"RMSE={metrics['rmse']:.4f}",
        ]
        if metrics.get("pearson_r") is not None:
            parts.append(f"r={metrics['pearson_r']:.4f}")
        return " | ".join(parts)

    parts = [
        f"Acc={metrics['accuracy']:.4f}",
        f"F1_macro={metrics['f1_macro']:.4f}",
        f"BalAcc={metrics['balanced_accuracy']:.4f}",
    ]
    if metrics.get("roc_auc") is not None:
        parts.append(f"AUC={metrics['roc_auc']:.4f}")
    return " | ".join(parts)


def emit_step_result(message: str) -> None:
    """Immediately print a single training step's result to stdout with flush."""
    sys.stdout.write(message + "\n")
    sys.stdout.flush()
