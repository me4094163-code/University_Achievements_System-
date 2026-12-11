"""Shared compute-device selection for embedding and reranking models."""
from __future__ import annotations

import os


def resolve_device(requested: str | None = None) -> str:
    """Resolve RAG_DEVICE (auto/cpu/cuda/cuda:N) and validate explicit CUDA use."""
    device = (requested or os.environ.get("RAG_DEVICE", "auto")).strip().lower()
    if device == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    if device == "cpu":
        return device
    if device == "cuda" or device.startswith("cuda:"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "CUDA was requested but PyTorch is not installed. Install a CUDA-enabled "
                "PyTorch build for your system."
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Check the NVIDIA driver and "
                "install a CUDA-enabled PyTorch build."
            )
        if device.startswith("cuda:"):
            try:
                index = int(device.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid device: {device}") from exc
            if index < 0 or index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device index {index} is unavailable")
        return device
    raise ValueError("RAG_DEVICE must be one of auto, cpu, cuda, or cuda:N")
