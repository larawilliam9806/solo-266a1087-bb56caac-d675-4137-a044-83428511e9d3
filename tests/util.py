"""Shared helpers for the test-suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_model(
    directory: Path, name: str, n_features: int = 8, n_classes: int = 3
) -> int:
    """Write a valid uncompressed weight file; return its size in bytes."""
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    W = rng.standard_normal((n_features, n_classes)).astype(np.float32)
    b = np.zeros(n_classes, dtype=np.float32)
    labels = np.array([f"{name}_cls{i}" for i in range(n_classes)])
    path = directory / f"{name}.npz"
    np.savez(path, W=W, b=b, labels=labels)
    return path.stat().st_size


def features(n: int = 8) -> np.ndarray:
    return np.linspace(-0.5, 0.5, n, dtype=np.float32)
