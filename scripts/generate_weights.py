#!/usr/bin/env python3
"""Generate deterministic demo weights, one file per sorting line.

Each line gets ``<name>.npz`` with arrays ``W`` (n_features, n_classes),
``b`` (n_classes,) and ``labels`` (n_classes,). Files are written
uncompressed so the on-disk byte count is a stable, honest measure of the
memory a resident model accounts for.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

LINES = {
    "line_alpha": {
        "n_features": 8192,
        "labels": [
            "cardboard", "plastic", "metal", "glass",
            "paper", "textile", "organic", "hazardous",
        ],
    },
    "line_beta": {
        "n_features": 8192,
        "labels": ["bottle", "can", "carton", "pouch", "tray", "wrapper"],
    },
    "line_gamma": {
        "n_features": 4096,
        "labels": ["keep", "recycle", "reject", "inspect"],
    },
}


def build_line(seed: int, n_features: int, labels: list[str]):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((n_features, len(labels))) * 0.05).astype(np.float32)
    b = (rng.standard_normal(len(labels)) * 0.01).astype(np.float32)
    return W, b, np.array(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="./weights", help="output directory")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (name, spec) in enumerate(sorted(LINES.items())):
        W, b, labels = build_line(seed=1000 + i, **spec)
        path = out / f"{name}.npz"
        np.savez(path, W=W, b=b, labels=labels)
        print(
            f"wrote {path} ({path.stat().st_size} bytes, "
            f"{W.shape[0]} features, {len(labels)} classes)"
        )


if __name__ == "__main__":
    main()
