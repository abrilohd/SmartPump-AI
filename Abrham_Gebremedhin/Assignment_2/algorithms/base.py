"""Shared types for the clustering algorithms.

Every algorithm module exposes a ``cluster(X, config)`` function that returns a
:class:`ClusteringResult`. Keeping the output shape identical means that
``main.py`` can save, evaluate and plot every algorithm in exactly the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Label used by density-based methods for points that belong to no cluster.
NOISE_LABEL = -1


@dataclass
class ClusteringResult:
    """Cluster labels plus optional, algorithm-specific diagnostics."""

    key: str
    name: str
    family: str
    labels: np.ndarray
    details: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        self.labels = np.asarray(self.labels, dtype=int)
        if self.labels.ndim != 1:
            raise ValueError(f"{self.key}: expected one-dimensional labels")
        if len(self.labels) == 0:
            raise ValueError(f"{self.key}: received an empty label array")
        if not self.key or not self.name or not self.family:
            raise ValueError("key, name and family must be non-empty")

    @property
    def n_clusters(self) -> int:
        """Number of real clusters (noise excluded)."""
        return len(set(self.labels[self.labels != NOISE_LABEL]))

    @property
    def n_noise(self) -> int:
        """Number of noise points (always 0 for methods without a noise label)."""
        return int(np.sum(self.labels == NOISE_LABEL))

    def validate_against(self, n_samples: int) -> None:
        """Raise if the labels cannot belong to ``n_samples`` observations."""
        if len(self.labels) != n_samples:
            raise ValueError(
                f"{self.key}: {len(self.labels)} labels for {n_samples} observations"
            )
