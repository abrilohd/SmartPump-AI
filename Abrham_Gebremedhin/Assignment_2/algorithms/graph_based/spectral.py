"""Spectral clustering (graph-based).

Spectral clustering treats the observations as nodes of a similarity graph.
An RBF (Gaussian) kernel turns distances into edge weights, so nearby students
are strongly connected. The algorithm then embeds the graph with the
eigenvectors of its normalized Laplacian and clusters the embedded points
(here with K-Means).

This allows non-convex cluster shapes that K-Means cannot represent, at the cost
of building an n x n affinity matrix and an eigendecomposition (fine for 300
students, but not suitable for very large datasets).

The RBF width is set with the median-distance heuristic: ``sigma`` equals the
median non-zero pairwise distance, so the kernel adapts to the scale of the
standardized features instead of relying on a hand-tuned constant.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import pairwise_distances

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "08_spectral"
ALGORITHM_NAME = "Spectral Clustering"
FAMILY = "Graph-based"


def _median_heuristic_gamma(X: np.ndarray) -> float:
    """Return ``1 / (2 * sigma^2)`` using the median non-zero distance."""
    distances = pairwise_distances(X, metric="euclidean")
    non_zero = distances[distances > 0]
    if non_zero.size == 0:
        raise ValueError("Spectral clustering needs distinct observations")
    median_distance = float(np.median(non_zero))
    return 1.0 / (2.0 * median_distance**2)


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Build an RBF affinity graph and cluster its spectral embedding."""
    gamma = _median_heuristic_gamma(X)
    model = SpectralClustering(
        n_clusters=run_config.n_clusters,
        affinity="rbf",
        gamma=gamma,
        assign_labels=run_config.spectral_assign_labels,
        random_state=run_config.random_seed,
        n_jobs=-1,
    )
    labels = model.fit_predict(X)

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "affinity": "rbf",
            "gamma": round(gamma, 6),
            "assign_labels": run_config.spectral_assign_labels,
        },
        notes=(
            "RBF affinity with a median-distance kernel width; the final "
            "partition is produced by K-Means in the spectral embedding."
        ),
    )
