"""Divisive (top-down) hierarchical clustering.

Divisive clustering works in the opposite direction to agglomerative
clustering. It starts with one cluster containing every student and repeatedly
splits a cluster until the requested number of clusters is reached.

There is no single canonical "divisive clustering" algorithm in scikit-learn,
so this module implements a standard, transparent greedy variant:

* At every step the cluster with the largest within-cluster sum of squared
  errors (SSE) is selected for splitting. Large, spread-out groups are the ones
  that most need dividing.
* That cluster is split in two with a small 2-means run (multiple restarts).
  This is the common "bisecting k-means" style of divisive clustering and keeps
  each split computationally cheap and deterministic.
* The process stops when the requested number of clusters is reached.

Limitations (documented, not hidden): the procedure is greedy, so an early
split is never reconsidered; choosing the cluster by SSE is a heuristic, not an
exhaustive search over all possible splits; and each split inherits the
assumptions of K-Means (spherical, similarly sized groups). Divisive clustering
is therefore best read as a hierarchical partition, not as a globally optimal
solution.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "04_divisive"
ALGORITHM_NAME = "Divisive (bisecting)"
FAMILY = "Hierarchical"


def _squared_error(points: np.ndarray) -> float:
    """Within-cluster sum of squared distances to the cluster mean."""
    if len(points) == 0:
        return 0.0
    centre = points.mean(axis=0)
    return float(np.sum((points - centre) ** 2))


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Split the data top-down until ``n_clusters`` groups exist."""
    n_samples, n_clusters = X.shape[0], run_config.n_clusters
    if n_clusters < 2:
        raise ValueError("Divisive clustering needs at least two clusters")
    if n_clusters > n_samples:
        raise ValueError("Cannot create more clusters than observations")

    # label -> indices of the observations currently in that cluster
    clusters: dict[int, np.ndarray] = {0: np.arange(n_samples)}
    next_label = 1
    split_history: list[dict[str, float]] = []

    while len(clusters) < n_clusters and len(split_history) < run_config.divisive_max_iter:
        splittable = {label: idx for label, idx in clusters.items() if len(idx) >= 2}
        if not splittable:
            break

        sse_by_label = {label: _squared_error(X[idx]) for label, idx in splittable.items()}
        target_label = max(sse_by_label, key=sse_by_label.get)
        target_indices = clusters.pop(target_label)

        if len(np.unique(X[target_indices], axis=0)) < 2:
            # Identical points cannot be separated; keep the cluster as it is.
            clusters[target_label] = target_indices
            break

        splitter = KMeans(
            n_clusters=2,
            n_init=run_config.kmeans_n_init,
            max_iter=run_config.kmeans_max_iter,
            random_state=run_config.random_seed,
        )
        split_labels = splitter.fit_predict(X[target_indices])
        if len(np.unique(split_labels)) < 2:
            clusters[target_label] = target_indices
            break

        first_child = target_indices[split_labels == 0]
        second_child = target_indices[split_labels == 1]
        clusters[target_label] = first_child
        clusters[next_label] = second_child

        split_history.append(
            {
                "split_cluster": int(target_label),
                "cluster_size": int(len(target_indices)),
                "cluster_sse": round(sse_by_label[target_label], 4),
                "first_child_size": int(len(first_child)),
                "second_child_size": int(len(second_child)),
            }
        )
        next_label += 1

    labels = np.empty(n_samples, dtype=int)
    for label, indices in clusters.items():
        labels[indices] = label

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "n_splits": len(split_history),
            "split_history": split_history,
        },
        notes=(
            "Greedy top-down splitting: largest-SSE cluster is bisected with "
            "2-means at each step."
        ),
    )
