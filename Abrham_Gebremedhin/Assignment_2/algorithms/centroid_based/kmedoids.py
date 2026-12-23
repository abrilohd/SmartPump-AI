"""K-Medoids clustering with the PAM algorithm (centroid-based, partitional).

K-Medoids is similar in spirit to K-Means, but each cluster is represented by
an actual observation (the *medoid*) rather than a computed mean. The objective
is to minimise the sum of distances from every point to its nearest medoid.

This module implements the classic PAM (Partitioning Around Medoids) heuristic:

1. BUILD  - choose an initial set of medoids greedily, each new medoid being
            the point that is farthest from the medoids chosen so far.
2. SWAP   - repeatedly try replacing a medoid with a non-medoid point and keep
            the swap with the largest reduction in total distance.

Because medoids are real students, the resulting representatives are easier to
interpret than K-Means centroids. The price is a higher computational cost
(roughly O(k * n^2) per iteration), which is acceptable for 300 records.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "02_kmedoids"
ALGORITHM_NAME = "K-Medoids (PAM)"
FAMILY = "Centroid-based"


def _total_cost(distance_matrix: np.ndarray, medoid_indices: np.ndarray) -> float:
    """Sum of distances from every point to its closest medoid."""
    return float(distance_matrix[:, medoid_indices].min(axis=1).sum())


def _build_initial_medoids(distance_matrix: np.ndarray, n_clusters: int) -> np.ndarray:
    """Greedy BUILD step: spread the initial medoids over the data."""
    n_samples = distance_matrix.shape[0]
    first_medoid = int(np.argmin(distance_matrix.sum(axis=1)))
    medoids = [first_medoid]

    while len(medoids) < n_clusters:
        # Each new medoid is the point whose distance to the nearest already
        # chosen medoid is largest (a cheap, deterministic spread-out rule).
        distance_to_nearest = distance_matrix[:, medoids].min(axis=1).copy()
        distance_to_nearest[medoids] = -np.inf
        medoids.append(int(np.argmax(distance_to_nearest)))

    return np.asarray(medoids, dtype=int)


def _swap_medoids(
    distance_matrix: np.ndarray,
    medoids: np.ndarray,
    max_iter: int,
) -> tuple[np.ndarray, float, int]:
    """SWAP step: best-improvement search over medoid/non-medoid exchanges."""
    best_cost = _total_cost(distance_matrix, medoids)
    n_samples = distance_matrix.shape[0]
    n_iterations = 0

    for _ in range(max_iter):
        best_swap: tuple[int, int] | None = None
        best_swap_cost = best_cost

        for position in range(len(medoids)):
            for candidate in range(n_samples):
                if candidate in medoids:
                    continue
                trial = medoids.copy()
                trial[position] = candidate
                trial_cost = _total_cost(distance_matrix, trial)
                if trial_cost < best_swap_cost - 1e-12:
                    best_swap = (position, int(candidate))
                    best_swap_cost = trial_cost

        if best_swap is None:
            break

        medoids[best_swap[0]] = best_swap[1]
        best_cost = best_swap_cost
        n_iterations += 1

    return medoids, best_cost, n_iterations


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Run PAM on the standardized observations."""
    n_samples = X.shape[0]
    n_clusters = run_config.n_clusters
    if n_clusters < 2:
        raise ValueError("K-Medoids needs at least two clusters")
    if n_clusters >= n_samples:
        raise ValueError("K-Medoids needs fewer clusters than observations")

    distance_matrix = cdist(X, X, metric="euclidean")
    medoids = _build_initial_medoids(distance_matrix, n_clusters)
    medoids, cost, n_swap_iterations = _swap_medoids(
        distance_matrix, medoids, run_config.kmedoids_max_iter
    )

    labels = distance_matrix[:, medoids].argmin(axis=1)

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "medoid_indices": [int(index) for index in medoids],
            "total_medoid_distance": round(cost, 4),
            "n_swap_iterations": n_swap_iterations,
        },
        notes=(
            "PAM (BUILD + SWAP) on Euclidean distances; each cluster is "
            "represented by a real observation."
        ),
    )
