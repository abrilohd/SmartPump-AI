"""K-Means clustering (centroid-based, partitional).

K-Means minimises the within-cluster sum of squared distances to the cluster
centroid. It is fast and works well when clusters are roughly spherical and of
similar size, but it must be told the number of clusters in advance and is
sensitive to the initial centroids (mitigated here with several restarts).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "01_kmeans"
ALGORITHM_NAME = "K-Means"
FAMILY = "Centroid-based"


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Group the standardized observations into ``run_config.n_clusters`` groups."""
    model = KMeans(
        n_clusters=run_config.n_clusters,
        n_init=run_config.kmeans_n_init,
        max_iter=run_config.kmeans_max_iter,
        random_state=run_config.random_seed,
    )
    labels = model.fit_predict(X)

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "inertia": float(model.inertia_),
            "n_iter": int(model.n_iter_),
            "n_restarts": run_config.kmeans_n_init,
        },
        notes=(
            "Euclidean distance in standardized feature space; k fixed for a "
            "like-for-like comparison."
        ),
    )
