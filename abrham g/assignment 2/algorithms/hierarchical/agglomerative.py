"""Agglomerative (bottom-up) hierarchical clustering.

Every observation starts in its own cluster. The two closest clusters are
merged repeatedly until the requested number of clusters remains. This module
uses Ward linkage, which merges the pair of clusters that increases the total
within-cluster variance the least; it tends to produce compact, similarly
sized clusters.

The full merge sequence is also stored so that a dendrogram can be drawn, which
is the natural way to inspect a hierarchical solution.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "03_agglomerative"
ALGORITHM_NAME = "Agglomerative (Ward)"
FAMILY = "Hierarchical"


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Merge observations bottom-up until ``n_clusters`` groups remain."""
    model = AgglomerativeClustering(
        n_clusters=run_config.n_clusters,
        linkage=run_config.agglomerative_linkage,
        metric="euclidean",
    )
    labels = model.fit_predict(X)

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "linkage": run_config.agglomerative_linkage,
            "n_leaves": int(model.n_leaves_),
        },
        notes=(
            "Ward linkage on Euclidean distances; greedy merges, so early "
            "merges are never undone."
        ),
    )
