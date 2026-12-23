"""HDBSCAN (hierarchical density-based clustering).

HDBSCAN extends DBSCAN by building a hierarchy of density levels and extracting
the clusters that are most persistent across those levels. This removes the
need to choose a single global ``eps``; the parameters describe the smallest
group that may count as a cluster (``min_cluster_size``) and how conservative
the density estimate is (``min_samples``).

As with DBSCAN, observations in low-density regions are labelled ``-1``. The
implementation used here ships with scikit-learn (``sklearn.cluster.HDBSCAN``),
so no separate ``hdbscan`` package is required.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "06_hdbscan"
ALGORITHM_NAME = "HDBSCAN"
FAMILY = "Density-based"


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Extract persistent density clusters from the standardized data."""
    model = HDBSCAN(
        min_cluster_size=run_config.hdbscan_min_cluster_size,
        min_samples=run_config.hdbscan_min_samples,
        cluster_selection_method="eom",
        copy=True,
    )
    labels = model.fit_predict(X)

    assigned = labels != -1
    membership = getattr(model, "probabilities_", None)
    mean_membership = (
        float(np.mean(membership[assigned]))
        if membership is not None and assigned.any()
        else float("nan")
    )

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "min_cluster_size": run_config.hdbscan_min_cluster_size,
            "min_samples": run_config.hdbscan_min_samples,
            "mean_membership_probability": round(mean_membership, 4),
        },
        notes=(
            "Excess-of-mass cluster selection; soft membership probabilities "
            "are available, but hard labels are used for evaluation."
        ),
    )
