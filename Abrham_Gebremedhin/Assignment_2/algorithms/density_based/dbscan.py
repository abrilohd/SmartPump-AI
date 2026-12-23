"""DBSCAN (density-based spatial clustering of applications with noise).

DBSCAN finds dense regions separated by sparse regions. A point is a *core*
point if at least ``min_samples`` observations lie within distance ``eps``.
Core points and their neighbours form clusters; observations that do not belong
to any dense region are labelled ``-1`` (noise).

Two consequences matter for the comparison:

* The number of clusters is discovered from the data instead of being fixed.
* Some students are not assigned to any cluster, so all evaluation metrics are
  computed on the clustered subset only and the noise share is reported.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "05_dbscan"
ALGORITHM_NAME = "DBSCAN"
FAMILY = "Density-based"


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Cluster dense regions of the standardized feature space."""
    model = DBSCAN(
        eps=run_config.dbscan_eps,
        min_samples=run_config.dbscan_min_samples,
        metric="euclidean",
        n_jobs=-1,
    )
    labels = model.fit_predict(X)

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "eps": run_config.dbscan_eps,
            "min_samples": run_config.dbscan_min_samples,
            "n_core_samples": int(len(model.core_sample_indices_)),
        },
        notes=(
            "eps and min_samples were chosen from the 8-nearest-neighbour "
            "distance distribution; sparse observations are labelled as noise."
        ),
    )
