"""Internal clustering quality metrics.

The three metrics used in this project measure different things:

* **Silhouette score** (-1 to 1, higher is better) compares the average distance
  to points in the same cluster with the average distance to points in the
  nearest other cluster. It rewards compact, well-separated clusters.
* **Davies-Bouldin index** (0 and up, lower is better) compares within-cluster
  spread with between-cluster distances and averages the worst ratio per
  cluster. It favours compact clusters that are far apart.
* **Calinski-Harabasz index** (0 and up, higher is better) is the ratio of
  between-cluster to within-cluster dispersion, scaled by the degrees of
  freedom. It tends to favour a larger number of clusters.

All three metrics assume that clusters are roughly convex and that "closer" is
better. They therefore do not perfectly describe density-based clusters with
arbitrary shapes, and they cannot judge whether the discovered groups are
meaningful for a real educational question. They are used here for a consistent
quantitative comparison, not as proof that one algorithm is "correct".

Noise handling: DBSCAN and HDBSCAN label some observations as noise (``-1``).
Metrics are computed on the clustered observations only, because noise points do
not belong to any cluster. The number and share of noise points are reported
alongside the metrics so that a high score obtained by discarding many students
is easy to spot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from algorithms.base import NOISE_LABEL


@dataclass
class ClusteringMetrics:
    """Metric values plus the context needed to interpret them honestly."""

    n_clusters: int
    n_noise: int
    n_clustered: int
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    valid_metrics: bool
    explanation: str

    def has_valid_metrics(self) -> bool:
        return self.valid_metrics

    def to_record(self) -> dict[str, object]:
        return asdict(self)


def _undefined(explanation: str, n_clusters: int, n_noise: int, n_clustered: int) -> ClusteringMetrics:
    """Return a metrics object for a configuration where metrics are undefined."""
    nan = float("nan")
    return ClusteringMetrics(
        n_clusters=n_clusters,
        n_noise=n_noise,
        n_clustered=n_clustered,
        silhouette=nan,
        davies_bouldin=nan,
        calinski_harabasz=nan,
        valid_metrics=False,
        explanation=explanation,
    )


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    metric_name: str = "euclidean",
) -> ClusteringMetrics:
    """Compute the three internal metrics, guarding invalid configurations."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels).astype(int)

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if labels.shape[0] != X.shape[0]:
        raise ValueError(
            f"Got {labels.shape[0]} labels for {X.shape[0]} observations"
        )

    noise_mask = labels == NOISE_LABEL
    n_noise = int(np.sum(noise_mask))
    clustered_X = X[~noise_mask]
    clustered_labels = labels[~noise_mask]
    n_clustered = int(len(clustered_labels))
    unique_labels = np.unique(clustered_labels)
    n_clusters = int(len(unique_labels))

    if n_clusters < 2:
        reason = (
            "Metrics are undefined because fewer than two clusters were found"
            + (" after excluding noise." if n_noise else ".")
        )
        return _undefined(reason, n_clusters, n_noise, n_clustered)

    if n_clusters >= n_clustered:
        reason = (
            "Metrics are undefined because every clustered point is its own "
            "cluster (silhouette needs more points than clusters)."
        )
        return _undefined(reason, n_clusters, n_noise, n_clustered)

    try:
        silhouette = float(silhouette_score(clustered_X, clustered_labels, metric=metric_name))
        davies_bouldin = float(davies_bouldin_score(clustered_X, clustered_labels))
        calinski_harabasz = float(calinski_harabasz_score(clustered_X, clustered_labels))
    except ValueError as error:
        return _undefined(
            f"Metric computation failed: {error}",
            n_clusters,
            n_noise,
            n_clustered,
        )

    if n_noise:
        explanation = (
            f"Metrics computed on {n_clustered} of {len(labels)} observations; "
            f"{n_noise} noise points excluded. Noise share: {n_noise / len(labels):.1%}."
        )
    else:
        explanation = f"Metrics computed on all {n_clustered} observations."

    return ClusteringMetrics(
        n_clusters=n_clusters,
        n_noise=n_noise,
        n_clustered=n_clustered,
        silhouette=silhouette,
        davies_bouldin=davies_bouldin,
        calinski_harabasz=calinski_harabasz,
        valid_metrics=True,
        explanation=explanation,
    )
