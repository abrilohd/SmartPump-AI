"""Build the consolidated comparison tables.

The individual algorithms produce labels and metrics; this module turns those
into the files that make the experiment comparable:

* ``algorithm_comparison.csv`` - one row per algorithm with cluster counts,
  noise, the three internal metrics and execution time.
* ``cluster_profiles.csv`` - average engagement indicators per cluster, which
  is what makes the numeric labels interpretable.
* ``k_selection_diagnostics.csv`` - elbow/silhouette/BIC values for a range of k
  for K-Means and the Gaussian mixture, so the choice of k can be inspected
  instead of taken on faith.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

import config
from algorithms.base import ClusteringResult
from evaluation.clustering_metrics import ClusteringMetrics


@dataclass
class AlgorithmOutcome:
    """One completed algorithm run: labels, metrics and runtime."""

    result: ClusteringResult
    metrics: ClusteringMetrics
    execution_time_seconds: float


COMPARISON_COLUMNS = (
    "order",
    "algorithm_key",
    "algorithm",
    "family",
    "n_clusters",
    "n_noise",
    "noise_ratio",
    "n_clustered",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "valid_metrics",
    "execution_time_seconds",
    "metric_explanation",
    "algorithm_notes",
    "status",
)


def build_comparison_table(
    outcomes: list[AlgorithmOutcome],
    n_observations: int,
    decimals: int = 4,
) -> pd.DataFrame:
    """Create the consolidated one-row-per-algorithm comparison table."""
    rows: list[dict[str, object]] = []

    for order, outcome in enumerate(outcomes, start=1):
        result = outcome.result
        metrics = outcome.metrics
        rows.append(
            {
                "order": order,
                "algorithm_key": result.key,
                "algorithm": result.name,
                "family": result.family,
                "n_clusters": metrics.n_clusters,
                "n_noise": metrics.n_noise,
                "noise_ratio": round(metrics.n_noise / n_observations, decimals),
                "n_clustered": metrics.n_clustered,
                "silhouette": round(metrics.silhouette, decimals)
                if metrics.valid_metrics
                else np.nan,
                "davies_bouldin": round(metrics.davies_bouldin, decimals)
                if metrics.valid_metrics
                else np.nan,
                "calinski_harabasz": round(metrics.calinski_harabasz, decimals)
                if metrics.valid_metrics
                else np.nan,
                "valid_metrics": metrics.valid_metrics,
                "execution_time_seconds": round(outcome.execution_time_seconds, 4),
                "metric_explanation": metrics.explanation,
                "algorithm_notes": result.notes,
                "status": "ok",
            }
        )

    return pd.DataFrame(rows, columns=list(COMPARISON_COLUMNS))


def build_cluster_profiles(
    outcomes: list[AlgorithmOutcome],
    imputed_features: pd.DataFrame,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Average each indicator per cluster, for every algorithm."""
    profile_frames: list[pd.DataFrame] = []

    for outcome in outcomes:
        result = outcome.result
        labelled = imputed_features.loc[:, list(feature_columns)].copy()
        labelled["cluster"] = result.labels
        labelled = labelled[labelled["cluster"] != -1]

        if labelled.empty:
            continue

        grouped = labelled.groupby("cluster")
        profiles = grouped[list(feature_columns)].mean()
        profiles.insert(0, "n_students", grouped.size())
        profiles.insert(
            1, "share_of_students", (grouped.size() / len(result.labels))
        )
        profiles.insert(0, "cluster", profiles.index)
        profiles.insert(0, "algorithm_key", result.key)
        profiles.insert(0, "algorithm", result.name)
        profile_frames.append(profiles.reset_index(drop=True))

    if not profile_frames:
        return pd.DataFrame(
            columns=[
                "algorithm",
                "algorithm_key",
                "cluster",
                "n_students",
                "share_of_students",
                *feature_columns,
            ]
        )

    combined = pd.concat(profile_frames, ignore_index=True)
    combined["share_of_students"] = combined["share_of_students"].round(4)
    combined[list(feature_columns)] = combined[list(feature_columns)].round(2)
    return combined


def build_pairwise_agreement(outcomes: list[AlgorithmOutcome]) -> pd.DataFrame:
    """Adjusted Rand index between every pair of partitions.

    The ARI ignores label names (cluster 0 in one result may be cluster 3 in
    another) and is 1 for identical partitions and around 0 for unrelated ones.
    Noise points keep their ``-1`` label, so noise is treated as one group; this
    is stated in the accompanying figure and report.
    """
    names = [outcome.result.name for outcome in outcomes]
    labels = [outcome.result.labels for outcome in outcomes]
    matrix = np.zeros((len(outcomes), len(outcomes)), dtype=float)

    for row in range(len(outcomes)):
        for column in range(len(outcomes)):
            matrix[row, column] = adjusted_rand_score(labels[row], labels[column])

    return pd.DataFrame(
        np.round(matrix, 4), index=pd.Index(names, name="algorithm"), columns=names
    )


def build_model_selection_diagnostics(
    X: np.ndarray,
    run_config: config.RunConfig,
    k_values: range = range(2, 8),
) -> pd.DataFrame:
    """Elbow, silhouette and BIC values for K-Means and the Gaussian mixture."""
    rows: list[dict[str, object]] = []

    for k in k_values:
        kmeans = KMeans(
            n_clusters=k,
            n_init=run_config.kmeans_n_init,
            max_iter=run_config.kmeans_max_iter,
            random_state=run_config.random_seed,
        ).fit(X)
        rows.append(
            {
                "method": "K-Means",
                "k": k,
                "inertia": round(float(kmeans.inertia_), 4),
                "silhouette": round(float(silhouette_score(X, kmeans.labels_)), 4),
                "bic": np.nan,
            }
        )

        mixture = GaussianMixture(
            n_components=k,
            covariance_type=run_config.gmm_covariance_type,
            n_init=run_config.gmm_n_init,
            reg_covar=run_config.gmm_reg_covar,
            random_state=run_config.random_seed,
        ).fit(X)
        mixture_labels = mixture.predict(X)
        rows.append(
            {
                "method": "Gaussian Mixture",
                "k": k,
                "inertia": np.nan,
                "silhouette": round(float(silhouette_score(X, mixture_labels)), 4),
                "bic": round(float(mixture.bic(X)), 4),
            }
        )

    return pd.DataFrame(rows, columns=["method", "k", "inertia", "silhouette", "bic"])


def save_table(frame: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to CSV, creating the parent directory if necessary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
