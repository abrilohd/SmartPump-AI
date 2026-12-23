"""Clustering evaluation and comparison utilities."""

from evaluation.clustering_metrics import ClusteringMetrics, evaluate_clustering
from evaluation.compare_algorithms import (
    AlgorithmOutcome,
    build_cluster_profiles,
    build_comparison_table,
    build_model_selection_diagnostics,
    build_pairwise_agreement,
)

__all__ = [
    "AlgorithmOutcome",
    "ClusteringMetrics",
    "build_cluster_profiles",
    "build_comparison_table",
    "build_model_selection_diagnostics",
    "build_pairwise_agreement",
    "evaluate_clustering",
]
