"""Figures for individual algorithms and the hierarchical dendrogram."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

import config
from algorithms.base import ClusteringResult
from evaluation.clustering_metrics import ClusteringMetrics
from preprocessing.data_preprocessing import PcaProjection
from visualization.style import (
    NOISE_COLOR,
    cluster_color,
    format_metric,
    humanize_feature,
)


def _cluster_means(
    labels: np.ndarray,
    imputed_values: pd.DataFrame,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Average every indicator per cluster, excluding noise."""
    frame = imputed_values.loc[:, list(feature_columns)].copy()
    frame["cluster"] = labels
    frame = frame[frame["cluster"] != -1]
    return frame.groupby("cluster")[list(feature_columns)].mean()


def plot_algorithm_result(
    projection: PcaProjection,
    result: ClusteringResult,
    metrics: ClusteringMetrics,
    imputed_values: pd.DataFrame,
    output_path: Path,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
    decimals: int = 3,
) -> Path:
    """Scatter plot in PCA space plus a heatmap of cluster profiles."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    coordinates = projection.coordinates
    labels = result.labels
    explained = projection.explained_variance_ratio

    fig, (scatter_ax, profile_ax) = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.6),
        gridspec_kw={"width_ratios": (1.15, 1.0)},
    )

    # --- left panel: PCA scatter -------------------------------------------#
    for label in sorted(np.unique(labels)):
        mask = labels == label
        if label == -1:
            scatter_ax.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=30,
                marker="x",
                linewidths=0.9,
                color=NOISE_COLOR,
                alpha=0.75,
                label=f"noise (n={int(mask.sum())})",
            )
        else:
            scatter_ax.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=38,
                color=cluster_color(int(label)),
                edgecolors="white",
                linewidths=0.5,
                alpha=0.85,
                label=f"cluster {label} (n={int(mask.sum())})",
            )

    scatter_ax.set_xlabel(f"PC1 ({explained[0]:.1%} of variance)")
    scatter_ax.set_ylabel(
        f"PC2 ({explained[1]:.1%} of variance)" if len(explained) > 1 else "PC2"
    )
    scatter_ax.set_title("Cluster assignments (PCA projection)")
    scatter_ax.legend(loc="best", fontsize=8, ncol=2)

    # --- right panel: mean profile heatmap --------------------------------#
    means = _cluster_means(labels, imputed_values, feature_columns)
    if means.empty:
        profile_ax.text(
            0.5,
            0.5,
            "No cluster profiles to display",
            ha="center",
            va="center",
            transform=profile_ax.transAxes,
        )
        profile_ax.set_axis_off()
    else:
        spread = means.std(axis=0).replace(0.0, 1.0)
        standardized = (means - means.mean(axis=0)) / spread

        sns.heatmap(
            standardized.T,
            ax=profile_ax,
            annot=means.T.round(1).astype(str).to_numpy(),
            fmt="",
            cmap="RdBu_r",
            center=0.0,
            vmin=-2.0,
            vmax=2.0,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "cluster mean (z-score across clusters)"},
            xticklabels=[f"C{int(label)}" for label in means.index],
            yticklabels=[humanize_feature(column) for column in feature_columns],
        )
        profile_ax.set_title("Average indicator values per cluster")
        profile_ax.set_xlabel("Cluster")
        profile_ax.set_ylabel("")

    # --- titles and honest annotation -------------------------------------#
    fig.suptitle(f"{result.name} - {result.family}", fontsize=15, y=0.98)
    fig.text(
        0.5,
        0.925,
        (
            f"{metrics.n_clusters} clusters | {metrics.n_noise} noise points | "
            f"silhouette {format_metric(metrics.silhouette, decimals)} | "
            f"Davies-Bouldin {format_metric(metrics.davies_bouldin, decimals)} | "
            f"Calinski-Harabasz {format_metric(metrics.calinski_harabasz, 1)}"
        ),
        ha="center",
        fontsize=9,
        color="#333333",
    )
    fig.text(
        0.5,
        0.015,
        (
            "Clustering uses all standardized features; the scatter is a 2-D PCA "
            "projection and may not preserve every cluster relationship."
        ),
        ha="center",
        fontsize=8,
        style="italic",
        color="#555555",
    )

    fig.subplots_adjust(top=0.86, bottom=0.14, wspace=0.35, left=0.06, right=0.98)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_dendrogram(
    scaled_values: np.ndarray,
    n_clusters: int,
    output_path: Path,
    method: str = "ward",
) -> Path:
    """Draw a truncated dendrogram with the cut used for the chosen k."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    merge_table = linkage(scaled_values, method=method, metric="euclidean")
    heights = merge_table[:, 2]
    cut_index = max(1, min(len(heights) - 1, len(scaled_values) - n_clusters))
    cut_height = float((heights[cut_index - 1] + heights[cut_index]) / 2.0)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    dendrogram(
        merge_table,
        truncate_mode="lastp",
        p=30,
        show_contracted=True,
        leaf_rotation=90,
        leaf_font_size=8,
        color_threshold=cut_height,
        above_threshold_color="#999999",
        ax=ax,
    )
    ax.axhline(
        cut_height,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label=f"cut for {n_clusters} clusters",
    )
    ax.set_title(f"Agglomerative clustering - {method.title()} dendrogram (last 30 merges)")
    ax.set_xlabel("Students (bracketed numbers are collapsed cluster sizes)")
    ax.set_ylabel("Merge distance (Ward)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
