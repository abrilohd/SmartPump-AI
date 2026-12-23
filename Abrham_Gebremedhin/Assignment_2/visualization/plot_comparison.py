"""Comparison figures: metrics, cluster sizes and model-selection diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from evaluation.compare_algorithms import AlgorithmOutcome
from visualization.style import (
    FAMILY_COLORS,
    NOISE_COLOR,
    cluster_color,
    format_metric,
)


def _annotate_bars(
    ax: plt.Axes,
    values: np.ndarray,
    labels: list[str],
    offset: float,
) -> None:
    """Write the value next to every bar, or 'n/a' when it is undefined."""
    for position, (value, label) in enumerate(zip(values, labels)):
        if value is None or value != value:
            ax.text(offset, position, label, va="center", ha="left", fontsize=8)
            continue
        if value >= 0:
            ax.text(value + offset, position, label, va="center", ha="left", fontsize=8)
        else:
            ax.text(value - offset, position, label, va="center", ha="right", fontsize=8)


def plot_metric_comparison(
    comparison: pd.DataFrame,
    output_path: Path,
    decimals: int = 3,
) -> Path:
    """Four horizontal bar charts, one per metric."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("silhouette", "Silhouette score", "higher is better", decimals),
        ("davies_bouldin", "Davies-Bouldin index", "lower is better", decimals),
        ("calinski_harabasz", "Calinski-Harabasz index", "higher is better", 1),
        ("execution_time_seconds", "Execution time (seconds)", "wall-clock time", 3),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    axes = axes.ravel()
    algorithms = comparison["algorithm"].tolist()
    positions = np.arange(len(algorithms))

    for ax, (column, title, direction, digits) in zip(axes, metrics):
        values = comparison[column].to_numpy(dtype=float)
        colors = [
            FAMILY_COLORS.get(family, "#555555") for family in comparison["family"]
        ]
        ax.barh(positions, np.nan_to_num(values, nan=0.0), color=colors, alpha=0.9)
        ax.set_yticks(positions)
        ax.set_yticklabels(algorithms, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_title(f"{title} ({direction})")
        ax.set_xlabel(title)
        ax.grid(axis="y", visible=False)

        finite = values[np.isfinite(values)]
        span = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
        offset = span * 0.02 if span else 0.01
        annotations = [
            format_metric(value, digits) for value in values
        ]
        _annotate_bars(ax, values, annotations, offset)
        ax.set_xlim(
            min(0.0, float(np.nanmin(finite)) if finite.size else 0.0) - span * 0.18,
            max(0.0, float(np.nanmax(finite)) if finite.size else 0.0) + span * 0.22,
        )

    handles = [
        Patch(facecolor=color, label=family)
        for family, color in FAMILY_COLORS.items()
        if family in set(comparison["family"])
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Clustering algorithm comparison on the same standardized dataset",
        fontsize=15,
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        (
            "Internal metrics are computed on clustered students only; "
            "DBSCAN/HDBSCAN noise points are excluded (see algorithm_comparison.csv)."
        ),
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#555555",
    )
    fig.subplots_adjust(top=0.86, bottom=0.12, hspace=0.35, wspace=0.38)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_cluster_size_distribution(
    outcomes: list[AlgorithmOutcome],
    output_path: Path,
) -> Path:
    """Stacked bars showing how many students each algorithm puts in each group."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels_seen = sorted(
        {
            int(label)
            for outcome in outcomes
            for label in np.unique(outcome.result.labels)
            if label != -1
        }
    )

    names = [outcome.result.name for outcome in outcomes]
    positions = np.arange(len(outcomes))
    fig, ax = plt.subplots(figsize=(13, 6.5))

    for position, outcome in enumerate(outcomes):
        labels = outcome.result.labels
        left = 0
        for label in labels_seen:
            count = int(np.sum(labels == label))
            if count == 0:
                continue
            ax.barh(
                position,
                count,
                left=left,
                color=cluster_color(label),
                edgecolor="white",
                linewidth=0.8,
            )
            if count >= 12:
                ax.text(
                    left + count / 2,
                    position,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )
            left += count

        noise = int(np.sum(labels == -1))
        if noise:
            ax.barh(
                position,
                noise,
                left=left,
                color=NOISE_COLOR,
                edgecolor="white",
                linewidth=0.8,
                hatch="//",
            )
            if noise >= 12:
                ax.text(
                    left + noise / 2,
                    position,
                    str(noise),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )

    ax.set_yticks(positions)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of students")
    ax.set_title("Cluster size distribution")
    ax.grid(axis="y", visible=False)

    handles = [
        Patch(facecolor=cluster_color(label), label=f"cluster {label}")
        for label in labels_seen
    ]
    if any(outcome.result.n_noise for outcome in outcomes):
        handles.append(Patch(facecolor=NOISE_COLOR, hatch="//", label="noise"))
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(len(handles), 6),
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_pairwise_agreement(
    agreement: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Heatmap of the adjusted Rand index between all algorithm partitions."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        agreement,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Adjusted Rand index", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Agreement between algorithm partitions (Adjusted Rand index)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    fig.text(
        0.5,
        0.02,
        (
            "1.00 means identical partitions; values near 0 mean agreement close "
            "to chance. Noise labels (-1) are treated as one group."
        ),
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#555555",
    )
    fig.subplots_adjust(bottom=0.16)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_model_selection_diagnostics(
    diagnostics: pd.DataFrame,
    output_path: Path,
    chosen_k: int,
) -> Path:
    """Elbow/silhouette for K-Means and BIC/silhouette for the Gaussian mixture."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kmeans = diagnostics[diagnostics["method"] == "K-Means"].sort_values("k")
    mixture = diagnostics[diagnostics["method"] == "Gaussian Mixture"].sort_values("k")

    fig, (elbow_ax, bic_ax) = plt.subplots(1, 2, figsize=(14, 5.2))

    # --- K-Means: inertia + silhouette ------------------------------------#
    elbow_ax.plot(
        kmeans["k"],
        kmeans["inertia"],
        marker="o",
        color="#1f77b4",
        linewidth=2,
        label="Inertia (left axis)",
    )
    elbow_ax.set_xlabel("Number of clusters (k)")
    elbow_ax.set_ylabel("Inertia (within-cluster SSE)", color="#1f77b4")
    elbow_ax.tick_params(axis="y", labelcolor="#1f77b4")

    silhouette_ax = elbow_ax.twinx()
    silhouette_ax.plot(
        kmeans["k"],
        kmeans["silhouette"],
        marker="s",
        linestyle="--",
        color="#d62728",
        label="Silhouette (right axis)",
    )
    silhouette_ax.set_ylabel("Silhouette score", color="#d62728")
    silhouette_ax.tick_params(axis="y", labelcolor="#d62728")
    silhouette_ax.grid(False)
    elbow_ax.axvline(
        chosen_k, color="#333333", linestyle=":", linewidth=1.2, label="chosen k"
    )
    elbow_ax.set_title("K-Means: elbow and silhouette")
    elbow_ax.legend(loc="upper right", fontsize=8)
    silhouette_ax.legend(loc="lower right", fontsize=8)

    # --- GMM: BIC + silhouette --------------------------------------------#
    bic_ax.plot(
        mixture["k"],
        mixture["bic"],
        marker="o",
        color="#9467bd",
        linewidth=2,
        label="BIC (left axis)",
    )
    bic_ax.set_xlabel("Number of components (k)")
    bic_ax.set_ylabel("BIC", color="#9467bd")
    bic_ax.tick_params(axis="y", labelcolor="#9467bd")

    mixture_silhouette_ax = bic_ax.twinx()
    mixture_silhouette_ax.plot(
        mixture["k"],
        mixture["silhouette"],
        marker="s",
        linestyle="--",
        color="#d62728",
        label="Silhouette (right axis)",
    )
    mixture_silhouette_ax.set_ylabel("Silhouette score", color="#d62728")
    mixture_silhouette_ax.tick_params(axis="y", labelcolor="#d62728")
    mixture_silhouette_ax.grid(False)
    bic_ax.axvline(
        chosen_k, color="#333333", linestyle=":", linewidth=1.2, label="chosen k"
    )
    bic_ax.set_title("Gaussian mixture: BIC and silhouette")
    bic_ax.legend(loc="upper right", fontsize=8)
    mixture_silhouette_ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Model-selection diagnostics over candidate numbers of clusters",
        fontsize=14,
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        (
            "Diagnostics are computed in the full standardized feature space. "
            f"k={chosen_k} was used for the main comparison."
        ),
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#555555",
    )
    fig.subplots_adjust(top=0.86, bottom=0.16, wspace=0.36)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
