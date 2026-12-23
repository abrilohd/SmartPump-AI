"""Dataset-level figures: distributions, correlations and overall PCA view."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

import config
from preprocessing.data_preprocessing import PcaProjection
from visualization.style import humanize_feature


def plot_feature_distributions(
    imputed_values: pd.DataFrame,
    output_path: Path,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
) -> Path:
    """Grid of histograms with kernel density estimates, one per indicator."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_columns = 4
    n_rows = int(np.ceil(len(feature_columns) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(15, 3.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, column in zip(axes, feature_columns):
        values = imputed_values[column].dropna()
        sns.histplot(
            values,
            bins=22,
            kde=True,
            color="#4c72b0",
            edgecolor="white",
            linewidth=0.4,
            ax=ax,
        )
        median = float(values.median())
        ax.axvline(median, color="#d62728", linestyle="--", linewidth=1.1)
        ax.set_title(humanize_feature(column), fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("Students")
        ax.text(
            0.97,
            0.92,
            f"median {median:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#d62728",
        )

    for ax in axes[len(feature_columns):]:
        ax.set_axis_off()

    fig.suptitle(
        "Distribution of student engagement indicators "
        f"(n={len(imputed_values)}, missing values median-imputed)",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(
    imputed_values: pd.DataFrame,
    output_path: Path,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
) -> Path:
    """Pearson correlation matrix of the engagement indicators."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    correlation = imputed_values.loc[:, list(feature_columns)].corr(numeric_only=True)
    mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Pearson correlation", "shrink": 0.8},
        xticklabels=[humanize_feature(column) for column in feature_columns],
        yticklabels=[humanize_feature(column) for column in feature_columns],
        ax=ax,
    )
    ax.set_title("Correlation between engagement indicators (lower triangle)")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_pca_overview(
    projection: PcaProjection,
    output_path: Path,
    n_students: int,
) -> Path:
    """Unlabelled PCA view of the whole dataset."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    explained = projection.explained_variance_ratio
    coordinates = projection.coordinates

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        s=30,
        color="#4c72b0",
        alpha=0.7,
        edgecolors="white",
        linewidths=0.4,
    )
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} of variance)")
    ax.set_ylabel(
        f"PC2 ({explained[1]:.1%} of variance)" if len(explained) > 1 else "PC2"
    )
    ax.set_title(f"Dataset overview: PCA projection of {n_students} students")
    ax.text(
        0.02,
        0.02,
        (
            "Points show all eight standardized indicators projected on two "
            "principal components.\nNo cluster labels were used to build this plot."
        ),
        transform=ax.transAxes,
        fontsize=8,
        style="italic",
        color="#555555",
        va="bottom",
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
