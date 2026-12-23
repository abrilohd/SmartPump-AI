"""End-to-end entry point for the student-engagement clustering study.

Run with::

    python main.py

The script generates the dataset if it is missing, prepares the features, runs
all eight clustering algorithms, saves cluster assignments, metrics and figures,
builds the consolidated comparison, and finally verifies that every expected
output exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from algorithms import ALGORITHM_MODULES
from data import generate_dataset
from evaluation.clustering_metrics import evaluate_clustering
from evaluation.compare_algorithms import (
    AlgorithmOutcome,
    build_cluster_profiles,
    build_comparison_table,
    build_model_selection_diagnostics,
    build_pairwise_agreement,
    save_table,
)
from preprocessing.data_preprocessing import (
    PreparedFeatures,
    load_dataset,
    prepare_features,
    project_with_pca,
)
from visualization import plot_clusters, plot_comparison, plot_dataset
from visualization.style import configure_plot_style

LOGGER = logging.getLogger("student-engagement-clustering")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options (all optional; the defaults reproduce the report)."""
    parser = argparse.ArgumentParser(
        description="Run the eight clustering algorithms on the student-engagement data."
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Regenerate data/student_engagement.csv even if it already exists.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed used by the clustering algorithms.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Override the number of clusters used by partitional methods.",
    )
    return parser.parse_args(argv)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_run_config(args: argparse.Namespace) -> config.RunConfig:
    """Apply command-line overrides to the default configuration."""
    overrides: dict[str, object] = {}
    if args.seed is not None:
        overrides["random_seed"] = args.seed
    if args.k is not None:
        overrides["n_clusters"] = args.k

    run_config = replace(config.RunConfig(), **overrides)
    if run_config.n_clusters < 2:
        raise ValueError("The number of clusters must be at least 2")
    return run_config


def ensure_dataset(regenerate: bool) -> Path:
    """Create the dataset when missing (or when regeneration is requested)."""
    if regenerate or not config.DATASET_PATH.exists():
        LOGGER.info("Generating synthetic dataset at %s", config.DATASET_PATH)
        return generate_dataset.save_dataset(
            config.DATASET_PATH, generate_dataset.DEFAULT_RANDOM_SEED
        )
    LOGGER.info("Using existing dataset at %s", config.DATASET_PATH)
    return config.DATASET_PATH


def log_dataset_summary(frame: pd.DataFrame, prepared: PreparedFeatures) -> None:
    """Report shape, missing values and imputation before clustering."""
    LOGGER.info("Dataset: %d students x %d indicators", len(frame), len(config.FEATURE_COLUMNS))
    missing = {column: count for column, count in prepared.missing_counts.items() if count}
    if missing:
        LOGGER.info("Missing values median-imputed: %s", missing)
    else:
        LOGGER.info("No missing values found; median imputation was a no-op")
    LOGGER.info(
        "Standardized matrix: mean=%.2e, std=%.3f",
        float(prepared.scaled_values.mean()),
        float(prepared.scaled_values.std()),
    )


def run_algorithms(
    X: np.ndarray,
    run_config: config.RunConfig,
) -> list[AlgorithmOutcome]:
    """Execute every algorithm, timing it and computing its metrics."""
    outcomes: list[AlgorithmOutcome] = []
    failures: list[tuple[str, Exception]] = []

    for module in ALGORITHM_MODULES:
        LOGGER.info("Running %-28s [%s]", module.ALGORITHM_NAME, module.FAMILY)
        started = time.perf_counter()
        try:
            result = module.cluster(X, run_config)
            result.validate_against(len(X))
            elapsed = time.perf_counter() - started
            metrics = evaluate_clustering(X, result.labels)
        except Exception as error:  # keep going so other algorithms still run
            LOGGER.exception("Algorithm %s failed", module.ALGORITHM_NAME)
            failures.append((module.ALGORITHM_NAME, error))
            continue

        outcomes.append(AlgorithmOutcome(result, metrics, elapsed))
        LOGGER.info(
            "  %d clusters, %d noise, silhouette=%s, %.3fs",
            metrics.n_clusters,
            metrics.n_noise,
            f"{metrics.silhouette:.3f}" if metrics.valid_metrics else "n/a",
            elapsed,
        )

    if failures:
        details = "; ".join(f"{name}: {error}" for name, error in failures)
        raise RuntimeError(f"Some algorithms failed and results are incomplete: {details}")

    return outcomes


def _assignment_frame(prepared: PreparedFeatures, labels: np.ndarray) -> pd.DataFrame:
    """student_id + imputed indicators + cluster label."""
    frame = prepared.imputed_values.copy()
    frame.insert(0, config.STUDENT_ID_COLUMN, prepared.student_ids.to_numpy())
    frame["cluster"] = labels
    return frame


def _metrics_frame(outcome: AlgorithmOutcome) -> pd.DataFrame:
    """One-row metrics table for a single algorithm."""
    record = outcome.metrics.to_record()
    rounded = {
        key: round(value, 4) if isinstance(value, float) else value
        for key, value in record.items()
    }
    row = {
        "algorithm_key": outcome.result.key,
        "algorithm": outcome.result.name,
        "family": outcome.result.family,
        **rounded,
    }
    return pd.DataFrame(
        [row],
        columns=[
            "algorithm_key",
            "algorithm",
            "family",
            "n_clusters",
            "n_noise",
            "n_clustered",
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "valid_metrics",
            "explanation",
        ],
    )


def save_individual_outputs(
    outcomes: list[AlgorithmOutcome],
    prepared: PreparedFeatures,
    projection,
    run_config: config.RunConfig,
) -> list[Path]:
    """Save assignments, metrics and one figure per algorithm."""
    saved: list[Path] = []

    for outcome in outcomes:
        result = outcome.result

        assignment_path = config.ASSIGNMENTS_DIR / f"{result.key}.csv"
        _assignment_frame(prepared, result.labels).to_csv(assignment_path, index=False)
        saved.append(assignment_path)

        metrics_path = config.INDIVIDUAL_METRICS_DIR / f"{result.key}_metrics.csv"
        save_table(_metrics_frame(outcome), metrics_path)
        saved.append(metrics_path)

        # Make PAM results interpretable: medoid indices are row positions, so
        # replace them with the anonymous student identifiers as well.
        if "medoid_indices" in result.details:
            result.details["medoid_student_ids"] = [
                str(prepared.student_ids.iloc[index])
                for index in result.details["medoid_indices"]
            ]

        figure_path = config.INDIVIDUAL_FIGURES_DIR / f"{result.key}.png"
        plot_clusters.plot_algorithm_result(
            projection=projection,
            result=result,
            metrics=outcome.metrics,
            imputed_values=prepared.imputed_values,
            output_path=figure_path,
            decimals=run_config.metric_decimals,
        )
        saved.append(figure_path)

        LOGGER.info("Saved results for %s", result.name)

    return saved


def save_comparison_outputs(
    outcomes: list[AlgorithmOutcome],
    prepared: PreparedFeatures,
    run_config: config.RunConfig,
) -> list[Path]:
    """Save the consolidated tables, diagnostics and comparison figures."""
    saved: list[Path] = []
    n_students = len(prepared.student_ids)

    comparison = build_comparison_table(
        outcomes, n_observations=n_students, decimals=run_config.metric_decimals
    )
    comparison_path = config.COMPARISON_DIR / "algorithm_comparison.csv"
    save_table(comparison, comparison_path)
    saved.append(comparison_path)

    profiles = build_cluster_profiles(
        outcomes, prepared.imputed_values, config.FEATURE_COLUMNS
    )
    profiles_path = config.COMPARISON_DIR / "cluster_profiles.csv"
    save_table(profiles, profiles_path)
    saved.append(profiles_path)

    diagnostics = build_model_selection_diagnostics(
        prepared.scaled_values, run_config
    )
    diagnostics_path = config.COMPARISON_DIR / "model_selection_diagnostics.csv"
    save_table(diagnostics, diagnostics_path)
    saved.append(diagnostics_path)

    agreement = build_pairwise_agreement(outcomes)
    agreement_path = config.COMPARISON_DIR / "pairwise_agreement.csv"
    save_table(agreement.reset_index(), agreement_path)
    saved.append(agreement_path)

    details = {
        outcome.result.key: {
            "algorithm": outcome.result.name,
            "family": outcome.result.family,
            "notes": outcome.result.notes,
            "parameters_and_diagnostics": outcome.result.details,
        }
        for outcome in outcomes
    }
    details_path = config.COMPARISON_DIR / "algorithm_details.json"
    details_path.write_text(json.dumps(details, indent=2), encoding="utf-8")
    saved.append(details_path)

    saved.append(
        plot_comparison.plot_metric_comparison(
            comparison,
            config.COMPARISON_DIR / "metric_comparison.png",
            decimals=run_config.metric_decimals,
        )
    )
    saved.append(
        plot_comparison.plot_cluster_size_distribution(
            outcomes, config.COMPARISON_DIR / "cluster_size_distribution.png"
        )
    )
    saved.append(
        plot_comparison.plot_pairwise_agreement(
            agreement, config.COMPARISON_DIR / "pairwise_agreement.png"
        )
    )
    saved.append(
        plot_comparison.plot_model_selection_diagnostics(
            diagnostics,
            config.COMPARISON_DIR / "model_selection_diagnostics.png",
            chosen_k=run_config.n_clusters,
        )
    )

    return saved


def save_dataset_figures(
    prepared: PreparedFeatures,
    projection,
) -> list[Path]:
    """Save the three dataset-level visualizations."""
    saved = [
        plot_dataset.plot_feature_distributions(
            prepared.imputed_values,
            config.DATASET_FIGURES_DIR / "feature_distributions.png",
        ),
        plot_dataset.plot_correlation_heatmap(
            prepared.imputed_values,
            config.DATASET_FIGURES_DIR / "correlation_heatmap.png",
        ),
        plot_dataset.plot_pca_overview(
            projection,
            config.DATASET_FIGURES_DIR / "pca_overview.png",
            n_students=len(prepared.student_ids),
        ),
    ]
    return saved


def save_run_metadata(run_config: config.RunConfig, prepared: PreparedFeatures) -> Path:
    """Record the exact configuration and library versions used for the run."""
    import matplotlib
    import scipy
    import seaborn
    import sklearn

    dataset_bytes = config.DATASET_PATH.read_bytes()
    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(config.DATASET_PATH.relative_to(config.PROJECT_ROOT)),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "n_students": int(len(prepared.student_ids)),
        "feature_columns": list(config.FEATURE_COLUMNS),
        "run_config": asdict(run_config),
        "python_version": platform.python_version(),
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
    }
    metadata_path = config.RESULTS_DIR / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata_path


def expected_output_paths(
    outcomes: list[AlgorithmOutcome],
    include_dendrogram: bool = True,
) -> list[Path]:
    """Every file that a successful run must produce."""
    paths = [
        config.DATASET_PATH,
        config.RESULTS_DIR / "run_metadata.json",
        config.COMPARISON_DIR / "algorithm_comparison.csv",
        config.COMPARISON_DIR / "cluster_profiles.csv",
        config.COMPARISON_DIR / "model_selection_diagnostics.csv",
        config.COMPARISON_DIR / "pairwise_agreement.csv",
        config.COMPARISON_DIR / "algorithm_details.json",
        config.COMPARISON_DIR / "metric_comparison.png",
        config.COMPARISON_DIR / "cluster_size_distribution.png",
        config.COMPARISON_DIR / "pairwise_agreement.png",
        config.COMPARISON_DIR / "model_selection_diagnostics.png",
        config.DATASET_FIGURES_DIR / "feature_distributions.png",
        config.DATASET_FIGURES_DIR / "correlation_heatmap.png",
        config.DATASET_FIGURES_DIR / "pca_overview.png",
    ]
    for outcome in outcomes:
        key = outcome.result.key
        paths.extend(
            [
                config.ASSIGNMENTS_DIR / f"{key}.csv",
                config.INDIVIDUAL_METRICS_DIR / f"{key}_metrics.csv",
                config.INDIVIDUAL_FIGURES_DIR / f"{key}.png",
            ]
        )
    if include_dendrogram:
        paths.append(
            config.INDIVIDUAL_FIGURES_DIR / "03_agglomerative_dendrogram.png"
        )
    return paths


def verify_outputs(paths: list[Path]) -> bool:
    """Check that every expected file exists and is not empty."""
    missing = [path for path in paths if not path.exists() or path.stat().st_size == 0]
    if missing:
        LOGGER.error("Verification failed; missing or empty files:")
        for path in missing:
            LOGGER.error("  - %s", path)
        return False

    LOGGER.info("Verification passed: %d output files are present", len(paths))
    return True


def print_summary(comparison: pd.DataFrame) -> None:
    """Print the consolidated comparison in a readable form."""
    columns = [
        "algorithm",
        "family",
        "n_clusters",
        "n_noise",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "execution_time_seconds",
    ]
    formatted = comparison.loc[:, columns].copy()
    for column in ("silhouette", "davies_bouldin", "calinski_harabasz"):
        formatted[column] = formatted[column].map(
            lambda value: "n/a" if pd.isna(value) else f"{value:.3f}"
        )
    formatted["execution_time_seconds"] = formatted["execution_time_seconds"].map(
        lambda value: f"{value:.3f}"
    )
    LOGGER.info("Algorithm comparison:\n%s", formatted.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    """Run the complete experiment and return a process exit code."""
    args = parse_args(argv)
    configure_logging()
    configure_plot_style()

    run_config = build_run_config(args)
    LOGGER.info(
        "Starting run: seed=%d, k=%d", run_config.random_seed, run_config.n_clusters
    )

    config.create_output_directories()
    ensure_dataset(args.regenerate_data)

    frame = load_dataset()
    prepared = prepare_features(frame)
    log_dataset_summary(frame, prepared)

    projection = project_with_pca(prepared.scaled_values, n_components=2)
    LOGGER.info(
        "PCA (visualization only): PC1=%.1f%%, PC2=%.1f%% of variance",
        projection.explained_variance_ratio[0] * 100,
        projection.explained_variance_ratio[1] * 100,
    )

    outcomes = run_algorithms(prepared.scaled_values, run_config)

    save_individual_outputs(outcomes, prepared, projection, run_config)
    plot_clusters.plot_dendrogram(
        prepared.scaled_values,
        n_clusters=run_config.n_clusters,
        output_path=(
            config.INDIVIDUAL_FIGURES_DIR / "03_agglomerative_dendrogram.png"
        ),
    )
    save_comparison_outputs(outcomes, prepared, run_config)
    save_dataset_figures(prepared, projection)
    save_run_metadata(run_config, prepared)

    comparison = pd.read_csv(config.COMPARISON_DIR / "algorithm_comparison.csv")
    print_summary(comparison)

    all_present = verify_outputs(expected_output_paths(outcomes))
    if not all_present:
        return 1

    LOGGER.info("All results written to %s", config.RESULTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
