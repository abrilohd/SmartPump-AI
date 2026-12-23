"""Project-wide configuration: file locations, feature list and algorithm settings.

Everything that controls *what* is clustered and *where* results are written lives
here, so the rest of the code does not need to repeat magic strings or paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (all relative to this file, so the project works from any directory)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "student_engagement.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
ASSIGNMENTS_DIR = RESULTS_DIR / "individual" / "assignments"
INDIVIDUAL_METRICS_DIR = RESULTS_DIR / "individual" / "metrics"
INDIVIDUAL_FIGURES_DIR = RESULTS_DIR / "individual" / "figures"
COMPARISON_DIR = RESULTS_DIR / "comparison"
DATASET_FIGURES_DIR = RESULTS_DIR / "figures"

OUTPUT_DIRECTORIES = (
    DATA_DIR,
    ASSIGNMENTS_DIR,
    INDIVIDUAL_METRICS_DIR,
    INDIVIDUAL_FIGURES_DIR,
    COMPARISON_DIR,
    DATASET_FIGURES_DIR,
)

# --------------------------------------------------------------------------- #
# Dataset schema
# --------------------------------------------------------------------------- #
STUDENT_ID_COLUMN = "student_id"

#: Numeric engagement indicators used for clustering. No label column is used:
#: clustering is unsupervised and the generator's latent profiles are never
#: written to the CSV or passed to any algorithm.
FEATURE_COLUMNS = (
    "attendance_rate",               # % of scheduled classes attended
    "study_hours_per_week",          # self-reported independent study hours
    "assignment_completion_rate",    # % of assignments submitted
    "class_participation",           # 0-10 participation score
    "learning_platform_activity",    # 0-100 weekly LMS activity index
    "quiz_average",                  # average quiz result, 0-100
    "resource_usage",                # 0-100 use of learning resources
    "interaction_frequency",         # 0-10 weekly peer/instructor interactions
)

#: Columns that must never be treated as clustering features.
NON_FEATURE_COLUMNS = (STUDENT_ID_COLUMN, "cluster", "label", "target")


# --------------------------------------------------------------------------- #
# Run configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RunConfig:
    """Parameters shared by the whole experiment.

    The algorithm-specific blocks below are deliberately small and explicit.
    Each value can be overridden on the command line (see ``main.py``).
    """

    random_seed: int = 42

    # Partitional methods, spectral clustering and GMM all use the same k so the
    # comparison is like-for-like. The dataset generator creates four latent
    # engagement patterns; k-selection diagnostics are still reported.
    n_clusters: int = 4

    # Centroid-based
    kmeans_n_init: int = 25
    kmeans_max_iter: int = 300
    kmedoids_max_iter: int = 100

    # Hierarchical
    agglomerative_linkage: str = "ward"
    divisive_max_iter: int = 100

    # Density-based (standardized feature space)
    dbscan_eps: float = 1.2
    dbscan_min_samples: int = 8
    hdbscan_min_cluster_size: int = 20
    hdbscan_min_samples: int = 5

    # Model-based
    gmm_covariance_type: str = "full"
    gmm_n_init: int = 5
    gmm_reg_covar: float = 1e-6

    # Graph-based
    spectral_assign_labels: str = "kmeans"

    # Reporting
    metric_decimals: int = 4


def create_output_directories() -> None:
    """Create every output directory if it does not exist yet."""
    for directory in OUTPUT_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
