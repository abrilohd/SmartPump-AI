"""Dataset loading, validation, missing-value handling and scaling.

All algorithms receive the same prepared matrix, which is essential for a fair
comparison:

1. Load the CSV and check the expected columns.
2. Convert every indicator to a numeric type and report missing values.
3. Impute missing values with the *median* of each indicator (robust to
   outliers; the synthetic dataset only has a few missing LMS values).
4. Standardize each indicator to mean 0 and standard deviation 1. The
   indicators use different units (percentages, hours, 0-10 scores), so
   distance-based algorithms would otherwise be dominated by the largest unit.

The raw (imputed but unscaled) values are kept as well, because cluster
profiles are much easier to interpret in the original units.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import config


@dataclass
class PreparedFeatures:
    """Everything needed to cluster, interpret and visualise the dataset."""

    student_ids: pd.Series
    imputed_values: pd.DataFrame          # original units, missing values filled
    scaled_values: np.ndarray             # standardized matrix used by algorithms
    missing_counts: dict[str, int]        # missing values per indicator, before imputation
    imputer: SimpleImputer
    scaler: StandardScaler

    @property
    def n_missing_imputed(self) -> int:
        return int(sum(self.missing_counts.values()))


@dataclass
class PcaProjection:
    """Two-dimensional PCA coordinates used only for plotting."""

    coordinates: np.ndarray
    explained_variance_ratio: np.ndarray


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    """Read the dataset CSV and validate its structure."""
    if path is None:
        path = config.DATASET_PATH
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run 'python data/generate_dataset.py' first."
        )

    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]

    required = [config.STUDENT_ID_COLUMN, *config.FEATURE_COLUMNS]
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    if frame.empty:
        raise ValueError("Dataset is empty")

    if frame[config.STUDENT_ID_COLUMN].duplicated().any():
        raise ValueError("student_id values must be unique")

    if frame[config.STUDENT_ID_COLUMN].isna().any():
        raise ValueError("student_id values must not be missing")

    # Numeric conversion: 'coerce' turns unexpected text into NaN, which is then
    # handled by the imputer instead of crashing the whole pipeline.
    for column in config.FEATURE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    non_finite = [
        column
        for column in config.FEATURE_COLUMNS
        if np.isinf(frame[column].to_numpy(dtype=float)).any()
    ]
    if non_finite:
        raise ValueError(f"Non-finite values found in: {non_finite}")

    return frame


def check_no_target_leakage(feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS) -> None:
    """Refuse to cluster on identifiers or label columns."""
    leaked = [column for column in feature_columns if column in config.NON_FEATURE_COLUMNS]
    if leaked:
        raise ValueError(f"Non-feature columns passed as clustering features: {leaked}")


def prepare_features(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...] = config.FEATURE_COLUMNS,
) -> PreparedFeatures:
    """Impute missing values, standardize, and return the prepared matrices."""
    check_no_target_leakage(feature_columns)

    raw = frame.loc[:, list(feature_columns)].copy()
    missing_counts = {column: int(raw[column].isna().sum()) for column in feature_columns}

    all_missing = [column for column in feature_columns if raw[column].isna().all()]
    if all_missing:
        raise ValueError(
            f"Cannot impute columns with no observed values: {all_missing}"
        )

    imputer = SimpleImputer(strategy="median")
    imputed_array = imputer.fit_transform(raw)
    imputed = pd.DataFrame(imputed_array, columns=list(feature_columns), index=raw.index)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)

    if not np.isfinite(scaled).all():
        raise ValueError("Standardized feature matrix contains NaN or infinite values")

    return PreparedFeatures(
        student_ids=frame[config.STUDENT_ID_COLUMN].reset_index(drop=True),
        imputed_values=imputed.reset_index(drop=True),
        scaled_values=scaled,
        missing_counts=missing_counts,
        imputer=imputer,
        scaler=scaler,
    )


def project_with_pca(
    scaled_values: np.ndarray,
    n_components: int = 2,
    random_seed: int = 0,
) -> PcaProjection:
    """Project the standardized data to two dimensions for visualization.

    PCA is used *only* to draw the data. Clustering always happens in the full
    standardized feature space, because a two-dimensional projection can hide
    (or artificially create) separation between groups.
    """
    n_components = min(n_components, scaled_values.shape[1], scaled_values.shape[0])
    pca = PCA(n_components=n_components, random_state=random_seed)
    coordinates = pca.fit_transform(scaled_values)

    return PcaProjection(
        coordinates=coordinates,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
