"""Generate the synthetic student-engagement dataset used in this project.

Why synthetic data?
-------------------
The project studies clustering algorithms, not a specific institution, so a
synthetic dataset lets us control the amount of structure in the data and keep
the experiment reproducible. The data are *not* real students and contain no
personal information beyond an anonymous identifier.

How the data are generated
--------------------------
1. Four latent engagement patterns ("profiles") are defined with different
   mean values for the eight indicators. The profiles vary along two broad
   dimensions: *academic* engagement (attendance, study time, assignment
   completion, quiz results) and *social/participatory* engagement (class
   participation, platform activity, resource use, interactions). This gives
   the data more than one direction of variation: a quiet high achiever and a
   sociable but disorganised student are genuinely different, not just at
   opposite ends of one scale.
2. Within every profile the indicators are positively correlated through a
   shared engagement factor. A student with high attendance also tends to
   submit more assignments and score higher on quizzes, but the correlation is
   moderate, not deterministic.
3. Profile sizes are unequal and the profiles' value ranges overlap. This is
   intentional: the clusters in the final dataset are neither perfectly
   separated nor balanced, which is realistic and makes the comparison between
   algorithms meaningful.
4. A small number of atypical records are created by shifting one or two
   indicators for randomly chosen students (for example a generally disengaged
   student with an unusually high quiz average). These records simulate
   plausible exceptions and give density-based methods something to treat as
   noise.
5. A few platform-activity and resource-usage values are removed to simulate
   missing LMS records. The preprocessing step imputes them with the median.
6. Values are clipped to valid ranges, rounded, shuffled and given anonymous
   identifiers (S001...S600).

The random seed is fixed, so the CSV can be regenerated exactly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running this file directly (``python data/generate_dataset.py``) while
# still importing the project configuration from the project root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import FEATURE_COLUMNS, STUDENT_ID_COLUMN  # noqa: E402

DEFAULT_RANDOM_SEED = 2026
N_STUDENTS = 600

#: Plausible value range for every indicator.
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "attendance_rate": (0.0, 100.0),
    "study_hours_per_week": (0.0, 40.0),
    "assignment_completion_rate": (0.0, 100.0),
    "class_participation": (0.0, 10.0),
    "learning_platform_activity": (0.0, 100.0),
    "quiz_average": (20.0, 100.0),
    "resource_usage": (0.0, 100.0),
    "interaction_frequency": (0.0, 10.0),
}

#: Typical within-profile spread of each indicator, in its original unit.
BASE_STANDARD_DEVIATION: dict[str, float] = {
    "attendance_rate": 9.0,
    "study_hours_per_week": 4.0,
    "assignment_completion_rate": 10.0,
    "class_participation": 1.6,
    "learning_platform_activity": 14.0,
    "quiz_average": 9.0,
    "resource_usage": 14.0,
    "interaction_frequency": 1.6,
}

#: Loading of each indicator on the shared engagement factor (0-1). The
#: implied within-profile correlation between two indicators is close to the
#: product of their loadings.
ENGAGEMENT_FACTOR_LOADINGS: dict[str, float] = {
    "attendance_rate": 0.55,
    "study_hours_per_week": 0.50,
    "assignment_completion_rate": 0.55,
    "class_participation": 0.50,
    "learning_platform_activity": 0.45,
    "quiz_average": 0.55,
    "resource_usage": 0.45,
    "interaction_frequency": 0.50,
}

DECIMALS: dict[str, int] = {
    "attendance_rate": 1,
    "study_hours_per_week": 1,
    "assignment_completion_rate": 1,
    "class_participation": 1,
    "learning_platform_activity": 1,
    "quiz_average": 1,
    "resource_usage": 1,
    "interaction_frequency": 1,
}


@dataclass(frozen=True)
class EngagementProfile:
    """A latent behavioural pattern used to generate part of the dataset."""

    name: str
    size: int
    means: dict[str, float]
    spread_scale: float = 1.0


#: The four latent patterns. Sizes sum to ``N_STUDENTS``.
PROFILES: tuple[EngagementProfile, ...] = (
    EngagementProfile(
        name="highly engaged",
        size=140,
        spread_scale=0.85,
        means={
            "attendance_rate": 90.0,
            "study_hours_per_week": 17.0,
            "assignment_completion_rate": 92.0,
            "class_participation": 7.8,
            "learning_platform_activity": 78.0,
            "quiz_average": 81.0,
            "resource_usage": 74.0,
            "interaction_frequency": 7.8,
        },
    ),
    EngagementProfile(
        name="quiet high achievers",
        size=170,
        spread_scale=0.95,
        means={
            "attendance_rate": 87.0,
            "study_hours_per_week": 15.0,
            "assignment_completion_rate": 90.0,
            "class_participation": 2.8,
            "learning_platform_activity": 55.0,
            "quiz_average": 80.0,
            "resource_usage": 62.0,
            "interaction_frequency": 2.6,
        },
    ),
    EngagementProfile(
        name="socially engaged, low submission",
        size=140,
        spread_scale=1.0,
        means={
            "attendance_rate": 66.0,
            "study_hours_per_week": 5.0,
            "assignment_completion_rate": 48.0,
            "class_participation": 7.5,
            "learning_platform_activity": 72.0,
            "quiz_average": 51.0,
            "resource_usage": 52.0,
            "interaction_frequency": 7.6,
        },
    ),
    EngagementProfile(
        name="disengaged",
        size=150,
        spread_scale=1.05,
        means={
            "attendance_rate": 42.0,
            "study_hours_per_week": 3.0,
            "assignment_completion_rate": 30.0,
            "class_participation": 1.8,
            "learning_platform_activity": 22.0,
            "quiz_average": 38.0,
            "resource_usage": 18.0,
            "interaction_frequency": 1.7,
        },
    ),
)

#: Share of records that are deliberately atypical (perturbed indicators).
ATYPICAL_SHARE = 0.04

#: Share of values removed per indicator to simulate missing records.
MISSING_SHARES: dict[str, float] = {
    "learning_platform_activity": 0.015,
    "resource_usage": 0.015,
}


def _generate_profile_values(
    profile: EngagementProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``profile.size`` correlated observations around a profile mean."""
    n_features = len(FEATURE_COLUMNS)
    loadings = np.array([ENGAGEMENT_FACTOR_LOADINGS[c] for c in FEATURE_COLUMNS])
    standard_deviation = np.array(
        [BASE_STANDARD_DEVIATION[c] * profile.spread_scale for c in FEATURE_COLUMNS]
    )
    means = np.array([profile.means[c] for c in FEATURE_COLUMNS])

    # One shared engagement factor per student plus independent noise gives a
    # simple, interpretable correlation structure inside each profile.
    shared_factor = rng.normal(size=(profile.size, 1))
    independent_noise = rng.normal(size=(profile.size, n_features))
    standardized = shared_factor * loadings + independent_noise * np.sqrt(1.0 - loadings**2)

    return means + standardized * standard_deviation


def _add_atypical_records(
    values: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Perturb a few randomly chosen students in place; return their count."""
    n_atypical = int(round(ATYPICAL_SHARE * len(values)))
    typical_indices = rng.choice(len(values), size=n_atypical, replace=False)
    standard_deviation = np.array([BASE_STANDARD_DEVIATION[c] for c in FEATURE_COLUMNS])

    for row in typical_indices:
        n_changed = int(rng.integers(1, 3))  # one or two indicators
        columns = rng.choice(len(FEATURE_COLUMNS), size=n_changed, replace=False)
        directions = rng.choice([-1.0, 1.0], size=n_changed)
        magnitudes = rng.uniform(1.5, 2.5, size=n_changed) * standard_deviation[columns]
        values[row, columns] += directions * magnitudes

    return n_atypical


def _clip_and_round(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep every indicator inside a plausible range and round it."""
    for column in FEATURE_COLUMNS:
        lower, upper = FEATURE_BOUNDS[column]
        frame[column] = frame[column].clip(lower, upper).round(DECIMALS[column])
    return frame


def _inject_missing_values(frame: pd.DataFrame, rng: np.random.Generator) -> int:
    """Replace a small share of selected values with NaN; return the count."""
    n_missing = 0
    for column, share in MISSING_SHARES.items():
        n_values = int(round(share * len(frame)))
        rows = rng.choice(len(frame), size=n_values, replace=False)
        frame.loc[rows, column] = np.nan
        n_missing += n_values
    return n_missing


def generate_dataset(random_seed: int = DEFAULT_RANDOM_SEED) -> pd.DataFrame:
    """Create the full synthetic dataset as a pandas DataFrame."""
    rng = np.random.default_rng(random_seed)

    blocks = [_generate_profile_values(profile, rng) for profile in PROFILES]
    values = np.vstack(blocks)

    if values.shape != (N_STUDENTS, len(FEATURE_COLUMNS)):
        raise ValueError(
            f"Expected {(N_STUDENTS, len(FEATURE_COLUMNS))} values, got {values.shape}. "
            "Check the profile sizes."
        )

    _add_atypical_records(values, rng)

    frame = pd.DataFrame(values, columns=list(FEATURE_COLUMNS))
    frame = _clip_and_round(frame)
    _inject_missing_values(frame, rng)

    # Shuffle so that profile order cannot be inferred from the row order.
    frame = frame.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    frame.insert(0, STUDENT_ID_COLUMN, [f"S{i:03d}" for i in range(1, len(frame) + 1)])
    return frame


def save_dataset(
    output_path: Path | None = None,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> Path:
    """Generate the dataset, save it as CSV and run basic sanity checks."""
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "student_engagement.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame = generate_dataset(random_seed)
    frame.to_csv(output_path, index=False)

    # Sanity checks: fail loudly rather than silently producing bad data.
    if frame.shape[0] != N_STUDENTS:
        raise AssertionError(f"Expected {N_STUDENTS} students, got {frame.shape[0]}")
    if frame[STUDENT_ID_COLUMN].duplicated().any():
        raise AssertionError("Duplicate student identifiers were generated")
    if (frame[STUDENT_ID_COLUMN] == "").any():
        raise AssertionError("Empty student identifiers were generated")
    for column in FEATURE_COLUMNS:
        lower, upper = FEATURE_BOUNDS[column]
        observed = frame[column].dropna()
        if not observed.between(lower, upper).all():
            raise AssertionError(f"{column} contains values outside [{lower}, {upper}]")

    print(f"Dataset saved to: {output_path}")
    print(f"  shape           : {frame.shape[0]} rows x {frame.shape[1]} columns")
    print(f"  missing values  : {int(frame[list(FEATURE_COLUMNS)].isna().sum().sum())}")
    print(f"  random seed     : {random_seed}")
    return output_path


if __name__ == "__main__":
    save_dataset()
