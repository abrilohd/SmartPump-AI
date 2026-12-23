"""Shared visual styling: palettes, labels and matplotlib defaults."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files; no interactive window is needed

import matplotlib.pyplot as plt  # noqa: E402

#: Readable labels for the technical column names.
FEATURE_LABELS: dict[str, str] = {
    "attendance_rate": "Attendance rate (%)",
    "study_hours_per_week": "Study hours / week",
    "assignment_completion_rate": "Assignment completion (%)",
    "class_participation": "Class participation (0-10)",
    "learning_platform_activity": "Platform activity (0-100)",
    "quiz_average": "Quiz average (%)",
    "resource_usage": "Resource usage (0-100)",
    "interaction_frequency": "Interactions / week (0-10)",
}

#: One colour per algorithm family, reused in the comparison charts.
FAMILY_COLORS: dict[str, str] = {
    "Centroid-based": "#1f77b4",
    "Hierarchical": "#2ca02c",
    "Density-based": "#d62728",
    "Model-based": "#9467bd",
    "Graph-based": "#ff7f0e",
}

#: Distinct colours for clusters 0..7 (tab10).
CLUSTER_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
)

NOISE_COLOR = "#7f7f7f"
FIGURE_DPI = 150


def configure_plot_style() -> None:
    """Apply one consistent style to every figure."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": FIGURE_DPI,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 9,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def cluster_color(label: int) -> str:
    """Colour for a cluster label (noise is grey)."""
    if label == -1:
        return NOISE_COLOR
    return CLUSTER_COLORS[label % len(CLUSTER_COLORS)]


def humanize_feature(feature: str) -> str:
    """Return a readable label for a feature column."""
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def format_metric(value: float, decimals: int = 3) -> str:
    """Format a metric that may be undefined (NaN)."""
    if value is None or value != value:  # NaN-safe check without importing math
        return "n/a"
    return f"{value:.{decimals}f}"
