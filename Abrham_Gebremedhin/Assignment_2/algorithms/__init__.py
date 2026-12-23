"""Algorithm registry.

The modules are imported once here so ``main.py`` (and any other caller) has a
single, ordered source of truth for the eight required algorithms.
"""

from algorithms.centroid_based import kmeans, kmedoids
from algorithms.density_based import dbscan, hdbscan
from algorithms.graph_based import spectral
from algorithms.hierarchical import agglomerative, divisive
from algorithms.model_based import gaussian_mixture

#: Execution order matches the original assignment (01 ... 08).
ALGORITHM_MODULES = (
    kmeans,
    kmedoids,
    agglomerative,
    divisive,
    dbscan,
    hdbscan,
    gaussian_mixture,
    spectral,
)

__all__ = ["ALGORITHM_MODULES"]
