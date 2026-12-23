"""Gaussian Mixture Model clustering (model/distribution-based).

A GMM represents the data as a mixture of multivariate Gaussian components and
fits their means, covariances and mixing weights with the EM algorithm. Each
student receives a probability of belonging to every component; the hard cluster
label is the component with the highest posterior probability.

Unlike K-Means, components may have different shapes and orientations (with a
full covariance matrix) and the model provides a probabilistic membership.
The BIC/AIC values are stored so the number of components can be examined.
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

import config
from algorithms.base import ClusteringResult

ALGORITHM_KEY = "07_gaussian_mixture"
ALGORITHM_NAME = "Gaussian Mixture Model"
FAMILY = "Model-based"


def cluster(X: np.ndarray, run_config: config.RunConfig) -> ClusteringResult:
    """Fit a Gaussian mixture and assign each observation to its top component."""
    model = GaussianMixture(
        n_components=run_config.n_clusters,
        covariance_type=run_config.gmm_covariance_type,
        n_init=run_config.gmm_n_init,
        reg_covar=run_config.gmm_reg_covar,
        random_state=run_config.random_seed,
    )
    labels = model.fit_predict(X)

    posterior = model.predict_proba(X)
    max_posterior = posterior.max(axis=1)

    return ClusteringResult(
        key=ALGORITHM_KEY,
        name=ALGORITHM_NAME,
        family=FAMILY,
        labels=labels,
        details={
            "covariance_type": run_config.gmm_covariance_type,
            "bic": round(float(model.bic(X)), 4),
            "aic": round(float(model.aic(X)), 4),
            "converged": bool(model.converged_),
            "n_iter": int(model.n_iter_),
            "mean_max_posterior": round(float(max_posterior.mean()), 4),
            "n_low_confidence": int(np.sum(max_posterior < 0.60)),
        },
        notes=(
            "Full-covariance mixture fitted with EM; hard labels are the "
            "most probable components."
        ),
    )
