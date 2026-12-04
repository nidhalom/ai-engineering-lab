"""FuzzyKMeansClassifier.

Training:
  1. standardise features;
  2. for every class run K-Means on that class's samples -> ``n_prototypes`` centres;
  3. for every prototype estimate one Gaussian width per feature from the samples assigned to it
     (floored by ``min_sigma`` and falling back to the class-wide std for tiny clusters).

Inference: the membership of x to prototype p is a product of 1-D Gaussians,
    mu_p(x) = exp(-0.5 * sum_j ((x_j - c_pj) / (sigma_scale * s_pj))^2),
a class score is the max over its prototypes (fuzzy OR), and probabilities are the class scores
normalised to sum to one (done in log space so far-away points do not underflow to 0/0).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted, validate_data


class FuzzyKMeansClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_prototypes: int = 3, sigma_scale: float = 1.0, min_sigma: float = 0.05, random_state=None):
        self.n_prototypes = n_prototypes
        self.sigma_scale = sigma_scale
        self.min_sigma = min_sigma
        self.random_state = random_state

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        self.classes_ = unique_labels(y)
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        centers, sigmas, owner = [], [], []
        for ci, c in enumerate(self.classes_):
            Zc = Z[y == c]
            k = max(1, min(self.n_prototypes, len(Zc)))
            km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state).fit(Zc)
            class_std = np.maximum(Zc.std(axis=0), self.min_sigma)
            for p in range(k):
                members = Zc[km.labels_ == p]
                s = members.std(axis=0) if len(members) > 1 else class_std
                centers.append(km.cluster_centers_[p])
                sigmas.append(np.maximum(s, self.min_sigma))
                owner.append(ci)
        self.centers_ = np.array(centers)
        self.sigmas_ = np.array(sigmas)
        self.prototype_class_ = np.array(owner)
        return self

    def _log_scores(self, X) -> np.ndarray:
        """Log of the class score (max log-membership over the class's prototypes)."""
        check_is_fitted(self)
        Z = self.scaler_.transform(check_array(X))
        if Z.shape[1] != self.centers_.shape[1]:
            raise ValueError("X has a different number of features than during fit")
        s = self.sigma_scale * self.sigmas_
        # (n_samples, n_prototypes)
        logm = -0.5 * (((Z[:, None, :] - self.centers_[None]) / s[None]) ** 2).sum(axis=2)
        out = np.full((Z.shape[0], len(self.classes_)), -np.inf)
        for ci in range(len(self.classes_)):
            out[:, ci] = logm[:, self.prototype_class_ == ci].max(axis=1)
        return out

    def fuzzy_scores(self, X) -> np.ndarray:
        """Raw class memberships in [0, 1] (the best prototype's Gaussian membership)."""
        return np.exp(self._log_scores(X))

    def predict_proba(self, X) -> np.ndarray:
        ls = self._log_scores(X)
        return np.exp(ls - logsumexp(ls, axis=1, keepdims=True))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self._log_scores(X), axis=1)]
