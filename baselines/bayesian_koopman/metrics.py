"""Uncertainty-quality metrics: correlation between predicted (Mahalanobis) and
actual (Euclidean) prediction error.
"""
from __future__ import annotations

import numpy as np


def _safe_mahalanobis(mean, cov, true_value, ridge: float = 1e-8) -> float:
    """Mahalanobis distance using a pseudo-inverse with a small ridge for stability."""
    mean = np.asarray(mean, dtype=float)
    true_value = np.asarray(true_value, dtype=float)
    cov = np.asarray(cov, dtype=float)

    diff = true_value - mean
    if cov.ndim == 0:
        cov = np.array([[cov]])
        diff = diff.reshape(1)
    elif cov.ndim == 1:
        cov = np.diag(cov)

    cov_reg = cov + ridge * np.eye(cov.shape[0])
    inv_cov = np.linalg.pinv(cov_reg)
    m2 = float(diff.T @ inv_cov @ diff)
    if m2 < 0 and abs(m2) < 1e-12:  # clip tiny negative due to numerics
        m2 = 0.0
    return np.sqrt(m2)


def _euclidean(mean, true_value) -> float:
    mean = np.asarray(mean, dtype=float)
    true_value = np.asarray(true_value, dtype=float)
    return float(np.linalg.norm(true_value - mean))


def uncertainty_error_correlation(means, covs, true_values, *, on_constant: str = "zero", ridge: float = 1e-8) -> float:
    """Pearson correlation between Mahalanobis (uncertainty-aware) and Euclidean errors.

    Parameters
    ----------
    means, true_values : array-like of shape (n, d)
    covs : array-like of shape (n, d, d), (n, d) diagonal, or (n,) scalar
    on_constant : {'zero', 'nan', 'raise'}
        What to return if either distance vector has zero variance.
    ridge : diagonal jitter added to covariance before inversion.
    """
    n = len(means)
    mahals = np.empty(n, dtype=float)
    eucls = np.empty(n, dtype=float)

    for i in range(n):
        try:
            mahals[i] = _safe_mahalanobis(means[i], covs[i], true_values[i], ridge=ridge)
        except Exception:
            mahals[i] = np.nan
        try:
            eucls[i] = _euclidean(means[i], true_values[i])
        except Exception:
            eucls[i] = np.nan

    mask = np.isfinite(mahals) & np.isfinite(eucls)
    x, y = mahals[mask], eucls[mask]

    if x.size < 2:
        return np.nan

    sx, sy = np.std(x), np.std(y)
    if sx == 0.0 or sy == 0.0:
        if on_constant == "zero":
            return 0.0
        if on_constant == "nan":
            return np.nan
        raise ValueError("Cannot compute correlation: one vector has zero variance.")

    xz = (x - x.mean()) / sx
    yz = (y - y.mean()) / sy
    return float(np.mean(xz * yz))
