"""Layer 1, the matrix-pricing base: spread ~ rating + sector + seniority + tenor + size.

This is what a desk would do by hand ("AA NBFC 5y trades at +X"), fit as a
robust linear model:
  * Huber IRLS, so a few off-market prints cannot drag the grid;
  * rating coefficients projected to be non-decreasing in notch (PAV), so a
    downgrade can never lower the base spread;
  * ratings with no training trades are filled by interpolation or
    extrapolation along the monotone curve, so unseen ratings still price.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .domain import RATINGS, SECTORS
from .isotonic import pav

N_R, N_S = len(RATINGS), len(SECTORS)


def design(rating, sector, seniority, tenor, size) -> np.ndarray:
    """Columns: [rating one-hot (10) | sector one-hot w/o first (7) | unsecured, sub | sqrt(T) | log size]."""
    n = len(rating)
    X = np.zeros((n, N_R + (N_S - 1) + 2 + 2))
    X[np.arange(n), rating] = 1.0
    s = np.asarray(sector)
    m = s > 0
    X[np.flatnonzero(m), N_R + s[m] - 1] = 1.0
    o = N_R + N_S - 1
    X[:, o] = np.asarray(seniority) == 1
    X[:, o + 1] = np.asarray(seniority) == 2
    X[:, o + 2] = np.sqrt(np.maximum(tenor, 0.01))
    X[:, o + 3] = np.log(np.asarray(size, float))
    return X


def _huber_irls(X, y, offset=0.0, iters=40, ridge=1e-6):
    beta = np.linalg.lstsq(X, y - offset, rcond=None)[0]
    for _ in range(iters):
        r = y - offset - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        delta = 1.345 * s
        w = np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-12))
        Xw = X * w[:, None]
        beta_new = np.linalg.solve(X.T @ Xw + ridge * len(y) * np.eye(X.shape[1]), Xw.T @ (y - offset))
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _fill_monotone(coef: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Isotonic projection over observed notches; interpolate/extrapolate the rest."""
    seen = np.flatnonzero(counts > 0)
    out = np.empty_like(coef)
    iso = pav(coef[seen], counts[seen])
    out[:] = np.interp(np.arange(len(coef)), seen, iso)
    if len(seen) >= 2:  # extrapolate the right tail with the last non-negative slope
        slope = max(0.0, (iso[-1] - iso[-2]) / (seen[-1] - seen[-2]))
        right = np.arange(seen[-1] + 1, len(coef))
        out[right] = iso[-1] + slope * (right - seen[-1])
    return out


@dataclass
class BaseSpreadModel:
    beta: np.ndarray
    scale_by_bucket: np.ndarray  # robust residual scale per rating bucket (bps)

    @classmethod
    def fit(cls, rating, sector, seniority, tenor, size, spread_bps, bucket) -> "BaseSpreadModel":
        X = design(rating, sector, seniority, tenor, size)
        y = np.asarray(spread_bps, float)
        beta = _huber_irls(X, y)
        counts = np.bincount(rating, minlength=N_R).astype(float)
        beta[:N_R] = _fill_monotone(beta[:N_R], counts)
        # Refit the non-rating coefficients with the monotone rating grid fixed.
        offset = X[:, :N_R] @ beta[:N_R]
        beta[N_R:] = _huber_irls(X[:, N_R:], y, offset=offset)
        r = y - X @ beta
        scale = np.array([1.4826 * np.median(np.abs(r[bucket == k])) if np.any(bucket == k)
                          else 1.4826 * np.median(np.abs(r)) for k in range(4)])
        return cls(beta, scale)

    def predict(self, rating, sector, seniority, tenor, size) -> np.ndarray:
        return design(rating, sector, seniority, tenor, size) @ self.beta

    def size_term(self, size) -> np.ndarray:
        """Contribution of issue size (the linear part of the liquidity premium)."""
        return self.beta[N_R + N_S - 1 + 3] * np.log(np.asarray(size, float))

    def contributions(self, rating, sector, seniority, tenor, size) -> dict[str, np.ndarray]:
        """Additive attribution of the base spread; the parts sum exactly to predict()."""
        X = design(rating, sector, seniority, tenor, size)
        o = N_R + N_S - 1
        return {
            "rating": X[:, :N_R] @ self.beta[:N_R],
            "sector": X[:, N_R:o] @ self.beta[N_R:o],
            "seniority": X[:, o:o + 2] @ self.beta[o:o + 2],
            "tenor": X[:, o + 2] * self.beta[o + 2],
            "issue_size": X[:, o + 3] * self.beta[o + 3],
        }

    def rating_grid(self) -> np.ndarray:
        return self.beta[:N_R].copy()
