"""Layer 4: a gradient-boosted correction for what the linear grid and the graph miss.

The base grid is additive, but real credit curves are not (low-rated curves
are steeper, and the illiquidity premium is non-linear in issue size). A
small monotone-constrained HistGradientBoosting model learns that leftover
structure from *static* features plus information-state features.

Design choices:
  * no trade-derived price features: robustness bounds stay provable, because
    a bad print can only enter fair value through the clipped residual state
  * monotonic_cst=+1 on rating: the correction can never make a downgrade cheaper
  * squared-error loss on targets clipped to +/-150 bps. We started with
    absolute_error, but the invariant test showed sklearn does NOT honour
    monotonic_cst there: that loss re-estimates leaf values with medians after
    each tree is grown, which can break the constraint. Clipping the targets
    gives robustness while keeping the monotonicity guarantee exact.
  * fit by backfitting alternated with the graph state (see engine.fit)
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["rating", "sector", "seniority", "tenor", "log_size", "staleness", "log_n_eff"]


def features(rating, sector, seniority, tenor, size, age, n_eff, age_cap) -> np.ndarray:
    return np.column_stack([
        np.asarray(rating, float), np.asarray(sector, float), np.asarray(seniority, float),
        np.asarray(tenor, float), np.log(np.asarray(size, float)),
        np.minimum(np.asarray(age, float), age_cap), np.log1p(np.asarray(n_eff, float)),
    ])


class ResidualGBM:
    def __init__(self, params: dict):
        self.model = HistGradientBoostingRegressor(
            monotonic_cst=[1, 0, 0, 0, 0, 0, 0], categorical_features=[1], **params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ResidualGBM":
        self.model.fit(X, np.clip(y, -150, 150))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
