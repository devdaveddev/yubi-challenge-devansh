"""Layer 5a: a variance model that separates "the market is noisy" from "we lack data".

    var_total = var_aleatoric(bucket)                         <- irreducible print noise
              + kappa^2 / (prior + n_eff)                     <- few or stale comparables
              + rho^2 * min(age, age_cap)                     <- drift since our last own print
              + var_event                                     <- recent credit event (engine)

The first term is aleatoric. The rest are epistemic: they shrink as fresh
information arrives. By construction var_total cannot decrease when a bond's
own info gets older or when peers are removed (n_eff falls). That is what
makes "intervals widen with staleness" a guaranteed property, not a hope.

Parameters are fit by Gaussian maximum likelihood on held-out training
residuals. The conformal layer then fixes the *scale*, so a mis-specified
variance model only costs sharpness, never coverage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .domain import N_BUCKETS


@dataclass
class UncertaintyModel:
    sigma_a: np.ndarray  # per bucket, bps
    kappa: float
    rho: float
    prior: float
    age_cap: float

    def variances(self, bucket, n_eff, age) -> tuple[np.ndarray, np.ndarray]:
        var_a = self.sigma_a[np.asarray(bucket)] ** 2
        var_e = self.kappa ** 2 / (self.prior + np.asarray(n_eff)) + \
            self.rho ** 2 * np.minimum(np.asarray(age, float), self.age_cap)
        return var_a, var_e

    @classmethod
    def provisional(cls, base_scale: np.ndarray, prior: float, age_cap: float) -> "UncertaintyModel":
        """Used only while the model is still being fit (clipping/rejection scale)."""
        return cls(0.5 * base_scale, float(np.mean(base_scale)) * np.sqrt(prior), 1.0, prior, age_cap)

    @classmethod
    def fit(cls, resid, bucket, n_eff, age, prior: float, age_cap: float) -> "UncertaintyModel":
        resid = np.asarray(resid, float)
        mad = 1.4826 * np.median(np.abs(resid)) + 1e-6
        e = np.clip(resid, -5 * mad, 5 * mad)  # Huberise: a few bad prints must not inflate sigma
        a = np.minimum(np.asarray(age, float), age_cap)
        inv = 1.0 / (prior + np.asarray(n_eff, float))
        bucket = np.asarray(bucket)

        def nll(theta):
            sa = np.exp(theta[:N_BUCKETS])
            k, r = np.exp(theta[N_BUCKETS]), np.exp(theta[N_BUCKETS + 1])
            v = sa[bucket] ** 2 + k ** 2 * inv + r ** 2 * a
            return 0.5 * np.mean(np.log(v) + e ** 2 / v)

        x0 = np.log(np.r_[np.full(N_BUCKETS, mad * 0.7), mad, 0.5])
        res = minimize(nll, x0, method="L-BFGS-B", bounds=[(-3, 7)] * (N_BUCKETS + 2))
        th = res.x
        # Buckets with no data fall back to the pooled scale.
        sa = np.exp(th[:N_BUCKETS])
        for k in range(N_BUCKETS):
            if not np.any(bucket == k):
                sa[k] = mad * 0.7
        return cls(sa, float(np.exp(th[N_BUCKETS])), float(np.exp(th[N_BUCKETS + 1])), prior, age_cap)
