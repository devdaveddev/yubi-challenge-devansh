"""Nelson-Siegel G-sec curve, fit daily from benchmark quotes.

For a fixed decay tau the NS model is linear in (b0, b1, b2), so we solve a
least-squares problem on a fixed tau grid and keep the best fit. That makes
the fit deterministic and free of local-minimum problems (a full nonlinear fit
over tau can jump between minima from one day to the next).
"""
from __future__ import annotations

import numpy as np

TAU_GRID = np.round(np.arange(0.5, 6.0001, 0.25), 4)


def ns_basis(T: np.ndarray, tau: float) -> np.ndarray:
    T = np.maximum(np.asarray(T, dtype=float), 1e-6)
    x = T / tau
    e = np.exp(-x)
    f1 = (1.0 - e) / x
    return np.stack([np.ones_like(T), f1, f1 - e], axis=-1)


def ns_yield(params: np.ndarray, T: np.ndarray) -> np.ndarray:
    b0, b1, b2, tau = params
    return ns_basis(T, tau) @ np.array([b0, b1, b2])


def ns_yield_rows(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Row-wise NS yield: row k uses parameters P[k] at tenor T[k]."""
    T = np.maximum(np.asarray(T, float), 1e-6)
    x = T / P[:, 3]
    e = np.exp(-x)
    f1 = (1.0 - e) / x
    return P[:, 0] + P[:, 1] * f1 + P[:, 2] * (f1 - e)


def fit_ns(tenors: np.ndarray, yields: np.ndarray) -> np.ndarray:
    tenors = np.asarray(tenors, float)
    yields = np.asarray(yields, float)
    ok = np.isfinite(tenors) & np.isfinite(yields) & (tenors > 0)
    tenors, yields = tenors[ok], yields[ok]
    if len(tenors) < 4:
        raise ValueError("need at least 4 valid quotes to fit a Nelson-Siegel curve")
    best, best_sse = None, np.inf
    for tau in TAU_GRID:
        X = ns_basis(tenors, tau)
        beta, *_ = np.linalg.lstsq(X, yields, rcond=None)
        sse = float(np.sum((X @ beta - yields) ** 2))
        if sse < best_sse - 1e-18:
            best, best_sse = np.array([*beta, tau]), sse
    return best


class CurveSet:
    """One NS parameter vector per business day. Days with too few quotes
    carry the previous day's curve forward (stale-but-valid beats missing)."""

    def __init__(self, quotes_by_day: list[tuple[np.ndarray, np.ndarray]]):
        params = np.full((len(quotes_by_day), 4), np.nan)
        self.carried = np.zeros(len(quotes_by_day), dtype=bool)
        for d, (ten, yl) in enumerate(quotes_by_day):
            try:
                params[d] = fit_ns(ten, yl)
            except ValueError:
                if d == 0:
                    raise
                params[d] = params[d - 1]
                self.carried[d] = True
        self.params = params

    def __call__(self, day: int, T) -> np.ndarray:
        return ns_yield(self.params[day], np.asarray(T, float))
