"""Layer 6: no-arbitrage projection of each issuer's credit curve.

Applied to the *credit* component of the spread (total minus the bond-specific
liquidity premium). Measured finding: projecting the total spread costs ~2 bps
of accuracy, because liquidity premia legitimately break tenor monotonicity
(you cannot short an illiquid bond to arbitrage it). Projecting the credit
curve costs well under 1 bp.

Two economic constraints, applied per issuer:
  (a) term structure: within a seniority tier, a longer tenor has a spread >= a shorter one
  (b) capital structure: a junior tier's spread is >= the senior tier's spread at the same tenor

Method: PAV (isotonic regression, weighted by 1/variance) per tier, going
from most to least senior; each junior tier is then lifted to at least the
interpolated curve of every senior tier above it. A max of non-decreasing
functions is still non-decreasing, so (a) survives the lift.

Constraint (b) applies only where it is implied: at junior tenors >= the senior
tier's shortest tenor. Beyond the longest senior tenor, flat extrapolation is a
valid lower bound, because the senior curve is non-decreasing. Below the shortest
senior tenor the senior curve is unknown and may be lower, so we impose nothing.
Matured bonds (tenor <= 0) are excluded from both the projection and the checks.

Caveat (raised in the write-up): distressed issuers can have genuinely inverted
credit curves. The projection is a switchable policy for an investment-grade
book, not a law of nature.
"""
from __future__ import annotations

import numpy as np

from .isotonic import pav


class ArbitrageProjector:
    def __init__(self, issuer: np.ndarray, seniority: np.ndarray, tenor: np.ndarray):
        # Tenor *order* never changes (every bond ages at the same speed), so the
        # grouping is computed once.
        self.groups: list[list[np.ndarray]] = []
        for i in np.unique(issuer):
            idx = np.flatnonzero(issuer == i)
            if len(idx) < 2:
                continue
            tiers = []
            for s in range(3):
                t_idx = idx[seniority[idx] == s]
                tiers.append(t_idx[np.argsort(tenor[t_idx], kind="stable")])
            self.groups.append(tiers)

    @staticmethod
    def senior_floor(t_junior, t_senior, s_senior) -> np.ndarray:
        """Lower bound implied by a senior curve: interpolated inside, flat to the right,
        and none (-inf) to the left of the senior tier's shortest tenor."""
        floor = np.interp(t_junior, t_senior, s_senior)
        return np.where(t_junior >= t_senior[0], floor, -np.inf)

    def project(self, spread: np.ndarray, weight: np.ndarray, tenor: np.ndarray) -> np.ndarray:
        out = spread.copy()
        for tiers in self.groups:
            seniors: list[np.ndarray] = []
            for idx in tiers:
                idx = idx[tenor[idx] > 0]  # matured bonds do not take part
                if len(idx) == 0:
                    continue
                v = pav(spread[idx], weight[idx])
                for s_idx in seniors:
                    v = np.maximum(v, self.senior_floor(tenor[idx], tenor[s_idx], out[s_idx]))
                out[idx] = v
                seniors.append(idx)
        return out

    def violations(self, spread: np.ndarray, tenor: np.ndarray, tol: float = 1e-9) -> int:
        """Count (a) and (b) violations, using the same definitions as project()."""
        bad = 0
        for tiers in self.groups:
            seniors = []
            for idx in tiers:
                idx = idx[tenor[idx] > 0]
                if len(idx) == 0:
                    continue
                bad += int(np.sum(np.diff(spread[idx]) < -tol))
                for s_idx in seniors:
                    bad += int(np.sum(spread[idx] < self.senior_floor(tenor[idx], tenor[s_idx], spread[s_idx]) - tol))
                seniors.append(idx)
        return bad
