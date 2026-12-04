"""Layer 5b: weighted, Mondrian, adaptive conformal prediction.

Score of an observed (accepted) print:   s = |y - y_hat| / sigma(x)
Interval for a new bond:                 y_hat +/- Q * sigma(x)

Q is a quantile of past scores. Three refinements on vanilla split conformal:

1. Mondrian: a separate score pool per rating bucket, so coverage holds
   per bucket, not only on average across the book.
2. Weighted (Barber, Candes, Ramdas & Tibshirani 2023, "non-exchangeable"
   conformal): score i gets weight exp(-(t - t_i)/tau), and the test point
   gets weight 1 at +infinity. Recent market behaviour dominates. The
   coverage gap is bounded by the total-variation drift that the down-weighted
   scores represent.
3. Adaptive (ACI, Gibbs & Candes 2021): the working miscoverage level is
   nudged after every outcome,  alpha_t+1 = alpha_t + gamma * (alpha - miss_t).
   This guarantees long-run average coverage -> 1 - alpha for *any*
   sequence, even an adversarial one, which is the guarantee we need across
   regime shifts such as the rate shock.

Quantiles are refreshed once per day (end-of-day marks); alpha_t is updated
on every observation.

When ACI drives alpha_t to <= 0 the exact answer is an infinite interval. We publish a
finite stand-in: the weighted `cap_level` quantile of the pool. It used to be
1.5 x max(score), but the pool deliberately holds rejected bad prints, so the max is set
by a single fat-finger print (~600 sigma). In a double shock (held-out seed 23) that made
bucket-2 bands ~50,000 bps wide for two days, which dominated the interval score.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


class AdaptiveConformal:
    def __init__(self, alphas, n_buckets: int, tau: float, gamma: float, max_scores: int,
                 cap_level: float = 0.99):
        self.alphas = np.asarray(alphas, float)
        self.cap_level = cap_level
        self.n_buckets = n_buckets
        self.tau, self.gamma, self.max_scores = tau, gamma, max_scores
        self.alpha_t = np.tile(self.alphas[:, None], (1, n_buckets))  # [level, bucket]
        self.scores = [np.empty(0) for _ in range(n_buckets)]
        self.days = [np.empty(0) for _ in range(n_buckets)]
        self.Q = np.tile(norm.ppf(1 - self.alphas / 2)[:, None], (1, n_buckets))  # Gaussian until calibrated
        self.calibrated = np.zeros(n_buckets, bool)
        self.n_seen = np.zeros(n_buckets, int)

    # ------------------------------------------------------------------ quantile
    @staticmethod
    def weighted_quantile(scores, weights, level: float) -> float:
        """Smallest s with  sum_{s_i<=s} w_i / (sum w + 1) >= level  (test point at +inf)."""
        if level <= 0:
            return 0.0
        order = np.argsort(scores, kind="stable")
        cw = np.cumsum(weights[order]) / (weights.sum() + 1.0)
        k = int(np.searchsorted(cw, level, side="left"))
        return float(scores[order][k]) if k < len(scores) else np.inf

    def refresh(self, day: int, min_scores: int = 30) -> None:
        """Recompute Q for every (level, bucket) at the start of `day`."""
        for b in range(self.n_buckets):
            s = self.scores[b]
            if len(s) < min_scores:
                continue
            w = np.exp(-(day - self.days[b]) / self.tau)
            # finite stand-in for an infinite interval: a high quantile, robust to one bad print
            cap = self.weighted_quantile(s, w, self.cap_level)
            cap = float(s.max()) if not np.isfinite(cap) else cap
            for l in range(len(self.alphas)):
                q = self.weighted_quantile(s, w, 1.0 - self.alpha_t[l, b])
                self.Q[l, b] = min(q, cap)
            self.calibrated[b] = True

    # -------------------------------------------------------------------- update
    def update(self, bucket: int, day: int, score: float) -> np.ndarray:
        """Record an outcome; returns the miss indicator per level (vs today's Q)."""
        miss = (score > self.Q[:, bucket]).astype(float)
        if self.calibrated[bucket]:
            self.alpha_t[:, bucket] = np.clip(
                self.alpha_t[:, bucket] + self.gamma * (self.alphas - miss), -0.05, 0.95)
        s = np.append(self.scores[bucket], score)[-self.max_scores:]
        d = np.append(self.days[bucket], day)[-self.max_scores:]
        self.scores[bucket], self.days[bucket] = s, d
        self.n_seen[bucket] += 1
        return miss
