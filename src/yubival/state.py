"""Layer 0 + 2: what the engine has learned from trades so far, and the robust update rule.

Per bond:
  m          own residual estimate (bps): what its own accepted prints said,
             net of base, ML correction, market factor and events
  own_count  decayed count of its accepted prints (its Kalman-style "confidence")
  last_day   day of its last accepted print (NO_INFO if it has never traded)
Per rating bucket:
  mkt        market factor (bps): moves all bonds in the bucket together

Robust update of one accepted print (the influence bound lives here):

    innovation = clip(u_obs - anchor, -c, +c)   anchor = pre-trade fair residual,
                                                c = k_clip * sigma_bond
    m <- (1 - eta) * m + eta * (anchor + innovation),   eta = 1 / (1 + decayed own_count) <= 1

Compared with an honest print at the same moment, a manipulated print can
move m by at most eta * 2c <= 2c. Fair values are convex combinations of the
m's (graph weights sum to <= 1), and the no-arbitrage projection is sup-norm
non-expansive, so no fair value anywhere moves by more than
2c + 2 * mkt_eta * mkt_clip. Prints further than k_reject sigma from fair
value are rejected outright and change nothing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NO_INFO = -(10 ** 9)


@dataclass
class ResidualState:
    m: np.ndarray
    own_count: np.ndarray
    last_day: np.ndarray
    mkt: np.ndarray

    @classmethod
    def empty(cls, n_bonds: int, n_buckets: int) -> "ResidualState":
        return cls(np.zeros(n_bonds), np.zeros(n_bonds), np.full(n_bonds, NO_INFO, dtype=np.int64),
                   np.zeros(n_buckets))

    def copy(self) -> "ResidualState":
        return ResidualState(self.m.copy(), self.own_count.copy(), self.last_day.copy(), self.mkt.copy())

    @property
    def has_info(self) -> np.ndarray:
        return self.last_day > NO_INFO

    def age(self, day: int) -> np.ndarray:
        """Days since each bond's last accepted print (inf if never traded)."""
        return np.where(self.has_info, day - self.last_day, np.inf).astype(float)

    def own_weight(self, day: int, strength: float, tau: float) -> np.ndarray:
        return np.where(self.has_info, strength * np.exp(-self.age(day) / tau), 0.0)

    def neighbour_recency(self, day: int, tau: float) -> np.ndarray:
        return np.where(self.has_info, np.exp(-self.age(day) / tau), 0.0)

    def absorb(self, b: int, day: int, u_obs: float, anchor: float, clip: float, tau_self: float) -> float:
        """Robustly fold one accepted print into bond b's state. Returns eta used."""
        target = anchor + float(np.clip(u_obs - anchor, -clip, clip))
        if self.last_day[b] > NO_INFO:
            decayed = self.own_count[b] * np.exp(-(day - self.last_day[b]) / tau_self)
            eta = 1.0 / (1.0 + decayed)
            self.m[b] = (1 - eta) * self.m[b] + eta * target
            self.own_count[b] = decayed + 1.0
        else:
            eta = 1.0
            self.m[b] = target
            self.own_count[b] = 1.0
        self.last_day[b] = day
        return eta
