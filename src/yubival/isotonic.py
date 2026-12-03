"""Pool-Adjacent-Violators: weighted isotonic (non-decreasing) regression.

Used twice: to keep rating spreads monotone (worse rating => wider spread) and
to remove term-structure arbitrage inside an issuer's credit curve.

Two properties we rely on (both classical):
  * order-preserving: y <= y' elementwise  =>  iso(y) <= iso(y')
  * sup-norm non-expansive: |iso(y) - iso(y')|_inf <= |y - y'|_inf
The first keeps a downgrade from lowering any spread after projection; the
second keeps the "one bad print moves fair value by at most X bps" bound
valid after projection.
"""
from __future__ import annotations

import numpy as np


def pav(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    y = np.asarray(y, float)
    n = len(y)
    if n <= 1:
        return y.copy()
    w = np.ones(n) if w is None else np.asarray(w, float)
    # Stack of blocks: (mean, weight, length)
    means, weights, lengths = [], [], []
    for yi, wi in zip(y, w):
        means.append(yi), weights.append(wi), lengths.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            m2, w2, l2 = means.pop(), weights.pop(), lengths.pop()
            m1, w1, l1 = means.pop(), weights.pop(), lengths.pop()
            wt = w1 + w2
            means.append((m1 * w1 + m2 * w2) / wt), weights.append(wt), lengths.append(l1 + l2)
    return np.repeat(means, lengths)
