"""Baselines a desk would actually use, so our numbers are compared against something real.

  matrix      rolling 60-day median spread of comparable prints, falling back
              (rating, sector, tenor bucket) -> (rating, tenor bucket) -> (rating) -> all
  last_trade  the bond's own last print (any age), else the matrix value

Both get vanilla split-conformal intervals: one pooled quantile of absolute
errors on the calibration window, frozen afterwards. That is the textbook
setup that our weighted + Mondrian + adaptive layer improves on.
"""
from __future__ import annotations

import numpy as np

WINDOW = 60
MIN_PRINTS = 3


def _tenor_bucket(T):
    return np.digitize(T, [3.0, 5.0, 8.0])


class MatrixPricer:
    def __init__(self, engine):
        md, t = engine.md, engine.md.trades
        ok = np.isfinite(engine.trade_spread)
        self.day = t.day[ok]
        self.spread = engine.trade_spread[ok]
        r = engine.rating_hist[t.day[ok], md.bond_issuer[t.bond[ok]]]
        tb = _tenor_bucket(engine.trade_tenor[ok])
        sec = md.bond_sector[t.bond[ok]]
        self.keys = [r * 1000 + sec * 10 + tb, r * 10 + tb, r]
        self.bond = t.bond[ok]

    def medians(self, d: int) -> list[dict]:
        lo, hi = np.searchsorted(self.day, [d - WINDOW, d])
        s = self.spread[lo:hi]
        out = []
        for key in self.keys:
            k = key[lo:hi]
            order = np.argsort(k, kind="stable")
            ks, ss = k[order], s[order]
            uniq, start, cnt = np.unique(ks, return_index=True, return_counts=True)
            out.append({int(u): float(np.median(ss[a:a + c])) for u, a, c in zip(uniq, start, cnt) if c >= MIN_PRINTS})
        out.append(float(np.median(s)) if len(s) else 0.0)
        return out

    @staticmethod
    def lookup(med: list[dict], rating, sector, tenor) -> np.ndarray:
        rating, sector = np.atleast_1d(rating), np.atleast_1d(sector)
        tb = _tenor_bucket(np.atleast_1d(tenor))
        keys = [rating * 1000 + sector * 10 + tb, rating * 10 + tb, rating]
        out = np.full(len(rating), med[-1])
        for i in range(len(rating)):
            for level in range(3):
                v = med[level].get(int(keys[level][i]))
                if v is not None:
                    out[i] = v
                    break
        return out


def run_baselines(engine, res, alpha: float = 0.10) -> dict:
    """Spread predictions for every out-of-sample print and every bond on every eval day."""
    md, t = engine.md, engine.md.trades
    mp = MatrixPricer(engine)
    tr = res.trades
    pred_matrix = np.zeros(len(tr["day"]))
    pred_last = np.zeros(len(tr["day"]))
    uni_matrix, uni_last = [], []
    last = np.full(md.n_bonds, np.nan)
    ok = np.isfinite(engine.trade_spread)
    eval_set = set(res.universe_days.tolist())
    row = 0
    for d in range(md.n_days):
        idx = engine.trades_by_day[d]
        need_uni = d in eval_set
        if d >= engine.n_train and (len(idx) or need_uni):
            med = mp.medians(d)
            T = md.remaining_tenor(d)
            r = engine.rating_hist[d, md.bond_issuer]
            if need_uni:
                mv = mp.lookup(med, r, md.bond_sector, T)
                uni_matrix.append(mv)
                uni_last.append(np.where(np.isfinite(last), last, mv))
            for k in idx:
                b = t.bond[k]
                mv = mp.lookup(med, r[b], md.bond_sector[b], T[b])[0]
                pred_matrix[row] = mv
                pred_last[row] = last[b] if np.isfinite(last[b]) else mv
                row += 1
        for k in idx:  # update after pricing (no look-ahead)
            if ok[k]:
                last[t.bond[k]] = engine.trade_spread[k]
    assert row == len(tr["day"])
    out = {}
    # Calibrate on every valid print in the burn-in window (a baseline has no outlier filter).
    calib = (tr["day"] < res.eval_start) & np.isfinite(tr["s_obs"])
    for name, p, u in [("matrix", pred_matrix, uni_matrix), ("last_trade", pred_last, uni_last)]:
        err = np.abs(tr["s_obs"] - p)
        n = int(calib.sum())
        if n == 0:
            raise ValueError("no valid prints in the conformal burn-in window; cannot calibrate baselines")
        k = int(np.ceil((n + 1) * (1 - alpha)))  # split-conformal order statistic
        q = float(np.sort(err[calib])[k - 1]) if k <= n else float(np.inf)
        out[name] = {"pred": p, "half_width": q, "universe": np.array(u)}
    return out
