"""Competitor: an off-the-shelf "ML + conformal" pipeline built with MAPIE.

This is what a strong team would ship by default: one gradient-boosted model on
rich point-in-time features, wrapped in MAPIE's split conformal or CQR
(conformalized quantile regression) for intervals.

Features (all from information strictly before the pricing day):
  rating, sector, seniority, tenor, log size,
  bond's last print spread + its age, issuer's last print spread + its age,
  60-day matrix median for the bond's rating/sector/tenor cell

Protocol (identical to the engine's): train on [0, n_train), conformalize on
the calibration burn-in [n_train, eval_start), evaluate on [eval_start, end).
What it lacks, by design, is everything that makes our engine specific: robust
print filtering, the graph, adaptive/weighted/Mondrian conformal, and the no-arb layer.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ..baselines import MatrixPricer

AGE_CAP = 250.0


def _feature_rows(engine):
    """Yield (day, feature matrix for all bonds) with state as of the start of each day."""
    md, t = engine.md, engine.md.trades
    mp = MatrixPricer(engine)
    last_b = np.full(md.n_bonds, np.nan)
    last_b_day = np.full(md.n_bonds, -1e9)
    last_i = np.full(len(md.issuers), np.nan)
    last_i_day = np.full(len(md.issuers), -1e9)
    ok = np.isfinite(engine.trade_spread)
    for d in range(md.n_days):
        r = engine.rating_hist[d, md.bond_issuer]
        T = md.remaining_tenor(d)
        mv = mp.lookup(mp.medians(d), r, md.bond_sector, T)
        iss = md.bond_issuer
        X = np.column_stack([r, md.bond_sector, md.bond_seniority, T, np.log(md.bond_size),
                             last_b, np.minimum(d - last_b_day, AGE_CAP),
                             last_i[iss], np.minimum(d - last_i_day[iss], AGE_CAP), mv])
        yield d, X
        for k in engine.trades_by_day[d]:
            if ok[k]:
                b = t.bond[k]
                last_b[b], last_b_day[b] = engine.trade_spread[k], d
                last_i[iss[b]], last_i_day[iss[b]] = engine.trade_spread[k], d


def run_mapie(engine, res, alpha: float = 0.10, seed: int = 0) -> dict:
    from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor

    md, t = engine.md, engine.md.trades
    ok = np.isfinite(engine.trade_spread)
    eval_days = set(res.universe_days.tolist())
    Xs, ys, days, tidx = [], [], [], []
    uni = {}
    for d, X in _feature_rows(engine):
        for k in engine.trades_by_day[d]:
            if ok[k] and d >= engine.cfg.warmup_days:
                Xs.append(X[t.bond[k]]), ys.append(engine.trade_spread[k]), days.append(d), tidx.append(k)
        if d in eval_days:
            uni[d] = X
    X, y, days, tidx = np.array(Xs), np.array(ys), np.array(days), np.array(tidx)
    tr, cal, te = days < engine.n_train, (days >= engine.n_train) & (days < res.eval_start), days >= res.eval_start
    Xu = np.concatenate([uni[d] for d in res.universe_days])

    out = {}
    params = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                  categorical_features=[1], random_state=seed, early_stopping=False)
    split = SplitConformalRegressor(HistGradientBoostingRegressor(loss="absolute_error", **params),
                                    confidence_level=1 - alpha, prefit=False)
    split.fit(X[tr], y[tr])
    split.conformalize(X[cal], y[cal])
    cqr = ConformalizedQuantileRegressor(HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **params),
                                         confidence_level=1 - alpha, prefit=False)
    cqr.fit(X[tr], y[tr])
    cqr.conformalize(X[cal], y[cal])
    for name, m in [("mapie_split", split), ("mapie_cqr", cqr)]:
        pred, pis = m.predict_interval(X[te])
        upred, _ = m.predict_interval(Xu)
        out[name] = {"trade_idx": tidx[te], "pred": pred, "lo": pis[:, 0, 0], "hi": pis[:, 1, 0],
                     "universe": upred.reshape(len(res.universe_days), md.n_bonds)}
    return out
