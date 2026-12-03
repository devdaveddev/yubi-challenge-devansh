"""Walk-forward backtest: replay every day exactly as production would see it.

For each day:
  * the engine publishes marks for every bond from information strictly before today
  * then today's prints arrive and are scored against those marks
  * then the state, the market factor and the conformal layer are updated

Nothing here peeks at the truth. Truth is only joined later, in evaluate.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .engine import ValuationEngine

UNIVERSE_FIELDS = ["spread", "raw", "base", "gbm", "mkt", "signal", "event", "sigma", "var_a", "var_e",
                   "age", "n_eff", "neighbour_support", "gsec", "credit", "liquidity"]


@dataclass
class BacktestResult:
    eval_start: int
    n_train: int
    alphas: np.ndarray
    main_level: int
    # one row per print on days >= n_train
    trades: dict = field(default_factory=dict)
    # [n_eval_days, n_bonds] per field, days >= eval_start
    universe: dict = field(default_factory=dict)
    universe_days: np.ndarray = None
    universe_Q: np.ndarray = None  # [n_eval_days, n_bonds] conformal multiplier at main alpha
    arb_violations_raw: int = 0
    arb_violations_published: int = 0
    alpha_path: list = field(default_factory=list)  # (day, alpha_t[main, bucket...])


def run_backtest(engine: ValuationEngine, verbose: bool = True) -> BacktestResult:
    md, cfg = engine.md, engine.cfg
    engine.reset(conformal=True)
    conf = engine.conformal
    main = int(np.argmin(np.abs(np.asarray(cfg.alpha_grid) - cfg.alpha)))
    res = BacktestResult(engine.eval_start, engine.n_train, np.asarray(cfg.alpha_grid), main)
    rows: dict[str, list] = {k: [] for k in ["trade_idx", "day", "bond", "status", "s_obs", "spread", "raw", "base",
                                             "gbm", "mkt", "signal", "event", "sigma", "var_a", "var_e", "bucket",
                                             "age", "n_eff", "Q", "clipped"]}
    uni: dict[str, list] = {k: [] for k in UNIVERSE_FIELDS}
    uni_days, uni_Q = [], []

    for d in range(md.n_days):
        engine.advance_to(d)
        if d >= engine.n_train:
            conf.refresh(d)
        snap = engine.snapshot()
        if d >= engine.eval_start:
            for k in UNIVERSE_FIELDS:
                uni[k].append(getattr(snap, k).copy())
            uni_days.append(d)
            uni_Q.append(conf.Q[main, snap.bucket].copy())
            res.arb_violations_raw += engine.projector.violations(snap.credit, snap.tenor)
            res.arb_violations_published += engine.projector.violations(snap.credit_pub, snap.tenor)
            res.alpha_path.append((d, conf.alpha_t[main].copy()))
        idx = engine.trades_by_day[d]
        if len(idx) == 0:
            continue
        status = engine.absorb_prints(engine.day_items(d))
        if d < engine.n_train:
            continue
        clipped = engine.last_clipped
        for k, st, cl in zip(idx, status, clipped):
            b = int(md.trades.bond[k])
            s_obs = float(engine.trade_spread[k])
            rows["trade_idx"].append(k), rows["day"].append(d), rows["bond"].append(b)
            rows["status"].append(st), rows["s_obs"].append(s_obs), rows["clipped"].append(cl)
            for f in ["spread", "raw", "base", "gbm", "mkt", "signal", "event", "sigma", "var_a", "var_e",
                      "age", "n_eff"]:
                rows[f].append(getattr(snap, f)[b])
            rows["bucket"].append(snap.bucket[b])
            rows["Q"].append(conf.Q[:, snap.bucket[b]].copy())
            # (conformal is updated inside engine.absorb_prints: identical in backtest and live)
    res.trades = {k: np.array(v) for k, v in rows.items()}
    res.universe = {k: np.array(v) for k, v in uni.items()}
    res.universe_days = np.array(uni_days)
    res.universe_Q = np.array(uni_Q)
    if verbose:
        print(f"  backtest: {len(res.trades['day'])} out-of-sample prints, "
              f"{len(uni_days)} evaluation days x {md.n_bonds} bonds")
    return res
