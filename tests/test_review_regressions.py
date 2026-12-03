"""Regression tests for issues found in code review (one test per finding)."""
import copy
import datetime as dt

import numpy as np
import pytest

from yubival.arbitrage import ArbitrageProjector
from yubival.data import read_market, write_market
from yubival.engine import ValuationEngine
from yubival.simulate import SimConfig, simulate
from yubival.valuation import value_bond


def test_weekend_rating_action_rolls_forward_not_dropped(market, tmp_path):
    md, _ = market
    write_market(md, tmp_path)
    sat = md.dates[0] + dt.timedelta(days=(5 - md.dates[0].weekday()) % 7 + 7)  # a Saturday in the window
    assert sat.weekday() == 5
    with open(tmp_path / "ratings.csv", "a") as f:
        f.write(f"{sat.isoformat()},{md.issuers[0]},BBB-\n")
    md2 = read_market(tmp_path)
    monday = md2.dates.index(sat + dt.timedelta(days=2))
    assert (monday, 0, 9) in md2.rating_actions
    assert md2.load_report["rating_actions_rolled_forward"] >= 1


def test_same_day_rating_actions_keep_file_order(market, tmp_path):
    md, _ = market
    write_market(md, tmp_path)
    d = md.dates[10].isoformat()
    with open(tmp_path / "ratings.csv", "a") as f:
        f.write(f"{d},{md.issuers[1]},BBB\n{d},{md.issuers[1]},A\n")  # correction comes last
    eng = ValuationEngine(read_market(tmp_path))
    assert eng.rating_hist[10, 1] == 5  # "A"


def test_unknown_reference_values_are_dropped_and_counted(market, tmp_path):
    md, _ = market
    write_market(md, tmp_path)
    with open(tmp_path / "bonds.csv", "a") as f:
        f.write("XBOND,ISSX,FINANCE,SECURED,2020-01-01,2030-01-01,0.08,1,ACT/365F,100\n")
    with open(tmp_path / "ratings.csv", "a") as f:
        f.write(f"{md.dates[3].isoformat()},{md.issuers[0]},AA(CE)\n")
    md2 = read_market(tmp_path)
    assert md2.load_report["bonds_dropped_bad_reference"] == 1
    assert md2.load_report["rating_rows_dropped"] == 1


def test_matured_bond_does_not_crash_valuation_or_projection(engine):
    b = 0
    spec = engine.md.bonds[b]
    engine.md.bond_maturity_ord[b] = engine.md.date_ord[engine.day] - 1  # matured yesterday
    engine.md.bonds[b] = type(spec)(**{**spec.__dict__, "maturity": engine.md.dates[engine.day] - dt.timedelta(days=1),
                                      "issue_date": spec.issue_date})
    engine._cache = None
    snap = engine.snapshot()
    assert value_bond(engine, b)["status"] == "matured"
    assert engine.projector.violations(snap.credit_pub, snap.tenor) == 0


def test_short_junior_bond_is_not_lifted_to_a_longer_senior_curve():
    issuer, sen = np.array([0, 0]), np.array([0, 2])  # secured 8y, subordinated 1y
    tenor = np.array([8.0, 1.0])
    proj = ArbitrageProjector(issuer, sen, tenor)
    out = proj.project(np.array([150.0, 120.0]), np.ones(2), tenor)
    assert out[1] == 120.0  # no implied constraint below the senior's shortest tenor
    assert proj.violations(out, tenor) == 0


def test_live_prints_move_the_market_factor_at_end_of_day(engine):
    snap = engine.snapshot()
    k = int(np.bincount(snap.bucket).argmax())
    bonds = np.flatnonzero((snap.bucket == k) & (snap.tenor > 0))[:6]
    mkt0 = engine.state.mkt[k]
    for i, b in enumerate(bonds):  # every print 15 bps wide of the mark
        spread = float(snap.raw[b] + 15.0)
        engine.absorb_prints([(f"L{i}", int(b), spread)], market_move=False)
    assert engine.state.mkt[k] == mkt0  # not yet: intraday
    engine.close_day()
    assert engine.state.mkt[k] > mkt0 + 5.0  # same clipped-median rule as the backtest


def test_live_prints_update_adaptive_conformal(engine):
    assert engine.conformal is not None
    n0 = engine.conformal.n_seen.sum()
    b = int(np.flatnonzero(engine.snapshot().tenor > 0)[0])
    engine.ingest_trade("LIVE-ACI", engine.md.bonds[b].bond_id, 99.0)
    assert engine.conformal.n_seen.sum() == n0 + 1


def test_too_short_horizon_fails_fast_with_a_clear_message():
    md, _ = simulate(SimConfig(seed=1, n_issuers=20, n_days=70))
    with pytest.raises(ValueError, match="too short"):
        ValuationEngine(md)


def test_baseline_calibration_follows_alpha(fitted):
    from yubival.baselines import run_baselines
    eng, res = fitted
    w90 = run_baselines(copy.deepcopy(eng), res, alpha=0.10)["matrix"]["half_width"]
    w95 = run_baselines(copy.deepcopy(eng), res, alpha=0.05)["matrix"]["half_width"]
    assert w95 > w90
