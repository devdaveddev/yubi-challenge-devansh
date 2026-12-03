"""System invariants promised in SUBMISSION.md. Each test names the invariant it proves."""
import copy

import numpy as np
import pytest

from yubival.backtest import run_backtest
from yubival.base_model import design
from yubival.engine import ValuationEngine
from yubival.residual_model import features
from yubival.valuation import value_bond
from yubival.voi import value_of_information


# ---------------------------------------------------------------- 1. calibration
def test_out_of_sample_coverage_near_target(market, fitted):
    _, truth = market
    eng, res = fitted
    T = res.trades
    genuine = (truth["trade_flag"][T["trade_idx"]] == 0) & np.isfinite(T["s_obs"])
    ev = (T["day"] >= res.eval_start) & genuine
    covered = np.abs(T["s_obs"] - T["spread"]) / T["sigma"] <= T["Q"][:, res.main_level]
    assert ev.sum() > 1000
    assert 0.86 <= covered[ev].mean() <= 0.94
    # the whole calibration curve, not just the headline level
    for l, a in enumerate(res.alphas):
        emp = (np.abs(T["s_obs"] - T["spread"]) / T["sigma"] <= T["Q"][:, l])[ev].mean()
        assert abs(emp - (1 - a)) < 0.05


# ---------------------------------------------------------------- 2. no arbitrage
def test_zero_published_credit_curve_arbitrage(fitted):
    _, res = fitted
    assert res.arb_violations_raw > 0  # the projection had real work to do
    assert res.arb_violations_published == 0


def test_projection_removes_arbitrage_from_arbitrary_input(engine):
    rng = np.random.default_rng(0)
    T = engine.md.remaining_tenor(engine.day)
    for _ in range(20):
        x = rng.normal(150, 80, engine.md.n_bonds)
        y = engine.projector.project(x, rng.uniform(0.1, 2, len(x)), T)
        assert engine.projector.violations(y, T) == 0


# ---------------------------------------------------------------- 3. uncertainty monotonicity
def test_interval_never_narrows_as_a_bond_gets_staler(engine):
    snap = engine.snapshot()
    for b in np.flatnonzero(np.isfinite(snap.age))[:25]:
        widths = []
        for age in [0, 3, 10, 30, 90, 200, 400, 2000]:
            engine.state.last_day[b] = engine.day - age
            engine._cache = None
            widths.append(engine.snapshot().sigma[b])
        assert np.all(np.diff(widths) >= -1e-12), widths


def test_epistemic_uncertainty_rises_when_comparables_disappear(engine):
    snap = engine.snapshot()
    bonds = [b for b in range(engine.md.n_bonds) if snap.neighbour_support[b] > 0.05][:20]
    assert bonds
    W = engine.W.tolil()
    for b in bonds:
        W[b, :] = 0
    engine.W = W.tocsr()
    engine._cache = None
    after = engine.snapshot()
    assert np.all(after.var_e[bonds] > snap.var_e[bonds])
    assert np.allclose(after.var_a[bonds], snap.var_a[bonds])  # aleatoric part untouched


# ---------------------------------------------------------------- 4. robustness: single-print influence bound
@pytest.mark.parametrize("shock_sigmas", [3.0, 4.5, 50.0])
def test_one_bad_print_moves_any_fair_value_by_at_most_the_bound(engine, shock_sigmas):
    snap = engine.snapshot()
    rng = np.random.default_rng(int(shock_sigmas))
    bound = engine.influence_bound(snap)
    for b in rng.choice(engine.md.n_bonds, 8, replace=False):
        k = snap.bucket[b]
        others = [j for j in np.flatnonzero(snap.bucket == k) if j != b][:2]
        honest = [(f"o{j}", int(j), float(snap.raw[j])) for j in others]

        def mark(spread_b, tag):
            e = copy.deepcopy(engine)
            st = e.absorb_prints(honest + [(f"x{tag}{b}", int(b), spread_b)])
            return e.snapshot().spread, st[-1]

        clean, _ = mark(float(snap.raw[b]), "c")
        bad, status = mark(float(snap.raw[b] + shock_sigmas * snap.sigma[b]), "b")
        assert np.max(np.abs(bad - clean)) <= bound[b] + 1e-9
        if shock_sigmas > engine.cfg.k_reject:
            assert status == 1  # rejected outright


def test_unsolvable_and_duplicate_prints_change_nothing(engine):
    b = 0
    before = copy.deepcopy(engine.state)
    assert engine.ingest_trade("Z1", engine.md.bonds[b].bond_id, 1e-9) == "unsolvable_price"
    assert engine.ingest_trade(engine.md.trades.trade_id[-1], engine.md.bonds[b].bond_id, 100.0) == "duplicate"
    for f in ["m", "own_count", "last_day", "mkt"]:
        assert np.array_equal(getattr(before, f), getattr(engine.state, f))


def test_trade_is_idempotent_on_replay(engine):
    bid = engine.md.bonds[5].bond_id
    engine.ingest_trade("REPLAY-1", bid, 99.5)
    s1 = copy.deepcopy(engine.state)
    assert engine.ingest_trade("REPLAY-1", bid, 99.5) == "duplicate"
    assert np.array_equal(s1.m, engine.state.m)


# ---------------------------------------------------------------- 5. credit events
def test_downgrade_never_raises_a_price_and_widens_issuer_intervals(fitted):
    eng0, _ = fitted
    md = eng0.md
    tested = 0
    for i in range(len(md.issuers)):
        own = np.flatnonzero(md.bond_issuer == i)
        if eng0.rating[i] >= 9 or len(own) == 0:
            continue
        e = copy.deepcopy(eng0)
        before = e.snapshot()
        linked = np.unique(np.r_[own, e.W[:, own].nonzero()[0]])
        e.apply_rating_action(i, int(e.rating[i]) + 1)
        after = e.snapshot()
        assert np.all(after.spread[linked] >= before.spread[linked] - 1e-9)  # yield up => price down
        L = int(np.argmin(np.abs(np.asarray(e.cfg.alpha_grid) - e.cfg.alpha)))
        hw_before = e.conformal.Q[L, before.bucket[own]] * before.sigma[own]
        hw_after = e.conformal.Q[L, after.bucket[own]] * after.sigma[own]
        assert np.all(hw_after >= hw_before - 1e-9)  # published 90% half-width never shrinks
        tested += 1
        if tested >= 15:
            break
    assert tested >= 10


def test_matrix_and_ml_layers_are_monotone_in_rating(engine):
    rng = np.random.default_rng(4)
    n = 200
    sec, sen = rng.integers(0, 8, n), rng.integers(0, 3, n)
    T, size = rng.uniform(0.5, 15, n), np.exp(rng.uniform(3, 8, n))
    age, neff = rng.uniform(0, 300, n), rng.uniform(0, 5, n)
    prev_b = prev_g = None
    for r in range(10):
        rr = np.full(n, r)
        b = design(rr, sec, sen, T, size) @ engine.base.beta
        g = engine.gbm.predict(features(rr, sec, sen, T, size, age, neff, engine.cfg.age_cap))
        if prev_b is not None:
            assert np.all(b >= prev_b - 1e-9) and np.all(g >= prev_g - 1e-9)
        prev_b, prev_g = b, g


# ---------------------------------------------------------------- 6. explainability
def test_attribution_sums_exactly_to_published_yield(engine):
    s = engine.snapshot()
    md = engine.md
    parts = engine.base.contributions(s.rating, md.bond_sector, md.bond_seniority, s.tenor, md.bond_size)
    assert np.allclose(sum(parts.values()), s.base, atol=1e-9)
    assert np.allclose(s.base + s.gbm + s.mkt + s.signal + s.event, s.raw, atol=1e-9)
    for b in range(0, md.n_bonds, 7):
        v = value_bond(engine, b)
        assert abs(v["attribution_total_yield_pct"] - v["fair_yield_pct"]) < 1e-3
        lo, hi = v["price_interval"]
        assert lo <= v["fair_clean_price"] <= hi
        assert v["confidence"] in {"High", "Medium", "Low"} and v["reason"]


def test_value_of_information_is_ranked_and_nonnegative(engine):
    v = value_of_information(engine, top=10)
    scores = [x["score"] for x in v]
    assert all(s >= 0 for s in scores) and scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------- 7. operational
def test_clock_cannot_go_backwards(engine):
    with pytest.raises(ValueError):
        engine.advance_to(engine.day - 1)


def test_fit_and_backtest_are_bitwise_deterministic(market, fitted):
    md, _ = market
    _, res1 = fitted
    e2 = ValuationEngine(md)
    e2.fit(verbose=False)
    res2 = run_backtest(e2, verbose=False)
    for k in ["spread", "sigma", "Q", "status"]:
        assert np.array_equal(res1.trades[k], res2.trades[k]), k
    assert np.array_equal(res1.universe["spread"], res2.universe["spread"])


def test_confidence_badge_is_informative(market, fitted):
    """High-confidence marks must be measurably more accurate than Low ones (vs ground truth)."""
    _, truth = market
    _, res = fitted
    from yubival.valuation import confidence_label
    U = res.universe
    err = np.abs(U["spread"] - truth["true_spread_bps"][res.universe_days])
    badge = np.vectorize(confidence_label)(np.sqrt(U["var_e"]))
    mae = [err[badge == lab].mean() for lab in ["High", "Medium", "Low"] if (badge == lab).any()]
    assert len(mae) >= 2 and np.all(np.diff(mae) > 0)  # strictly better accuracy at higher confidence
