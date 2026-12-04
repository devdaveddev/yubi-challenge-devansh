"""Unit tests for the small pure components: curve, PAV, conformal quantile, ACI, monitor, IO."""
import numpy as np
import pytest

from yubival.conformal import AdaptiveConformal
from yubival.curve import CurveSet, fit_ns, ns_yield
from yubival.data import read_market, write_market
from yubival.isotonic import pav
from yubival.monitor import CalibrationMonitor


# ------------------------------------------------------------------ curve
def test_nelson_siegel_recovers_true_curve():
    T = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30.0])
    true = np.array([0.072, -0.008, 0.005, 2.0])
    p = fit_ns(T, ns_yield(true, T))
    assert np.max(np.abs(ns_yield(p, T) - ns_yield(true, T))) < 1e-10


def test_curve_carries_forward_on_missing_quotes():
    T = np.array([1, 2, 5, 10.0])
    good = (T, ns_yield(np.array([0.07, -0.01, 0.0, 2.0]), T))
    cs = CurveSet([good, (np.array([5.0]), np.array([0.07]))])
    assert cs.carried[1] and np.allclose(cs.params[1], cs.params[0])


# ------------------------------------------------------------------ isotonic
def test_pav_monotone_order_preserving_and_nonexpansive():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        y, w = rng.normal(0, 10, n), rng.uniform(0.1, 3, n)
        iso = pav(y, w)
        assert np.all(np.diff(iso) >= -1e-12)
        y2 = y + np.abs(rng.normal(0, 3, n))  # y2 >= y elementwise
        assert np.all(pav(y2, w) >= iso - 1e-9)  # order preserving
        y3 = y + rng.normal(0, 2, n)
        assert np.max(np.abs(pav(y3, w) - iso)) <= np.max(np.abs(y3 - y)) + 1e-9  # sup-norm 1-Lipschitz


# ------------------------------------------------------------------ conformal
def test_weighted_quantile_equals_split_conformal_order_statistic_for_equal_weights():
    rng = np.random.default_rng(1)
    s = rng.exponential(size=199)
    q = AdaptiveConformal.weighted_quantile(s, np.ones_like(s), 0.9)
    k = int(np.ceil((len(s) + 1) * 0.9))
    assert q == np.sort(s)[k - 1]


def test_weighted_quantile_returns_inf_when_level_unreachable():
    assert AdaptiveConformal.weighted_quantile(np.array([1.0, 2.0]), np.ones(2), 0.9) == np.inf


def test_aci_restores_long_run_coverage_after_distribution_shift():
    rng = np.random.default_rng(2)
    ac = AdaptiveConformal([0.1], 1, tau=1e9, gamma=0.01, max_scores=500)  # no recency weighting
    misses = []
    for t in range(6000):
        if t % 20 == 0:
            ac.refresh(t)
        scale = 1.0 if t < 3000 else 2.5  # sudden regime shift
        misses.append(ac.update(0, t, abs(rng.normal()) * scale)[0])
    late = np.mean(misses[4000:])
    assert abs(late - 0.1) < 0.03


def test_infinite_interval_stand_in_ignores_a_single_bad_print():
    """Regression (held-out seed 23): when ACI pushes alpha_t below 0, the finite stand-in
    must come from the bulk of the pool, not from one fat-finger score."""
    rng = np.random.default_rng(4)
    ac = AdaptiveConformal([0.1], 1, tau=1e9, gamma=0.5, max_scores=5000)
    for s in np.abs(rng.normal(size=999)):
        ac.update(0, 0, s)
    ac.update(0, 0, 600.0)  # one fat-finger print
    ac.refresh(1)
    for _ in range(5):  # a burst of misses drives alpha_t below zero
        ac.update(0, 1, 50.0)
    assert ac.alpha_t[0, 0] <= 0
    ac.refresh(2)
    assert np.isfinite(ac.Q[0, 0]) and ac.Q[0, 0] < 10 < 600


# ------------------------------------------------------------------ monitor
def test_monitor_alarms_only_on_significant_undercoverage():
    m = CalibrationMonitor(target=0.9, window=300)
    rng = np.random.default_rng(3)
    for t in range(600):
        m.feed(t, rng.random() < 0.9)
    assert not m.alarm_days
    for t in range(600, 900):
        m.feed(t, rng.random() < 0.7)
    assert m.alarm_days


# ------------------------------------------------------------------ IO
def test_csv_round_trip_and_bad_rows_dropped(market, tmp_path):
    md, _ = market
    write_market(md, tmp_path)
    with open(tmp_path / "trades.csv", "a") as f:
        f.write("TX1,2023-01-02,UNKNOWN_BOND,100.0,5\n")  # must be dropped, not crash
        f.write(f"TX2,1999-01-01,{md.bonds[0].bond_id},100.0,5\n")  # non-business date
    md2 = read_market(tmp_path)
    assert md2.n_bonds == md.n_bonds and len(md2.trades) == len(md.trades)
    assert np.allclose(md2.trades.clean_price, md.trades.clean_price, atol=1e-4)


def test_missing_initial_rating_is_an_error(market, tmp_path):
    md, _ = market
    write_market(md, tmp_path)
    lines = (tmp_path / "ratings.csv").read_text().splitlines()
    (tmp_path / "ratings.csv").write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    with pytest.raises(ValueError):
        read_market(tmp_path)


# ------------------------------------------------------------------ graph
def _dense_reference(iss, sec, sen, T, r, top_k=12):
    """The original O(n^2) edge rule over ALL bonds, written independently."""
    dT = np.abs(T[:, None] - T[None, :])
    same_iss = iss[:, None] == iss[None, :]
    dR = np.abs(r[:, None] - r[None, :])
    w_iss = np.where(same_iss, np.exp(-dT / 5.0) * np.where(sen[:, None] == sen[None, :], 1.0, 0.6), 0.0)
    peer = (~same_iss) & (sec[:, None] == sec[None, :]) & (dR <= 1)
    w_peer = np.where(peer, 0.25 * np.exp(-dR) * np.exp(-dT / 4.0), 0.0)
    kth = -np.partition(-w_peer, top_k - 1, axis=1)[:, top_k - 1:top_k]
    w_peer = np.where(w_peer >= np.maximum(kth, 1e-12), w_peer, 0.0)
    W = w_iss + w_peer
    np.fill_diagonal(W, 0.0)
    return W


def test_sector_blocked_graph_equals_dense_reference():
    from yubival.graph import ComparableGraph
    rng = np.random.default_rng(5)
    n = 400
    iss = np.sort(rng.integers(0, 130, n))
    sec = rng.integers(0, 8, 130)[iss]
    sen, T, r = rng.integers(0, 3, n), rng.uniform(1, 15, n), rng.integers(0, 10, 130)[iss]
    G = ComparableGraph(iss, sec, sen, T, r)
    assert np.allclose(G.W.toarray(), _dense_reference(iss, sec, sen, T, r), atol=0, rtol=1e-15)
    # a rating action rebuilds one sector block and still matches a fresh dense build
    r2 = r.copy()
    r2[iss == iss[0]] = np.minimum(r2[iss == iss[0]] + 1, 9)
    G.update_sector(sec[0], r2)
    assert np.allclose(G.W.toarray(), _dense_reference(iss, sec, sen, T, r2), atol=0, rtol=1e-15)
