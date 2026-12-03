"""Shared fixtures: one small synthetic market, fitted and backtested once per session (~10 s)."""
from __future__ import annotations

import copy

import pytest

from yubival.backtest import run_backtest
from yubival.engine import ValuationEngine
from yubival.simulate import SimConfig, simulate

SMALL = SimConfig(seed=3, n_issuers=60, n_days=300)


@pytest.fixture(scope="session")
def market():
    return simulate(SMALL)  # (MarketData, truth)


@pytest.fixture(scope="session")
def fitted(market):
    md, _ = market
    eng = ValuationEngine(md)
    eng.fit(verbose=False)
    res = run_backtest(eng, verbose=False)
    return eng, res


@pytest.fixture()
def engine(fitted):
    """A private, mutable copy of the fitted engine (sitting on the last day)."""
    return copy.deepcopy(fitted[0])
