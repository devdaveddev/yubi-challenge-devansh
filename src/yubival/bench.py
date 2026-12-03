"""Latency and throughput micro-benchmarks (wall clock, single process)."""
from __future__ import annotations

import copy
import time

import numpy as np

from .conventions import yield_from_clean
from .valuation import value_bond


def _pct(xs_us: list[float]) -> str:
    a = np.array(xs_us)
    return f"p50 {np.percentile(a, 50):.0f} µs · p95 {np.percentile(a, 95):.0f} µs · p99 {np.percentile(a, 99):.0f} µs"


def run_bench(engine, n: int = 400, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    md = engine.md
    out = {}
    live = np.flatnonzero(md.remaining_tenor(engine.day) > 0)  # matured bonds have no price

    # 1) full-universe repricing (every layer incl. GBM + projection), cold cache
    times = []
    for _ in range(30):
        engine._cache = None
        t0 = time.perf_counter()
        engine.snapshot()
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    out["universe_reprice"] = f"{med * 1e3:.2f} ms median for {md.n_bonds} bonds ({md.n_bonds / med:,.0f} bonds/s)"

    # 2) single-bond explainable valuation (cached universe snapshot)
    engine.snapshot()
    lat = []
    for b in rng.choice(live, n):
        t0 = time.perf_counter()
        value_bond(engine, int(b))
        lat.append((time.perf_counter() - t0) * 1e6)
    out["single_bond_valuation"] = _pct(lat)

    # 3) price -> yield solve
    lat = []
    d = md.dates[engine.day]
    for b in rng.choice(live, n):
        t0 = time.perf_counter()
        yield_from_clean(md.bonds[b], d, 100.0)
        lat.append((time.perf_counter() - t0) * 1e6)
    out["price_to_yield_solve"] = _pct(lat)

    # 4) live trade ingest + re-mark of the whole universe (on a scratch copy)
    eng = copy.deepcopy(engine)
    lat = []
    for i, b in enumerate(rng.choice(live, 100)):
        eng.snapshot()
        t0 = time.perf_counter()
        eng.ingest_trade(f"BENCH{i}", md.bonds[b].bond_id, 100.0)
        eng.snapshot()
        lat.append((time.perf_counter() - t0) * 1e6)
    out["trade_ingest_plus_full_remark"] = _pct(lat)
    return out
