"""Synthetic Indian corporate-bond market with a known ground truth.

Why synthetic: real OTC prints don't come with the true fair value, so you
can't measure how accurate an illiquid-bond pricer really is. Here every bond
has a latent "true" spread every day, and the engine only sees noisy, sparse,
sometimes manipulated trades.

True spread (bps) of bond b on day t:

    rating curve   30*exp(0.3*r) * (0.55 + (0.12 + 0.025r) * sqrt(T))   (non-linear in r x T)
  + seniority      [0, 18, 65][s] * (1 + r/8)
  + illiquidity    55 / (1 + issue_size/250)
  + sector level   static + random walk
  + issuer level   static + random walk + jumps on downgrades
  + market credit  M_t * (0.6 + 0.12r)        (regime shift at shock_day)
  + bond idio      small static noise

Trades arrive as Poisson(lambda_b), where lambda_b rises with issue size, so
small issues are very illiquid. Prints = truth + size-dependent noise, plus
injected fat-finger and off-market prints. On shock_day rates jump and credit
volatility rises; this is the drift that adaptive conformal has to handle.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .conventions import (ACT_365F, ACT_ACT, THIRTY_360, BondSpec, business_days,
                          clean_from_yield, add_months)
from .curve import ns_yield
from .data import MarketData, Trades, write_market
from .domain import N_BUCKETS, RATINGS, SECTORS, rating_bucket

GSEC_TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30], float)


@dataclass
class SimConfig:
    seed: int = 7
    n_issuers: int = 160
    n_days: int = 500  # ~2 years of business days
    start: str = "2023-01-02"
    shock_frac: float = 0.82  # where in the horizon the regime shift happens
    rate_shock_bps: float = 60.0
    credit_shock_bps: float = 35.0
    downgrade_rate: float = 0.25  # per issuer per year
    fat_finger_rate: float = 0.005
    off_market_rate: float = 0.008
    liquidity_scale: float = 1.0  # multiplies every bond's trade intensity

    @property
    def shock_day(self) -> int:
        return int(self.shock_frac * self.n_days)


def true_spread_bps(r, T, seniority, size, sector_lvl, issuer_lvl, mkt, idio):
    """The ground-truth spread formula (vectorised). See module docstring."""
    r = np.asarray(r, float)
    curve = 30.0 * np.exp(0.3 * r) * (0.55 + (0.12 + 0.025 * r) * np.sqrt(np.maximum(T, 0.01)))
    sen = np.array([0.0, 18.0, 65.0])[seniority] * (1 + r / 8)
    illiq = 55.0 / (1.0 + size / 250.0)
    return curve + sen + illiq + sector_lvl + issuer_lvl + mkt * (0.6 + 0.12 * r) + idio


def simulate(cfg: SimConfig) -> tuple[MarketData, dict]:
    rng = np.random.default_rng(cfg.seed)
    dates = business_days(dt.date.fromisoformat(cfg.start), cfg.n_days)
    D, shock = cfg.n_days, cfg.shock_day

    # ---------------------------------------------------------------- issuers
    nI = cfg.n_issuers
    issuers = [f"ISS{i:04d}" for i in range(nI)]
    iss_sector = rng.integers(0, len(SECTORS), nI)
    p = np.array([16, 12, 14, 12, 10, 9, 8, 7, 7, 5], float)
    rating0 = rng.choice(len(RATINGS), nI, p=p / p.sum())
    iss_static = rng.normal(0, 1, nI) * 22 * (1 + rating0 / 6)

    # ------------------------------------------------------------------ bonds
    bonds: list[BondSpec] = []
    b_iss, b_sen, b_size, b_idio = [], [], [], []
    start = dates[0]
    for i in range(nI):
        for k in range(1 + min(rng.poisson(2.2), 6)):
            tenor0 = rng.uniform(2.5, 15.0)
            maturity = start + dt.timedelta(days=int(tenor0 * 365))
            issue = add_months(start, -int(rng.uniform(2, 60)))
            freq = 1 if rng.random() < 0.8 else 2
            dc = rng.choice([ACT_365F, THIRTY_360, ACT_ACT], p=[0.75, 0.15, 0.10])
            sen = int(rng.choice(3, p=[0.45, 0.40, 0.15]))
            size = float(np.exp(rng.uniform(np.log(25), np.log(3000))))
            bonds.append(BondSpec(f"INE{i:04d}{k:02d}", issuers[i], SECTORS[iss_sector[i]], sen,
                                  issue, maturity, 0.0, freq, str(dc), round(size, 2)))
            b_iss.append(i), b_sen.append(sen), b_size.append(size), b_idio.append(rng.normal(0, 4))
    b_iss, b_sen, b_size, b_idio = map(np.array, (b_iss, b_sen, b_size, b_idio))
    nB = len(bonds)
    mat_ord = np.array([b.maturity.toordinal() for b in bonds])

    # ------------------------------------------------------- latent processes
    sector_static = rng.normal(0, 15, len(SECTORS))
    ns = np.zeros((D, 4))
    ns[0] = [0.0720, -0.0080, 0.0050, 2.0]
    ns_mean = ns[0, :3].copy()
    M = np.zeros(D)
    S = np.zeros((D, len(SECTORS)))
    I = np.zeros((D, nI))
    rating = np.zeros((D, nI), int)
    rating[0] = rating0
    actions = [(0, i, int(rating0[i])) for i in range(nI)]
    I[0] = iss_static
    for t in range(1, D):
        post = t >= shock
        ns[t, :3] = ns[t - 1, :3] + 0.01 * (ns_mean - ns[t - 1, :3]) + rng.normal(0, [2e-4, 2.5e-4, 3e-4])
        ns[t, 3] = 2.0
        if t == shock:
            ns[t, 0] += cfg.rate_shock_bps * 1e-4
            ns[t, 1] += 0.4 * cfg.rate_shock_bps * 1e-4
            ns_mean = ns[t, :3].copy()
        M[t] = 0.995 * M[t - 1] + rng.normal(0, 2.0 if post else 0.8) + (cfg.credit_shock_bps if t == shock else 0)
        S[t] = 0.995 * S[t - 1] + rng.normal(0, 0.6, len(SECTORS))
        I[t] = I[t - 1] + rng.normal(0, 0.5, nI)
        rating[t] = rating[t - 1]
        dg = rng.random(nI) < cfg.downgrade_rate * (2.0 if post else 1.0) / 250
        ug = rng.random(nI) < 0.08 / 250
        for i in np.flatnonzero(dg | ug):
            if dg[i]:
                new = min(9, rating[t, i] + (1 if rng.random() < 0.8 else 2))
                jump = rng.normal(12, 6)
                I[t, i] += jump
                S[t, iss_sector[i]] += 0.15 * jump  # sector contagion
            else:
                new = max(0, rating[t, i] - 1)
            if new != rating[t, i]:
                rating[t, i] = new
                actions.append((t, int(i), int(new)))

    # ---------------------------------------------------------- true spreads
    true_spread = np.zeros((D, nB))
    true_yield = np.zeros((D, nB))
    for t in range(D):
        T = (mat_ord - dates[t].toordinal()) / 365.0
        r = rating[t, b_iss]
        true_spread[t] = true_spread_bps(r, T, b_sen, b_size, sector_static[iss_sector[b_iss]] +
                                         S[t, iss_sector[b_iss]], I[t, b_iss], M[t], b_idio)
        true_yield[t] = ns_yield(ns[t], T) + true_spread[t] * 1e-4

    # Coupons set near the day-0 yield ("issued close to par"), rounded to 5bps.
    bonds = [BondSpec(b.bond_id, b.issuer_id, b.sector, b.seniority, b.issue_date, b.maturity,
                      round(float(np.clip(true_yield[0, k] + rng.normal(0, 0.003), 0.04, 0.2)) / 0.0005) * 0.0005,
                      b.freq, b.daycount, b.issue_size_cr) for k, b in enumerate(bonds)]

    # ----------------------------------------------------------------- quotes
    quotes = []
    for t in range(D):
        keep = rng.random(len(GSEC_TENORS)) > 0.08  # occasionally missing tenors
        ten = GSEC_TENORS[keep]
        quotes.append((ten, ns_yield(ns[t], ten) + rng.normal(0, 0.6e-4, len(ten))))

    # ----------------------------------------------------------------- trades
    lam = cfg.liquidity_scale * (0.003 + 0.30 * (np.log(b_size / 25) / np.log(120)) ** 2)
    tid, tday, tbond, tpx, tsz, tflag = [], [], [], [], [], []
    n = 0
    for t in range(D):
        post = t >= shock
        counts = rng.poisson(lam * (1.4 if post else 1.0))
        for b in np.flatnonzero(counts):
            for _ in range(counts[b]):
                size = float(max(1, round(np.exp(rng.normal(np.log(50), 1.2)))))
                r = rating[t, b_iss[b]]
                noise_bps = (3 + 20 / np.sqrt(size / 10)) * (1 + r / 10) * (1.6 if post else 1.0)
                y = true_yield[t, b] + rng.normal(0, noise_bps) * 1e-4
                flag = 0
                u = rng.random()
                if u < cfg.off_market_rate:
                    y += rng.choice([-1, 1]) * rng.uniform(40, 150) * 1e-4
                    flag = 2
                px = clean_from_yield(bonds[b], dates[t], y)
                if cfg.off_market_rate <= u < cfg.off_market_rate + cfg.fat_finger_rate:
                    px = px / 10 if rng.random() < 0.3 else px * (1 + rng.choice([-1, 1]) * rng.uniform(0.04, 0.12))
                    flag = 1
                tid.append(f"T{n:07d}"), tday.append(t), tbond.append(int(b))
                tpx.append(round(px, 4)), tsz.append(size), tflag.append(flag)
                n += 1

    md = MarketData(dates, bonds, issuers, quotes, sorted(actions),
                    Trades(tid, np.array(tday), np.array(tbond), np.array(tpx), np.array(tsz)))
    truth = {
        "true_yield": true_yield, "true_spread_bps": true_spread,
        "trade_flag": np.array(tflag), "shock_day": shock, "rating": rating,
        "config": json.dumps(asdict(cfg)),
    }
    return md, truth


def generate_to_disk(cfg: SimConfig, out: Path) -> None:
    md, truth = simulate(cfg)
    write_market(md, out)
    np.savez_compressed(Path(out) / "truth.npz", **truth)


def load_truth(src: Path) -> dict | None:
    p = Path(src) / "truth.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


__all__ = ["SimConfig", "simulate", "generate_to_disk", "load_truth", "N_BUCKETS", "rating_bucket"]
