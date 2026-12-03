"""Turn the engine's arrays into one explainable valuation per bond.

Each valuation carries:
  * fair clean price, yield and spread
  * a 90% conformal interval in both yield and price terms
  * an attribution waterfall whose parts sum *exactly* to the published yield
  * an uncertainty split (market noise vs lack of data)
  * an investor-facing confidence badge with a one-line plain-English reason
"""
from __future__ import annotations

import numpy as np

from .conventions import accrued_interest, clean_from_yield, modified_duration
from .domain import BUCKET_NAMES, RATINGS, SENIORITY

# The badge rates OUR INFORMATION, not the market's volatility, so it is driven by the
# absolute data-gap uncertainty sigma_epistemic (bps). Market noise is shown by the width of
# the range itself. Two rejected designs, both measured:
#  * absolute interval width: zero "High" marks after the shock (it tracks volatility)
#  * epistemic SHARE of variance: not monotone in accuracy (High 18.6 vs Medium 13.9 bps
#    error), because volatile BBB bonds have a low share but a large absolute gap
# With sigma_epistemic, true fair-value error rises steadily: 13.5 -> 17.0 -> 19.4 -> 23.5
# -> 24.6 -> 32.0 bps across bins (see metrics.json: fair_value_MAE_by_confidence_badge).
HIGH_MAX_EPISTEMIC_BPS, MEDIUM_MAX_EPISTEMIC_BPS = 15.0, 25.0


def confidence_label(epistemic_bps: float) -> str:
    if epistemic_bps < HIGH_MAX_EPISTEMIC_BPS:
        return "High"
    return "Medium" if epistemic_bps < MEDIUM_MAX_EPISTEMIC_BPS else "Low"


def reason_text(age: float, n_nb_active: int, epistemic_share: float, event_bps: float, label: str) -> str:
    traded = "never traded" if not np.isfinite(age) else f"last traded {int(age)} day{'s' if age != 1 else ''} ago"
    if event_bps > 1.0:
        return f"Recent credit event in this issuer group; {traded}. Range widened until new trades confirm the level."
    if label == "High":
        return f"Fresh evidence: {traded}, {n_nb_active} actively traded comparable bond(s)."
    if epistemic_share > 0.5:
        return (f"Mostly a data gap: {traded}; {n_nb_active} comparable bond(s) traded in the last 30 days. "
                "Estimate leans on the rating/sector curve.")
    return f"Mostly market noise: prints in this rating band are volatile ({traded})."


def value_bond(engine, b: int, alpha_level: int | None = None) -> dict:
    md, cfg = engine.md, engine.cfg
    snap = engine.snapshot()
    conf = engine.conformal
    lvl = alpha_level if alpha_level is not None else int(np.argmin(np.abs(np.asarray(cfg.alpha_grid) - cfg.alpha)))
    Q = float(conf.Q[lvl, snap.bucket[b]]) if conf is not None else 1.645
    spec, d = md.bonds[b], md.dates[engine.day]
    if snap.tenor[b] <= 0:  # matured: no price to publish
        return {"bond_id": spec.bond_id, "issuer_id": spec.issuer_id, "status": "matured",
                "maturity": spec.maturity.isoformat(), "as_of": d.isoformat()}
    hw = Q * snap.sigma[b]
    y = float(snap.gsec[b] + snap.spread[b] * 1e-4)
    y_lo, y_hi = y - hw * 1e-4, y + hw * 1e-4

    parts = engine.base.contributions([snap.rating[b]], [md.bond_sector[b]], [md.bond_seniority[b]],
                                      [snap.tenor[b]], [md.bond_size[b]])
    waterfall = [("G-sec curve", float(snap.gsec[b]) * 1e4)]
    waterfall += [(f"{k.replace('_', ' ').title()} (matrix)", float(v[0])) for k, v in parts.items()]
    waterfall += [
        ("Market regime factor", float(snap.mkt[b])),
        ("Issuer & comparables (graph)", float(snap.signal[b])),
        ("Credit event / contagion", float(snap.event[b])),
        ("ML correction (liquidity, non-linear)", float(snap.gbm[b])),
        ("No-arbitrage adjustment", float(snap.spread[b] - snap.raw[b])),
    ]
    total_bps = sum(v for _, v in waterfall)

    nb = engine.W[b].indices
    recent = np.isfinite(snap.age[nb]) & (snap.age[nb] <= 30)
    var_tot = snap.var_a[b] + snap.var_e[b]
    epi_share = float(snap.var_e[b] / var_tot)
    label = confidence_label(float(np.sqrt(snap.var_e[b])))
    return {
        "bond_id": spec.bond_id, "issuer_id": spec.issuer_id, "status": "live", "sector": spec.sector,
        "rating": RATINGS[snap.rating[b]], "rating_bucket": BUCKET_NAMES[snap.bucket[b]],
        "seniority": SENIORITY[spec.seniority], "as_of": d.isoformat(),
        "coupon_pct": round(spec.coupon * 100, 4), "maturity": spec.maturity.isoformat(),
        "fair_clean_price": round(clean_from_yield(spec, d, y), 4),
        "price_interval": [round(clean_from_yield(spec, d, y_hi), 4), round(clean_from_yield(spec, d, y_lo), 4)],
        "accrued_interest": round(accrued_interest(spec, d), 6),
        "fair_yield_pct": round(y * 100, 4),
        "yield_interval_pct": [round(y_lo * 100, 4), round(y_hi * 100, 4)],
        "spread_bps": round(float(snap.spread[b]), 2),
        "interval_half_width_bps": round(float(hw), 2),
        "coverage_target": round(1 - cfg.alpha_grid[lvl], 3),
        "modified_duration": round(modified_duration(spec, d, y), 4),
        "uncertainty": {
            "aleatoric_bps": round(float(np.sqrt(snap.var_a[b])), 2),
            "epistemic_bps": round(float(np.sqrt(snap.var_e[b])), 2),
            "epistemic_share": round(epi_share, 3),
            "days_since_trade": None if not np.isfinite(snap.age[b]) else int(snap.age[b]),
            "effective_observations": round(float(snap.n_eff[b]), 3),
            "active_comparables": int(recent.sum()),
        },
        "attribution_bps": [{"component": k, "bps": round(v, 3)} for k, v in waterfall],
        "attribution_total_yield_pct": round(total_bps / 100, 6),
        "confidence": label,
        "reason": reason_text(snap.age[b], int(recent.sum()), epi_share, float(snap.event[b]), label),
        "max_single_print_influence_bps": round(float(engine.influence_bound(snap)[b]), 2),
    }
