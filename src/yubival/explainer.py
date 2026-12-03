"""Newcomer explainer: an interactive page driven by REAL outputs of the fitted engine.

Nothing on the page is a mock-up. This module runs small experiments on copies of
the live engine and embeds the results as JSON in a self-contained HTML page
(assets/explainer.html):

  * three showcase bonds (fresh / data gap / stale): their card and attribution waterfall
  * the uncertainty formula's fitted parameters, so the page can redraw the range when
    the reader drags "days since last trade" or "recent evidence" (same formula as
    uncertainty.py, same conformal multiplier Q)
  * a yield -> price table per bond, so ranges are shown in rupees exactly, not via duration
  * a manipulation experiment: a single print X bps off the mark, fed through the engine
  * a downgrade experiment: one notch on an issuer, prices and ranges before vs after
  * calibration, competitor and accuracy-by-badge numbers from metrics.json
"""
from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path

import numpy as np

from .conventions import clean_from_yield
from .domain import BUCKET_NAMES, RATINGS
from .engine import STATUS_NAMES
from .valuation import HIGH_MAX_EPISTEMIC_BPS, MEDIUM_MAX_EPISTEMIC_BPS, value_bond
from .voi import value_of_information

PRICE_GRID_BPS = np.arange(-500, 505, 5)  # yield offsets for the price table
PRINT_OFFSETS_BPS = np.arange(-400, 401, 20)


def _q90(engine, bucket: int) -> float:
    cfg = engine.cfg
    lvl = int(np.argmin(np.abs(np.asarray(cfg.alpha_grid) - cfg.alpha)))
    return float(engine.conformal.Q[lvl, bucket])


def _pick_showcase(engine) -> list[int]:
    """One bond per story: fresh & well-covered, data gap (few comparables), long untraded."""
    snap = engine.snapshot()
    live = np.flatnonzero(snap.tenor > 1.0)
    age = np.where(np.isfinite(snap.age), snap.age, 1e9)
    epi = np.sqrt(snap.var_e)
    fresh = live[np.argmin(np.where(age[live] <= 3, epi[live], np.inf))]
    stale = live[np.argmax(np.where(age[live] < 1e9, age[live], -1))]
    calm = (age[live] <= 30) & (engine.event_var[live] < 1.0)  # no credit event: a pure data gap
    gap = live[np.argmax(np.where(calm, snap.var_e[live] / (snap.var_a[live] + snap.var_e[live]), -1))]
    return [int(fresh), int(gap), int(stale)]


def _bond_payload(engine, b: int, story: str) -> dict:
    snap, md, unc = engine.snapshot(), engine.md, engine.unc
    v = value_bond(engine, b)
    spec, d = md.bonds[b], md.dates[engine.day]
    y0 = float(snap.gsec[b] + snap.spread[b] * 1e-4)
    prices = [round(clean_from_yield(spec, d, y0 + o * 1e-4), 4) for o in PRICE_GRID_BPS]
    return {
        "story": story, "card": v, "index": b,
        "model": {  # exactly the terms of UncertaintyModel.variances + event variance
            "sigma_a": float(unc.sigma_a[snap.bucket[b]]), "kappa": float(unc.kappa), "rho": float(unc.rho),
            "prior": float(unc.prior), "age_cap": float(unc.age_cap), "event_var": float(engine.event_var[b]),
            "Q": _q90(engine, int(snap.bucket[b])), "n_eff": float(snap.n_eff[b]),
            "age": None if not np.isfinite(snap.age[b]) else float(snap.age[b]),
        },
        "price_grid": {"offsets_bps": PRICE_GRID_BPS.tolist(), "prices": prices},
    }


def _manipulation(engine, b: int) -> dict:
    """Feed ONE print X bps away from the published mark and measure what moves."""
    snap0 = engine.snapshot()
    rows = []
    for off in PRINT_OFFSETS_BPS:
        e = copy.deepcopy(engine)
        status = e.absorb_prints([(f"DEMO{off}", b, float(snap0.spread[b] + off))], market_move=False)[0]
        clipped = bool(e.last_clipped[0])
        e.close_day()
        s1 = e.snapshot()
        move = s1.spread - snap0.spread
        rows.append({"offset": int(off), "status": STATUS_NAMES[status].lower(), "clipped": clipped,
                     "own_move": round(float(move[b]), 2), "max_any_move": round(float(np.max(np.abs(move))), 2)})
    return {"bond": b, "rows": rows, "bound_bps": round(float(engine.influence_bound(snap0)[b]), 1),
            "reject_bps": round(float(engine.cfg.k_reject * snap0.sigma[b]), 1),
            "clip_bps": round(float(engine.cfg.k_clip * snap0.sigma[b]), 1)}


def _downgrade(engine) -> dict:
    """Downgrade one issuer by a notch; report its bonds and its most-linked peers."""
    md = engine.md
    snap = engine.snapshot()
    live = snap.tenor > 1.0
    counts = np.bincount(md.bond_issuer[live], minlength=len(md.issuers))
    cand = [i for i in np.argsort(-counts, kind="stable") if engine.rating[i] < len(RATINGS) - 1]
    issuer = int(cand[0])
    own = np.flatnonzero((md.bond_issuer == issuer) & live)
    link = np.asarray(engine.W[:, own].sum(axis=1)).ravel()
    link[md.bond_issuer == issuer] = 0
    link[~live] = 0
    peers = [int(p) for p in np.argsort(-link, kind="stable")[:5] if link[p] > 0]
    before = {b: value_bond(engine, b) for b in [*own, *peers]}
    e = copy.deepcopy(engine)
    e.apply_rating_action(issuer, int(engine.rating[issuer]) + 1)
    rows = []
    for b in [*own, *peers]:
        a = value_bond(e, b)
        rows.append({"bond_id": a["bond_id"], "role": "issuer" if b in own else "peer",
                     "sector": a["sector"], "tenor": round(float(snap.tenor[b]), 1),
                     "price_before": before[b]["fair_clean_price"], "price_after": a["fair_clean_price"],
                     "range_before": before[b]["price_interval"], "range_after": a["price_interval"],
                     "hw_before": before[b]["interval_half_width_bps"], "hw_after": a["interval_half_width_bps"]})
    return {"issuer": md.issuers[issuer], "from": RATINGS[engine.rating[issuer]],
            "to": RATINGS[engine.rating[issuer] + 1], "rows": rows}


def explainer_data(engine, metrics: dict) -> dict:
    stories = ["Fresh evidence", "Thin evidence", "Long untraded"]
    show = _pick_showcase(engine)
    M = metrics
    bl = M.get("baselines", {})
    return {
        "as_of": engine.md.dates[engine.day].isoformat(),
        "n_bonds": int(engine.md.n_bonds),
        "badge_thresholds": [HIGH_MAX_EPISTEMIC_BPS, MEDIUM_MAX_EPISTEMIC_BPS],
        "bonds": [_bond_payload(engine, b, s) for b, s in zip(show, stories)],
        "manipulation": _manipulation(engine, show[0]),
        "downgrade": _downgrade(engine),
        "voi": value_of_information(engine, top=5),
        "buckets": BUCKET_NAMES,
        "metrics": {
            "setup": M.get("setup"), "coverage": M.get("coverage"), "calibration_curve": M.get("calibration_curve"),
            "mae": M.get("fair_value_error_vs_truth_bps"), "badge_mae": M.get("fair_value_MAE_by_confidence_badge"),
            "ablation": M.get("ablation_universe_MAE_vs_truth_bps"), "no_arbitrage": M.get("no_arbitrage"),
            "print_filter": M.get("print_filter"),
            "competitors": {k: {"post": v.get("coverage_post_shock"), "pre": v.get("coverage_pre_shock"),
                                "mae": v.get("universe_MAE_vs_truth_bps")} for k, v in bl.items()},
        },
    }


def render_explainer(data: dict) -> str:
    tpl = resources.files("yubival").joinpath("assets/explainer.html").read_text()
    blob = json.dumps(data, separators=(",", ":"), default=float).replace("</", "<\\/")
    return tpl.replace("/*__DATA__*/null", blob)


def write_explainer(engine, metrics: dict, out: Path) -> Path:
    path = Path(out) / "explainer.html"
    path.write_text(render_explainer(explainer_data(engine, metrics)))
    return path
