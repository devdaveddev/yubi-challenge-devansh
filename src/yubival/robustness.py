"""Out-of-sample generalisation: rerun the full pipeline on markets never seen during design.

Each seed draws a new universe, and the seeds also vary the regime: shock
size, liquidity and the rate of bad prints. Engine hyper-parameters are frozen.
Results are written to output/robustness.json and summarised as a table.

    python -m yubival.robustness            (8 out-of-sample markets, ~8 minutes)
"""
from __future__ import annotations

import json
import sys
import tempfile
from math import comb
from pathlib import Path

from .pipeline import run
from .simulate import SimConfig

# Seed 7 is the DEVELOPMENT market (design decisions were made looking at it). These
# held-out markets were never inspected before the design was frozen.
SCENARIOS = [
    SimConfig(seed=11),
    SimConfig(seed=101, n_issuers=220),  # bigger universe
    SimConfig(seed=23, rate_shock_bps=120.0, credit_shock_bps=60.0),  # harsher regime shift
    SimConfig(seed=42, liquidity_scale=0.5, off_market_rate=0.02),  # thinner market, dirtier prints
    SimConfig(seed=77, rate_shock_bps=-80.0, credit_shock_bps=-20.0),  # rally instead of sell-off
]
# Seed 23 exposed a bug (the conformal cap for "infinite" intervals was 1.5 x the largest
# score, i.e. one fat-finger print), so after the fix it is no longer strictly held out.
# These markets were added, and their settings fixed, BEFORE the fixed engine was run on them.
FRESH = [
    SimConfig(seed=2027, rate_shock_bps=150.0, credit_shock_bps=80.0, fat_finger_rate=0.01),  # severe shock, dirtier tape
    SimConfig(seed=314, liquidity_scale=0.35, downgrade_rate=0.5),  # very thin market, more downgrades
    SimConfig(seed=58, shock_frac=0.7, rate_shock_bps=90.0, credit_shock_bps=10.0),  # earlier, rate-led shock
]


def main(out: Path = Path("output")) -> list[dict]:
    rows = []
    for group, sim in [("held_out", x) for x in SCENARIOS] + [("fresh_after_fix", x) for x in FRESH]:
        with tempfile.TemporaryDirectory() as tmp:
            M = run(Path(tmp) / "data", Path(tmp) / "out", sim=sim, bench=False)
        bl = M["baselines"]
        rows.append({
            "set": group, "seed": sim.seed, "rate_shock_bps": sim.rate_shock_bps, "liquidity_scale": sim.liquidity_scale,
            "off_market_rate": sim.off_market_rate,
            "coverage": M["coverage"]["overall"], "coverage_post_shock": M["coverage"]["post_shock"],
            "engine_MAE_truth": M["fair_value_error_vs_truth_bps"]["universe_MAE_all_bonds"],
            "mapie_MAE_truth": bl["mapie_split"]["universe_MAE_vs_truth_bps"],
            "matrix_MAE_truth": bl["matrix"]["universe_MAE_vs_truth_bps"],
            "mapie_cqr_coverage_post_shock": bl["mapie_cqr"]["coverage_post_shock"],
            "engine_interval_score": M["interval_score_bps"]["engine"],
            "mapie_cqr_interval_score": bl["mapie_cqr"]["interval_score_bps"],
            "arb_violations_published": M["no_arbitrage"]["credit_curve_violations_published"],
        })
    # Sign test: if engine and MAPIE were equally accurate, P(engine wins all n) = 0.5^n.
    wins = sum(r["engine_MAE_truth"] < r["mapie_MAE_truth"] for r in rows)
    summary = {"markets": len(rows), "engine_beats_mapie_on_accuracy": wins,
               "sign_test_p_one_sided": round(sum(comb(len(rows), k) for k in range(wins, len(rows) + 1)) / 2 ** len(rows), 4),
               "engine_beats_mapie_cqr_on_interval_score": sum(r["engine_interval_score"] < r["mapie_cqr_interval_score"] for r in rows),
               "coverage_range": [min(r["coverage"] for r in rows), max(r["coverage"] for r in rows)],
               "post_shock_coverage_range": [min(r["coverage_post_shock"] for r in rows),
                                             max(r["coverage_post_shock"] for r in rows)]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps({"markets": rows, "summary": summary}, indent=2))
    print(json.dumps(summary))
    if (out / "metrics.json").exists():
        from .scorecard import main as write_scorecard
        write_scorecard(out)
    keys = list(rows[0].keys())
    print("\n" + " | ".join(keys))
    for r in rows:
        print(" | ".join(str(r[k]) for k in keys))
    return rows


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output"))
