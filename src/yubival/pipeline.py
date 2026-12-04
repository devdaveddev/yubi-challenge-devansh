"""End-to-end run: data -> fit -> walk-forward backtest -> evaluate -> report -> API snapshot.

    python -m yubival run --data data/sample --out output
"""
from __future__ import annotations

import csv
import json
import pickle
import time
from pathlib import Path

import logging


from .backtest import run_backtest
from .baselines import run_baselines
from .bench import run_bench
from .config import EngineConfig
from .data import read_market
from .engine import ValuationEngine
from .evaluate import evaluate
from .explainer import write_explainer
from .scorecard import render as render_scorecard
from .report import render
from .simulate import SimConfig, generate_to_disk, load_truth
from .valuation import value_bond
from .voi import value_of_information


def _step(name: str, t0: float) -> float:
    t = time.perf_counter()
    print(f"[{t - t0:6.1f}s] {name}")
    return t


def run(data_dir: Path, out_dir: Path, sim: SimConfig | None = None, cfg: EngineConfig = EngineConfig(),
        bench: bool = True, compare: bool = True) -> dict:
    logging.getLogger().setLevel(logging.WARNING)  # MAPIE logs at INFO
    t0 = time.perf_counter()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / "trades.csv").exists():
        print(f"no data in {data_dir}; generating synthetic market (seed={(sim or SimConfig()).seed})")
        generate_to_disk(sim or SimConfig(), data_dir)
        _step("generated data", t0)

    md = read_market(data_dir)
    truth = load_truth(data_dir)
    _step(f"loaded {md.n_bonds} bonds, {len(md.trades)} prints, {md.n_days} days", t0)

    engine = ValuationEngine(md, cfg)
    _step("prices -> yields -> spreads for every print", t0)
    engine.fit()
    _step("fitted base grid, backfitted graph + GBM, uncertainty model", t0)

    res = run_backtest(engine)
    _step("walk-forward backtest", t0)
    bl = run_baselines(engine, res, alpha=cfg.alpha)
    competitors = {}
    if compare:
        from .compare.mapie_baseline import run_mapie
        competitors = run_mapie(engine, res, alpha=cfg.alpha)
        _step("ran MAPIE competitors (split conformal + CQR)", t0)
    metrics, series = evaluate(engine, res, bl, truth, competitors)
    metrics["data_load_report"] = md.load_report
    _step("evaluated against baselines" + (" and ground truth" if truth else ""), t0)

    # Engine now sits at the last day: publish marks for every bond.
    vals = [v for v in (value_bond(engine, b) for b in range(md.n_bonds)) if v["status"] == "live"]
    with open(out_dir / "valuations_latest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bond_id", "rating", "fair_clean_price", "price_lo", "price_hi", "fair_yield_pct",
                    "half_width_bps", "confidence", "epistemic_share", "days_since_trade", "reason"])
        for v in vals:
            w.writerow([v["bond_id"], v["rating"], v["fair_clean_price"], *v["price_interval"], v["fair_yield_pct"],
                        v["interval_half_width_bps"], v["confidence"], v["uncertainty"]["epistemic_share"],
                        v["uncertainty"]["days_since_trade"], v["reason"]])
    voi = value_of_information(engine, top=10)
    metrics["confidence_mix_latest"] = {k: sum(v["confidence"] == k for v in vals) for k in ["High", "Medium", "Low"]}
    _step("published latest marks + value-of-information ranking", t0)

    bench_res = run_bench(engine) if bench else {}
    metrics["latency"] = bench_res
    _step("latency benchmarks", t0)

    # Sample cards: one per confidence level, plus the stalest bond.
    cards, seen = [], set()
    for lab in ["High", "Medium", "Low"]:
        for v in vals:
            if v["confidence"] == lab:
                cards.append(v), seen.add(v["bond_id"])
                break
    stale = max(vals, key=lambda v: v["uncertainty"]["days_since_trade"] if v["uncertainty"]["days_since_trade"] is not None else 10 ** 6)
    if stale["bond_id"] not in seen:
        cards.append(stale)
    metrics["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    (out_dir / "report.html").write_text(render(metrics, series, cards[:6], voi, bench_res), encoding="utf-8")
    write_explainer(engine, metrics, out_dir)  # newcomer page: experiments run on copies of the engine
    if (out_dir / "robustness.json").exists():  # competitor scorecard needs the out-of-sample markets too
        (out_dir / "scorecard.md").write_text(render_scorecard(metrics, json.loads((out_dir / "robustness.json").read_text())))
    with open(out_dir / "engine.pkl", "wb") as f:
        pickle.dump(engine, f)
    _step(f"wrote {out_dir}/explainer.html, report.html, metrics.json, valuations_latest.csv, engine.pkl", t0)
    _print_summary(metrics)
    return metrics


def _print_summary(M: dict) -> None:
    c, bl = M["coverage"], M["baselines"]
    print("\n================ SUMMARY (out-of-sample) ================")
    print(f"90% interval coverage      overall {c['overall']:.3f} | pre-shock {c['pre_shock']} | post-shock {c['post_shock']}")
    print(f"  vanilla matrix baseline  pre-shock {bl['matrix']['coverage_pre_shock']} | post-shock {bl['matrix']['coverage_post_shock']}")
    print(f"mean interval width (bps)  engine {M['interval_width_bps']['mean']} | matrix {bl['matrix']['interval_width_bps']}")
    if "fair_value_error_vs_truth_bps" in M:
        fv = M["fair_value_error_vs_truth_bps"]
        print(f"fair value MAE vs truth    engine {fv['universe_MAE_all_bonds']} bps | matrix "
              f"{bl['matrix']['universe_MAE_vs_truth_bps']} | last trade {bl['last_trade']['universe_MAE_vs_truth_bps']}")
    for name in ["mapie_split", "mapie_cqr"]:
        if name in bl:
            b = bl[name]
            print(f"  {name:24s} coverage pre {b['coverage_pre_shock']} | post {b['coverage_post_shock']} | "
                  f"width {b['interval_width_bps']} | MAE vs truth {b.get('universe_MAE_vs_truth_bps')}")
    print(f"no-arbitrage violations    published {M['no_arbitrage']['credit_curve_violations_published']} "
          f"(raw {M['no_arbitrage']['credit_curve_violations_before_projection']})")
    for k, v in M.get("latency", {}).items():
        print(f"{k:31s}{v}")
    print(f"total runtime              {M['runtime_seconds']} s")
