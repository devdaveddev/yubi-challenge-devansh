"""Score a backtest against ground truth and baselines. Produces metrics.json + chart series.

Soundness rules (every model is scored on exactly the same rows):
  * The scoring set is chosen by NO model. With ground truth it is every
    genuine print (not an injected bad print); without truth it is every
    print that converts to a yield. Our own outlier filter is never used to
    pick what we are graded on, because that would favour us.
  * Staleness buckets come from raw trade data (days since the bond's last
    valid print), not from engine state.
  * Universe accuracy is scored on the same (day, bond) grid for every model,
    with every model priced from start-of-day information.
  * Statistical honesty: prints on the same day share market shocks, so every CI is a
    moving-block bootstrap over DAYS (10-day blocks), never an i.i.d. CI over prints.
    Comparisons against the k competitors use Bonferroni-adjusted (1 - 0.05/k) CIs.
    Errors are right-skewed, so median and p90 are reported alongside the mean.

Two kinds of target:
  * observed prints: what conformal guarantees (an interval for the next clean execution)
  * latent true fair value (synthetic data only): what we really care about for
    bonds that did NOT trade. This is where illiquid pricing is won or lost.
"""
from __future__ import annotations

import numpy as np

from .domain import BUCKET_NAMES
from .engine import ACCEPTED, REJECTED_OUTLIER, UNSOLVABLE
from .monitor import CalibrationMonitor, wilson_bounds

STALENESS_EDGES = [0, 5, 30, 120, np.inf]
STALENESS_NAMES = ["<=5d", "6-30d", "31-120d", ">120d or never"]


def _staleness_bucket(age):
    a = np.where(np.isfinite(age), age, 1e9)
    return np.clip(np.digitize(a, STALENESS_EDGES[1:-1], right=True), 0, 3)


def interval_score(y, lo, hi, alpha):
    """Winkler / Gneiting-Raftery interval score (lower is better; a proper scoring rule)."""
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def raw_staleness(engine, res) -> tuple[np.ndarray, np.ndarray]:
    """Days since each bond's last yield-solvable print, from raw data only (inf if never).
    Returns ([eval_day, bond] for the universe grid, [row] for res.trades)."""
    md = engine.md
    last = np.full(md.n_bonds, -np.inf)
    ok = np.isfinite(engine.trade_spread)
    eval_pos = {d: i for i, d in enumerate(res.universe_days)}
    uni = np.zeros((len(res.universe_days), md.n_bonds))
    at_day = {}
    for d in range(md.n_days):
        age = d - last
        if d in eval_pos:
            uni[eval_pos[d]] = age
        at_day[d] = age
        for k in engine.trades_by_day[d]:
            if ok[k]:
                last[md.trades.bond[k]] = d
    T = res.trades
    tr = np.array([at_day[d][b] for d, b in zip(T["day"], T["bond"])]) if len(T["day"]) else np.zeros(0)
    return uni, tr


def _block_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=(n_boot, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]


def block_bootstrap_ci(per_day: np.ndarray, block: int = 10, n_boot: int = 2000, seed: int = 0,
                       level: float = 0.95) -> list[float]:
    """CI of the mean of a daily series, by moving-block bootstrap over days."""
    means = per_day[_block_indices(len(per_day), block, n_boot, seed)].mean(axis=1)
    a = (1 - level) / 2 * 100
    return [round(float(np.percentile(means, a)), 3), round(float(np.percentile(means, 100 - a)), 3)]


def coverage_block_ci(day: np.ndarray, hit: np.ndarray, block: int = 10, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% CI of pooled coverage (sum hits / sum prints), resampling whole days in blocks."""
    days = np.unique(day)
    if len(days) == 0:
        return [float("nan"), float("nan")]
    pos = np.searchsorted(days, day)
    hits = np.bincount(pos, weights=hit.astype(float), minlength=len(days))
    cnt = np.bincount(pos, minlength=len(days)).astype(float)
    idx = _block_indices(len(days), block, n_boot, seed)
    cov = hits[idx].sum(axis=1) / np.maximum(cnt[idx].sum(axis=1), 1)
    return [round(float(np.percentile(cov, 2.5)), 4), round(float(np.percentile(cov, 97.5)), 4)]


def competitor_rows(res, comp: dict) -> np.ndarray:
    """Map a competitor's trade indices onto rows of res.trades."""
    row = {k: i for i, k in enumerate(res.trades["trade_idx"])}
    return np.array([row[k] for k in comp["trade_idx"]])


def evaluate(engine, res, baselines: dict, truth: dict | None, competitors: dict | None = None) -> tuple[dict, dict]:
    T = res.trades
    L = res.main_level
    alpha = float(res.alphas[L])
    ev = T["day"] >= res.eval_start
    if truth is not None:  # scoring set chosen by no model: genuine prints only
        scored = np.isfinite(T["s_obs"]) & (truth["trade_flag"][T["trade_idx"]] == 0)
    else:
        scored = np.isfinite(T["s_obs"])
    acc = scored  # every coverage/width/error below is computed on this set
    raw_age_u, raw_age_tr = raw_staleness(engine, res)
    shock = int(truth["shock_day"]) if truth is not None else None
    pre = ev & (T["day"] < shock) if shock is not None else ev
    post = ev & (T["day"] >= shock) if shock is not None else np.zeros_like(ev)
    score = np.abs(T["s_obs"] - T["spread"]) / T["sigma"]
    covered = score[:, None] <= T["Q"]  # [n, levels]
    half = T["Q"][:, L] * T["sigma"]

    M: dict = {"setup": {
        "n_bonds": engine.md.n_bonds, "n_days": engine.md.n_days, "n_prints": len(engine.md.trades),
        "train_days": [0, res.n_train], "calibration_burn_in_days": [res.n_train, res.eval_start],
        "evaluation_days": [res.eval_start, engine.md.n_days], "shock_day": shock,
        "out_of_sample_prints_evaluated": int((ev & acc).sum()), "coverage_target": 1 - alpha,
        "scoring_set": "genuine prints per ground truth (same rows for every model)" if truth is not None
        else "all yield-solvable prints (same rows for every model)"}}

    # ------------------------------------------------------------- calibration
    def cov(mask):
        return round(float(covered[mask & acc, L].mean()), 4) if (mask & acc).any() else None
    M["coverage"] = {
        "overall": cov(ev), "pre_shock": cov(pre), "post_shock": cov(post),
        "first_20d_post_shock": cov(post & (T["day"] < (shock or 0) + 20)) if shock else None,
        "by_rating_bucket": {BUCKET_NAMES[k]: cov(ev & (T["bucket"] == k)) for k in range(4)},
        "all_prints_incl_bad_prints": round(float(covered[ev & np.isfinite(T["s_obs"]), L].mean()), 4),
        "block_bootstrap_95ci_overall": coverage_block_ci(T["day"][ev & acc], covered[ev & acc, L]),
        "block_bootstrap_95ci_post_shock": coverage_block_ci(T["day"][post & acc], covered[post & acc, L]) if post.any() else None,
        "iid_wilson_95ci_overall (too narrow: ignores same-day dependence)":
            [round(x, 4) for x in wilson_bounds(int(covered[ev & acc, L].sum()), int((ev & acc).sum()), 1.96)],
    }
    M["calibration_curve"] = [{"nominal": round(1 - a, 3), "empirical": round(float(covered[ev & acc, l].mean()), 4)}
                              for l, a in enumerate(res.alphas)]
    M["interval_width_bps"] = {
        "mean": round(float(2 * half[ev & acc].mean()), 2), "median": round(float(2 * np.median(half[ev & acc])), 2),
        "pre_shock": round(float(2 * half[pre & acc].mean()), 2),
        "post_shock": round(float(2 * half[post & acc].mean()), 2) if post.any() else None,
        "by_staleness": {STALENESS_NAMES[k]: round(float(2 * half[ev & acc & (_staleness_bucket(raw_age_tr) == k)].mean()), 2)
                         for k in range(4) if (ev & acc & (_staleness_bucket(raw_age_tr) == k)).any()},
    }
    lo, hi = T["spread"] - half, T["spread"] + half
    M["interval_score_bps"] = {"engine": round(float(interval_score(T["s_obs"], lo, hi, alpha)[ev & acc].mean()), 2)}

    # ------------------------------------------------------------- point accuracy (prints)
    M["point_error_vs_prints_bps"] = {"engine_MAE": round(float(np.abs(T["s_obs"] - T["spread"])[ev & acc].mean()), 2)}

    # ------------------------------------------------------------- uncertainty decomposition
    U = res.universe
    sb = _staleness_bucket(raw_age_u)
    width_u = 2 * res.universe_Q * U["sigma"]
    M["uncertainty"] = {
        "mean_epistemic_share": round(float((U["var_e"] / (U["var_a"] + U["var_e"])).mean()), 3),
        "universe_width_by_staleness_bps": {STALENESS_NAMES[k]: round(float(width_u[sb == k].mean()), 1)
                                            for k in range(4) if (sb == k).any()},
    }

    # ------------------------------------------------------------- robustness / arbitrage
    M["no_arbitrage"] = {"credit_curve_violations_before_projection": int(res.arb_violations_raw),
                         "credit_curve_violations_published": int(res.arb_violations_published)}
    st = T["status"]
    M["print_filter"] = {"accepted": int((st == ACCEPTED).sum()), "accepted_but_clipped": int((T["clipped"] & (st == ACCEPTED)).sum()),
                         "rejected_outlier": int((st == REJECTED_OUTLIER).sum()), "unsolvable_price": int((st == UNSOLVABLE).sum())}
    M["influence_bound_bps"] = {"median_over_bonds": round(float(np.median(engine.influence_bound())), 1)}

    # ------------------------------------------------------------- baselines (prints)
    M["baselines"] = {}
    for name, bl in baselines.items():
        c = np.abs(T["s_obs"] - bl["pred"]) <= bl["half_width"]
        M["baselines"][name] = {
            "coverage_pre_shock": round(float(c[pre & acc].mean()), 4),
            "coverage_post_shock": round(float(c[post & acc].mean()), 4) if post.any() else None,
            "interval_width_bps": round(2 * bl["half_width"], 2),
            "interval_score_bps": round(float(interval_score(T["s_obs"], bl["pred"] - bl["half_width"],
                                                             bl["pred"] + bl["half_width"], alpha)[ev & acc].mean()), 2),
            "MAE_vs_prints_bps": round(float(np.abs(T["s_obs"] - bl["pred"])[ev & acc].mean()), 2),
        }

    # ------------------------------------------------------------- external competitors (MAPIE)
    comp_cov = {}
    for name, c in (competitors or {}).items():
        rows = competitor_rows(res, c)
        a = acc[rows]
        dd, y = T["day"][rows], T["s_obs"][rows]
        hit = (y >= c["lo"]) & (y <= c["hi"])
        full = np.zeros(len(T["day"]), bool)
        full[rows] = hit
        comp_cov[name] = full
        pre_c = dd < shock if shock is not None else np.ones_like(a)
        M["baselines"][name] = {
            "coverage_pre_shock": round(float(hit[a & pre_c].mean()), 4),
            "coverage_post_shock": round(float(hit[a & ~pre_c].mean()), 4) if (~pre_c).any() else None,
            "interval_width_bps": round(float((c["hi"] - c["lo"])[a].mean()), 2),
            "interval_score_bps": round(float(interval_score(y, c["lo"], c["hi"], alpha)[a].mean()), 2),
            "MAE_vs_prints_bps": round(float(np.abs(y - c["pred"])[a].mean()), 2),
        }

    # ------------------------------------------------------------- rolling coverage + alarms
    series: dict = {"rolling": {}, "alarms": {}}
    order = np.flatnonzero(ev & acc)
    for name, cvec in [("engine", covered[:, L])] + [(n, np.abs(T["s_obs"] - b["pred"]) <= b["half_width"])
                                                    for n, b in baselines.items()] + list(comp_cov.items()):
        mon = CalibrationMonitor(target=1 - alpha)
        for i in order:
            mon.feed(int(T["day"][i]), bool(cvec[i]))
        series["rolling"][name] = mon.series
        series["alarms"][name] = mon.alarm_episodes()
    M["calibration_alarms"] = {k: len(v) for k, v in series["alarms"].items()}
    series["calibration_curve"] = M["calibration_curve"]
    series["alpha_path"] = [(d, a.tolist()) for d, a in res.alpha_path]
    series["width_by_staleness"] = M["uncertainty"]["universe_width_by_staleness_bps"]

    # ------------------------------------------------------------- truth-based (synthetic only)
    if truth is not None:
        ts_tr = truth["true_spread_bps"][T["day"], T["bond"]]
        tsu = truth["true_spread_bps"][res.universe_days]
        err_u = np.abs(U["spread"] - tsu)
        M["fair_value_error_vs_truth_bps"] = {
            "universe_MAE_all_bonds": round(float(err_u.mean()), 2),
            "universe_MAE_by_staleness": {STALENESS_NAMES[k]: round(float(err_u[sb == k].mean()), 2)
                                          for k in range(4) if (sb == k).any()},
            "universe_p90_abs_error": round(float(np.percentile(err_u, 90)), 2),
            "traded_bonds_MAE": round(float(np.abs(T["spread"] - ts_tr)[ev].mean()), 2),
        }
        # Does the badge mean anything? True fair-value error by badge class.
        from .valuation import confidence_label
        badge = np.vectorize(confidence_label)(np.sqrt(U["var_e"]))
        M["fair_value_MAE_by_confidence_badge"] = {
            lab: {"MAE_bps": round(float(err_u[badge == lab].mean()), 2), "share_of_marks": round(float((badge == lab).mean()), 3)}
            for lab in ["High", "Medium", "Low"] if (badge == lab).any()}
        M["truth_coverage_universe"] = round(float((err_u <= res.universe_Q * U["sigma"]).mean()), 4)
        M["ablation_universe_MAE_vs_truth_bps"] = {
            "1_matrix_grid_only": round(float(np.abs(U["base"] - tsu).mean()), 2),
            "2_+market_factor": round(float(np.abs(U["base"] + U["mkt"] - tsu).mean()), 2),
            "3_+comparables_graph_+events": round(float(np.abs(U["base"] + U["mkt"] + U["signal"] + U["event"] - tsu).mean()), 2),
            "4_+ML_correction": round(float(np.abs(U["raw"] - tsu).mean()), 2),
            "5_+no_arbitrage_projection (published)": round(float(err_u.mean()), 2),
        }
        for name, bl in {**baselines, **(competitors or {})}.items():
            M["baselines"][name]["universe_MAE_vs_truth_bps"] = round(float(np.abs(bl["universe"] - tsu).mean()), 2)
            M["baselines"][name]["universe_MAE_by_staleness"] = {
                STALENESS_NAMES[k]: round(float(np.abs(bl["universe"] - tsu)[sb == k].mean()), 2)
                for k in range(4) if (sb == k).any()}
        # Paired significance: per-day MAE difference (competitor - engine), block bootstrap,
        # Bonferroni-adjusted for the number of competitors compared.
        everyone = {**baselines, **(competitors or {})}
        level = 1 - 0.05 / len(everyone)
        M["significance_universe_MAE_diff_bps"] = {"ci_level (Bonferroni)": round(level, 4)}
        eng_day = err_u.mean(axis=1)
        for name, bl in everyone.items():
            diff = np.abs(bl["universe"] - tsu).mean(axis=1) - eng_day
            M["significance_universe_MAE_diff_bps"][name] = {
                "mean_diff (positive = engine better)": round(float(diff.mean()), 3),
                "ci": block_bootstrap_ci(diff, level=level),
                "engine_better_on_share_of_days": round(float((diff > 0).mean()), 3)}
        M["error_distribution_vs_truth_bps"] = {
            name: {"mean": round(float(e.mean()), 2), "median": round(float(np.median(e)), 2),
                   "p90": round(float(np.percentile(e, 90)), 2)}
            for name, e in [("engine", err_u)] + [(n, np.abs(b["universe"] - tsu)) for n, b in everyone.items()]}
        # Practical significance: what the accuracy gain is worth on a book, via modified duration.
        from .conventions import modified_duration
        md_, dl = engine.md, int(res.universe_days[-1])
        y_last = U["gsec"][-1] + U["spread"][-1] * 1e-4
        live = md_.remaining_tenor(dl) > 0
        dur = np.array([modified_duration(md_.bonds[b], md_.dates[dl], float(y_last[b]))
                        for b in np.flatnonzero(live)])
        best = min((n for n in everyone), key=lambda n: M["baselines"][n]["universe_MAE_vs_truth_bps"])
        gain_bps = M["baselines"][best]["universe_MAE_vs_truth_bps"] - float(err_u.mean())
        M["practical_significance"] = {
            "best_competitor": best, "MAE_gain_bps": round(gain_bps, 2),
            "approx_mean_modified_duration": round(float(dur.mean()), 2),
            "mispricing_avoided_per_100cr_book_inr_lakh": round(gain_bps * 1e-4 * float(dur.mean()) * 100 * 100, 1)}
        flag = truth["trade_flag"][T["trade_idx"]] > 0
        neutral = (st != ACCEPTED) | T["clipped"].astype(bool)
        rejected = st != ACCEPTED
        M["print_filter"].update({
            "injected_bad_prints": int(flag.sum()),
            "bad_prints_rejected_recall": round(float(rejected[flag].mean()), 3),
            "bad_prints_neutralised_recall (rejected or clipped)": round(float(neutral[flag].mean()), 3),
            "rejection_precision": round(float(flag[rejected].mean()), 3) if rejected.any() else None,
        })
    return M, series
