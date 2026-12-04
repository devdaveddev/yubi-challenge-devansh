"""Self-contained HTML report (no JS libraries, no network): metrics, charts and bond cards.

Charts are hand-built inline SVG: 2px lines, a legend plus direct end labels,
native hover tooltips, light/dark via CSS custom properties. Every chart has a
table next to it carrying the same numbers.
"""
from __future__ import annotations

import html
import json

SERIES = {"engine": "--series-1", "matrix": "--series-2", "mapie_split": "--series-3"}
LABEL = {"engine": "This engine (weighted + Mondrian + adaptive conformal)",
         "matrix": "Matrix pricing + vanilla conformal",
         "last_trade": "Last trade + vanilla conformal",
         "mapie_split": "Off-the-shelf GBM + MAPIE split conformal",
         "mapie_cqr": "Off-the-shelf GBM + MAPIE CQR"}

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666;
--grid:#e4e4e0;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--good:#008a17;--warn:#b26b00;--bad:#d03b3b}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--series-1:#338ced;--series-2:#e76624;
--series-3:#00a888;--good:#0aac23;--warn:#d28e05;--bad:#eb6263}}
body{margin:0;font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);padding:28px 36px;max-width:1180px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 8px}.sub{color:var(--text-secondary)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
.tile{background:var(--surface-2);border-radius:10px;padding:14px 16px}.tile .v{font-size:26px;font-weight:600}
.tile .k{color:var(--text-secondary);font-size:12.5px}
.row{display:grid;grid-template-columns:1.6fr 1fr;gap:22px;align-items:start}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:5px 8px;border-bottom:1px solid var(--grid);text-align:right}
td:first-child,th:first-child{text-align:left}th{color:var(--text-secondary);font-weight:500}
svg text{fill:var(--text-secondary);font-size:11px}svg .lbl{fill:var(--text-primary);font-size:11.5px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;margin:4px 0}.sw{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{background:var(--surface-2);border-radius:12px;padding:14px 16px}
.badge{display:inline-block;padding:1px 9px;border-radius:10px;font-size:12px;font-weight:600;border:1.5px solid}
.High{color:var(--good);border-color:var(--good)}.Medium{color:var(--warn);border-color:var(--warn)}.Low{color:var(--bad);border-color:var(--bad)}
.range{height:8px;background:var(--grid);border-radius:4px;position:relative;margin:8px 0}
.range i{position:absolute;top:-3px;width:3px;height:14px;background:var(--text-primary);border-radius:2px}
code{font-size:12.5px}
"""


def _esc(x) -> str:
    return html.escape(str(x))


def line_chart(series: dict[str, list[tuple[float, float]]], *, y_label: str, x_label: str,
               ref_y: float | None = None, marker_x: float | None = None, marker_text: str = "",
               y_fmt="{:.2f}", w=700, h=280, diag=False, points=False) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 120, 14, 38
    xs = [x for s in series.values() for x, _ in s]
    ys = [y for s in series.values() for _, y in s] + ([ref_y] if ref_y is not None else [])
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    span = (y1 - y0) or 1.0
    y0, y1 = y0 - 0.06 * span, y1 + 0.06 * span
    if diag:
        x0 = y0 = min(x0, y0)
        x1 = y1 = max(x1, y1)

    def sx(x):
        return pad_l + (x - x0) / ((x1 - x0) or 1) * (w - pad_l - pad_r)

    def sy(y):
        return pad_t + (1 - (y - y0) / ((y1 - y0) or 1)) * (h - pad_t - pad_b)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{_esc(y_label)} by {_esc(x_label)}">']
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}" stroke="var(--grid)" stroke-width="1"/>')
        out.append(f'<text x="{pad_l - 6}" y="{sy(yv) + 4:.1f}" text-anchor="end">{y_fmt.format(yv)}</text>')
    for i in range(5):
        xv = x0 + (x1 - x0) * i / 4
        out.append(f'<text x="{sx(xv):.1f}" y="{h - pad_b + 16}" text-anchor="middle">{y_fmt.format(xv) if diag else int(round(xv))}</text>')
    out.append(f'<text x="{(pad_l + w - pad_r) / 2:.0f}" y="{h - 4}" text-anchor="middle">{_esc(x_label)}</text>')
    if diag:
        out.append(f'<line x1="{sx(x0):.1f}" y1="{sy(y0):.1f}" x2="{sx(x1):.1f}" y2="{sy(y1):.1f}" stroke="var(--text-secondary)" stroke-dasharray="4 4"/>')
    if ref_y is not None:
        out.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{sy(ref_y):.1f}" y2="{sy(ref_y):.1f}" stroke="var(--text-secondary)" stroke-dasharray="4 4"/>')
        out.append(f'<text x="{pad_l + 6}" y="{sy(ref_y) + 14:.1f}">target {y_fmt.format(ref_y)}</text>')
    if marker_x is not None:
        out.append(f'<line x1="{sx(marker_x):.1f}" x2="{sx(marker_x):.1f}" y1="{pad_t}" y2="{h - pad_b}" stroke="var(--text-primary)" stroke-width="1" stroke-dasharray="2 3"/>')
        out.append(f'<text class="lbl" x="{sx(marker_x) + 5:.1f}" y="{pad_t + 12}">{_esc(marker_text)}</text>')
    for name, s in series.items():
        if not s:
            continue
        col = f"var({SERIES.get(name, '--series-1')})"
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        # invisible wide hit-targets carrying tooltips (sampled)
        step = max(1, len(s) // 60)
        for x, y in s[::step] if not points else s:
            r = 4 if points else 7
            fill = col if points else "transparent"
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{fill}" stroke="var(--surface-1)" stroke-width="{2 if points else 0}">'
                       f'<title>{_esc(LABEL.get(name, name))}\n{x_label}: {y_fmt.format(x) if diag else int(x)}\n{y_label}: {y_fmt.format(y)}</title></circle>')
        lx, ly = s[-1]
        out.append(f'<text class="lbl" x="{sx(lx) + 6:.1f}" y="{sy(ly) + 4:.1f}">{_esc(name.replace("_", " "))}</text>')
    out.append("</svg>")
    return "".join(out)


def legend(names) -> str:
    return '<div class="legend">' + "".join(
        f'<span><span class="sw" style="background:var({SERIES.get(n, "--series-1")})"></span>{_esc(LABEL.get(n, n))}</span>'
        for n in names) + "</div>"


def table(rows: list[list], head: list[str]) -> str:
    h = "".join(f"<th>{_esc(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{_esc('n/a' if c is None else c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def bond_card(v: dict) -> str:
    lo, hi = v["price_interval"]
    span = max(hi - lo, 1e-9)
    pad = span * 0.25
    pos = (v["fair_clean_price"] - (lo - pad)) / (span + 2 * pad) * 100
    u = v["uncertainty"]
    return f"""<div class="card">
<div style="display:flex;justify-content:space-between"><b>{_esc(v['bond_id'])}</b><span class="badge {v['confidence']}">{v['confidence']} confidence</span></div>
<div class="sub">{_esc(v['rating'])} · {_esc(v['sector'])} · {_esc(v['seniority'].title())} · {v['coupon_pct']}% {_esc(v['maturity'])}</div>
<div style="font-size:24px;font-weight:600;margin-top:6px">₹{v['fair_clean_price']:.2f}</div>
<div class="sub">fair value · yield {v['fair_yield_pct']:.2f}%</div>
<div class="range"><i style="left:{pos:.1f}%"></i></div>
<div class="sub">90% range ₹{lo:.2f} – ₹{hi:.2f} &nbsp;(±{v['interval_half_width_bps']:.0f} bps)</div>
<div style="margin-top:6px">{_esc(v['reason'])}</div>
<div class="sub" style="margin-top:4px">market noise {u['aleatoric_bps']:.0f} bps · data gap {u['epistemic_bps']:.0f} bps</div>
</div>"""


def render(metrics: dict, series: dict, cards: list[dict], voi: list[dict], bench: dict) -> str:
    M = metrics
    fv = M.get("fair_value_error_vs_truth_bps", {})
    bl = M["baselines"]
    tiles = [
        (f"{M['coverage']['overall']:.1%}", f"out-of-sample coverage of 90% intervals ({M['setup']['out_of_sample_prints_evaluated']} prints)"),
        (f"{M['coverage']['post_shock']:.1%}", f"coverage after the rate shock (matrix baseline {bl['matrix']['coverage_post_shock']:.1%})")
        if M["coverage"]["post_shock"] is not None else
        (f"{M['interval_score_bps']['engine']:.1f}", f"interval score, lower is better (matrix {bl['matrix']['interval_score_bps']:.1f})"),
        (f"{fv['universe_MAE_all_bonds']:.1f} bps", f"fair-value error vs truth, all bonds (matrix {bl['matrix']['universe_MAE_vs_truth_bps']:.1f})")
        if fv else ("n/a", "fair-value error vs truth: needs truth.npz, which only simulated data has"),
        (f"{M['no_arbitrage']['credit_curve_violations_published']}",
         f"published no-arbitrage violations (vs {M['no_arbitrage']['credit_curve_violations_before_projection']} before projection)"),
    ]
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Illiquid bond valuation report</title><style>{CSS}</style></head><body><div class='viz-root'>",
             "<h1>Illiquid bond valuation — backtest report</h1>",
             f"<div class='sub'>{M['setup']['n_bonds']} bonds · {M['setup']['n_days']} business days · {M['setup']['n_prints']} prints · "
             f"evaluation days {M['setup']['evaluation_days'][0]}–{M['setup']['evaluation_days'][1]} (strictly out of sample)" + (f" · rate shock on day {M['setup']['shock_day']}" if M['setup']['shock_day'] is not None else "") + "</div>",
             "<div class='tiles'>" + "".join(f"<div class='tile'><div class='v'>{v}</div><div class='k'>{_esc(k)}</div></div>" for v, k in tiles) + "</div>"]

    # rolling coverage
    roll = {k: v for k, v in series["rolling"].items() if k in SERIES}  # 3 validated hues; rest in tables
    parts.append("<h2>Does the 90% interval stay honest through a regime shift?</h2>")
    parts.append("<div class='sub'>Rolling coverage over the last 300 genuine out-of-sample prints (same rows for every method). Vanilla split conformal, hand-built or MAPIE, freezes its width at calibration time and under-covers after the shock; adaptive conformal recovers within days.</div>")
    parts.append(legend(roll.keys()))
    parts.append(line_chart(roll, y_label="rolling coverage", x_label="business day", ref_y=M["setup"]["coverage_target"],
                            marker_x=M["setup"]["shock_day"], marker_text="rate + credit shock", y_fmt="{:.2f}"))
    parts.append(table([[LABEL[k], v] for k, v in M["calibration_alarms"].items()],
                       ["Method", "Days with significant under-coverage alarm"]))

    # calibration curve + width by staleness
    cc = series["calibration_curve"]
    parts.append("<h2>Calibration across confidence levels</h2><div class='row'><div>")
    parts.append(line_chart({"engine": [(c["nominal"], c["empirical"]) for c in cc]}, y_label="empirical coverage",
                            x_label="nominal coverage", diag=True, points=True, w=520, h=300))
    parts.append("</div><div>" + table([[c["nominal"], c["empirical"]] for c in cc], ["Nominal", "Empirical"]))
    parts.append("<h2 style='margin-top:18px'>Interval widens with staleness</h2>")
    parts.append(table([[k, f"{v:.1f}"] for k, v in series["width_by_staleness"].items()],
                       ["Days since bond's last trade", "Mean 90% width (bps)"]) + "</div></div>")

    # accuracy
    parts.append("<h2>Fair-value accuracy against the hidden truth (all bonds, every evaluation day)</h2><div class='row'><div>")
    if not fv:
        parts.append("<p class='sub'>Skipped: this data set has no truth.npz. Only simulated markets know the true value.</p>")
    if fv:
        stale = list(fv["universe_MAE_by_staleness"].keys())
        names = [n for n in ["matrix", "last_trade", "mapie_split"] if n in bl]
        rows = [[s, fv["universe_MAE_by_staleness"][s]] + [bl[n]["universe_MAE_by_staleness"].get(s, "") for n in names] for s in stale]
        rows.append(["All bonds", fv["universe_MAE_all_bonds"]] + [bl[n]["universe_MAE_vs_truth_bps"] for n in names])
        parts.append(table(rows, ["Staleness", "Engine MAE (bps)"] + [LABEL[n].split(" +")[0] for n in names]))
        parts.append("</div><div>" + table([[k, v] for k, v in M["ablation_universe_MAE_vs_truth_bps"].items()],
                                           ["Layers (cumulative)", "MAE vs truth (bps)"]))
    parts.append("</div></div>")

    parts.append("<h2>Interval quality on out-of-sample prints</h2>")
    parts.append(table([["Engine", M["coverage"]["pre_shock"], M["coverage"]["post_shock"], M["interval_width_bps"]["mean"], M["interval_score_bps"]["engine"]]] +
                       [[LABEL[k], v["coverage_pre_shock"], v["coverage_post_shock"], v["interval_width_bps"], v["interval_score_bps"]] for k, v in bl.items()],
                       ["Method", "Coverage pre-shock", "Coverage post-shock", "Mean width (bps)", "Interval score (lower = better)"]))
    parts.append(table([[k, v] for k, v in M["coverage"]["by_rating_bucket"].items()], ["Rating bucket (Mondrian)", "Coverage"]))

    parts.append("<h2>Robustness to bad prints</h2>")
    parts.append(table([[k, v] for k, v in M["print_filter"].items()], ["Print filter", "Value"]))

    parts.append("<h2>Investor view: sample bond cards</h2><div class='cards'>" + "".join(bond_card(c) for c in cards) + "</div>")

    parts.append("<h2>Where should the desk ask for a quote next? (value of information)</h2>")
    parts.append(table([[v["bond_id"], v["issuer_id"], f"{v['score']:.0f}", v["days_since_trade"] if v["days_since_trade"] is not None else "never",
                         v["neighbours_helped"]] for v in voi],
                       ["Bond", "Issuer", "Uncertainty reduction (bps² × ₹cr)", "Days since trade", "Comparables helped"]))

    parts.append("<h2>Latency</h2>")
    parts.append(table([[k, v] for k, v in bench.items()], ["Benchmark", "Value"]))
    parts.append(f"<h2>Raw metrics</h2><pre style='font-size:11.5px;overflow:auto'>{_esc(json.dumps(M, indent=1))}</pre>")
    parts.append("</div></body></html>")
    return "".join(parts)
