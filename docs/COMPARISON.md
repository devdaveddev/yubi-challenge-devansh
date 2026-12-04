# How this compares with existing tools

## 1. Industry evaluated-pricing services (design comparison)

We cannot run these services. This comparison is drawn from their public methodology documents, cited inline.

| | Bloomberg BVAL | ICE CEP / end-of-day evaluations | CRISIL / ICRA (SEBI-mandated valuers for Indian MFs) | **This engine** |
|---|---|---|---|---|
| Core method for non-traded bonds | "Observed Comparables": comparable bonds, issuer and sector curves | System + human evaluators on comparables and curves | Waterfall: VWAY of primary/secondary trades → benchmark rating×tenor matrix + similar-issuer adjustment → polling | Matrix grid → market factor → **comparable-bond graph** → monotone ML correction → credit-curve no-arb |
| What the "confidence" output is | **BVAL Score 1–10**: amount and consistency of inputs. Bloomberg: *"not a statement of accuracy … or an indicator of confidence in the BVAL Price"*; max 5 without direct observations | Evaluator judgement and transparency fields | No statistical band; outlier and liquidity rules decide which trades count | **A 90% price range with measured, guaranteed coverage**, split into *market noise* vs *data gap*, with a one-line reason |
| Calibrated through regime shifts | n/a (score, not a probability) | n/a | n/a | Adaptive conformal: post-shock coverage 0.902–0.912 across 8 out-of-sample markets |
| Manipulated / off-market prints | Filtering and cleansing of contributor data | Evaluator review | Outlier criteria tied to liquidity | 5σ rejection + Huber clip, with a **proven per-print influence bound** |
| Rating action / contagion | Curves update | Evaluator action | Market-event adjustments to similar issuers | Automatic graph contagion + **guarantee**: a downgrade never raises a linked bond's price or narrows its range |
| Tells the desk what to do next | — | — | Polling when data is thin | **Value of information**: ranks bonds where one fresh quote cuts book-wide uncertainty most |
| Cost / openness | Licensed terminal / data feed | Licensed | Licensed (MF industry) | Open code; cold Docker build + run in under 3 min on a laptop |

Sources: Bloomberg BVAL product page and "Demystifying the BVAL Score" (bloomberg.com/professional);
ICE Continuous Evaluated Pricing page (ice.com); CRISIL *Security level valuation for Corporate Bonds* methodology (crisil.com).

**Where they are stronger:** these services see real contributor quotes and trade feeds across
millions of securities, and add human evaluator oversight. Our engine is meant to sit *beside* such a
feed (consuming it as prints), not to replace market data.

## 2. Head-to-head against runnable tools (same data, same rows, same protocol)

All models are scored on **identical rows**: genuine out-of-sample prints chosen by the ground truth (no
model's filter picks them), and the same (day × bond) grid for accuracy against the hidden true value.
All use the same train / calibration / evaluation windows.

| Competitor | What it is |
|---|---|
| Matrix pricing + vanilla conformal | What a desk does by hand: 60-day median spread of rating/sector/tenor peers |
| Last trade + vanilla conformal | Carry the bond's own last print forward |
| **MAPIE split conformal** | Off-the-shelf strong ML: HistGradientBoosting on point-in-time features (last print, issuer's last print, matrix level, staleness, static) + [MAPIE](https://github.com/scikit-learn-contrib/MAPIE) 1.1 split conformal |
| **MAPIE CQR** | Same features, conformalized quantile regression |
| **QuantLib** 1.38 | Reference library for the fixed-income math (parity test, not a valuation competitor) |

Results: see the generated scorecard [output/scorecard.md](../output/scorecard.md) (`python -m yubival.scorecard`),
built from `output/metrics.json` and `output/robustness.json`.

### What QuantLib parity found
Cross-checking against QuantLib caught two real bugs in our first convention code:
(1) for 30/360, the broken first period must be *full period − accrued fraction* (street convention),
not a direct 30/360 count from settlement; (2) month-end clamping (Nov-29 → Feb-28) had been
misread as an irregular stub. After the fixes: clean price, accrued and yield agree to < 1e-12 on 2,000
random bonds. One documented convention difference remains: QuantLib's `Thirty360` coupon pays its
day-count fraction in clamped periods, while we pay the fixed ICMA coupon c/f.

### Honest attribution of our edge over MAPIE
* **Accuracy (~3–6 bps):** the comparable-bond graph and robust state. MAPIE's model sees one issuer
  print; ours pools recency-weighted evidence across the issuer and sector graph.
* **Coverage after the shock (0.89 vs ~0.78):** mostly adaptive conformal (ACI). MAPIE also ships an
  ACI variant (`TimeSeriesRegressor`), so that part is not unique to us. What we add is ACI on
  *per-bond normalised* scores, per rating bucket, with recency weighting, which is why our intervals are
  also the **sharpest by interval score**.
