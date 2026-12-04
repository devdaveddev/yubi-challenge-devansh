# Engineering log

A record of defects found while building and validating the engine: how each was found, the root cause, the fix, and
how the fix was verified. Every defect listed is guarded by a test, so it cannot silently return.

---

## 1. Over-wide intervals after a large shock (held-out market, seed 23)

**Symptom.** In the held-out robustness run, seed 23 (2x rate shock, about 1.7x credit shock) had an interval score of
**375.6**, against **208.8** for MAPIE CQR. Every other market beat CQR by 15 to 20%. Coverage on seed 23 was normal
(0.906), so the bands were too wide, not too narrow.

**First hypothesis (wrong).** Adaptive conformal (ACI) uses a fixed step size, so after a shock it might stay
over-wide for weeks. If that were the cause, the excess width would be spread over many days.

**Measurement.** The interval score was split into width and miss penalty, by time window and by rating bucket.

| Days | Scored prints | Coverage | Mean width (bps) | Mean Q |
|---|---|---|---|---|
| 320–410 (before shock) | 4,836 | 0.906 | 89 | 1.75 |
| **410–430 (shock + 20 days)** | 1,477 | 0.890 | **1,821** | **32.9** |
| 430–460 | 2,177 | 0.914 | 130 | 2.50 |
| 460–500 | 2,923 | 0.909 | 135 | 2.62 |

The miss penalty was normal (43 bps) and the excess was all width. Looking day by day: rating bucket 2 had
**Q = 905.7 on days 411 and 412 only**, and Q was between 1.6 and 5 on every other day in every bucket. With σ around
27 bps, that is a band about **50,000 bps** wide on 49 scored trades. ACI itself recovered within two days, so the
first hypothesis was wrong.

**Root cause.** When ACI's working miscoverage α_t falls to 0 or below, the exact conformal answer is an infinite
interval. The code published a finite stand-in, `1.5 × max(score in the pool)`. By design the score pool holds
**rejected** bad prints too (`engine.py`: in production an honest surprise cannot be told apart from a bad print, and
leaving surprises out would make bands too narrow when the market moves). So the maximum was set by a single fat-finger
print of about 600σ. The shock caused enough consecutive misses to push α_t below 0, and that one print then set the
band width.

**Fix.** The stand-in is now the pool's weighted 99% quantile (`EngineConfig.conformal_cap_level = 0.99`), falling
back to the maximum only if that is unreachable. The ACI update rule is unchanged. The 0.99 was chosen once, on
reasoning, and was not tuned against results.

**Alternatives considered.**
- *Remove rejected prints from the pool.* Rejected: it would make bands too narrow exactly when the market moves.
- *Floor α_t above 0.* This changes the ACI dynamics and weakens its long-run coverage guarantee. The fix only changes
  what is published once ACI asks for an infinite interval.
- *DtACI / AgACI (several step sizes, aggregated online).* Aimed at slow recovery, which was not the problem here.
  Listed as a next step.

**Verification.**

| | Before | After |
|---|---|---|
| Seed 23 interval score (CQR 208.8) | 375.6 | **160.2** |
| Seed 23 coverage, overall / days 410–430 | 0.906 / 0.890 | 0.906 / 0.891 |
| Seed 23 bucket 2 mean width (bps) | 838 | 125 |
| Seed 7 (development) interval score | 157.64 | 157.64 (unchanged) |
| Test suite | 63 pass | 64 pass |

Regression test: `tests/test_building_blocks.py::test_infinite_interval_stand_in_ignores_a_single_bad_print`. It
puts one 600σ score in a pool of 1,000 normal scores and forces α_t ≤ 0. Q must stay finite and below 10.

**Held-out status.** Seed 23 informed this fix, so it no longer counts as strictly held out. Three **fresh** markets
were added to `robustness.py`, with their settings written down before the fixed engine was run on them:

| Market | Coverage | Post-shock | MAE engine / MAPIE (bps) | Interval score engine / CQR |
|---|---|---|---|---|
| seed 2027: 2.5x rate shock, credit +80 bps, 2x fat fingers | 0.910 | 0.912 | 17.0 / 26.7 | 162 / 217 |
| seed 314: liquidity 0.35x, 2x downgrade rate | 0.905 | 0.902 | 22.6 / 30.8 | 169 / 317 |
| seed 58: shock at 70% of horizon, rate-led | 0.910 | 0.910 | 16.1 / 20.9 | 168 / 198 |

Across all 8 out-of-sample markets: the engine beats MAPIE on accuracy in 8 of 8 (one-sided sign test p = 0.004),
beats MAPIE CQR on interval score in 8 of 8, holds coverage at 0.905–0.913 overall and 0.902–0.912 after the shock,
and publishes 0 no-arbitrage violations.

**Lesson.** A "finite stand-in for infinity" must be robust to the same contamination the pool was designed to
include. A rare code path (α_t ≤ 0) only runs under stress, so it needs its own test.

---

## 2. Defects found in code review

Each has a regression test in `tests/test_review_regressions.py`.

| Defect | Risk it posed | Fix | Test |
|---|---|---|---|
| Rating action dated on a weekend was dropped | A downgrade announced on Saturday never reached the engine | Roll forward to the next business day and count it in the load report | `test_weekend_rating_action_rolls_forward_not_dropped` |
| Same-day rating actions applied out of order | A same-day correction could be overwritten by the action it corrected | Keep file order within a day | `test_same_day_rating_actions_keep_file_order` |
| Unknown reference values (e.g. rating `AA(CE)`) | Bad rows could break loading or be silently mis-mapped | Drop the row and count it in the load report | `test_unknown_reference_values_are_dropped_and_counted` |
| Matured bond in the universe | Crash in valuation and in the no-arbitrage projection | Mark it `matured`; exclude it from projection | `test_matured_bond_does_not_crash_valuation_or_projection` |
| Short junior bond vs a longer senior curve | The junior bond was lifted to a senior constraint that does not exist at its tenor | Constrain only where the senior curve has support | `test_short_junior_bond_is_not_lifted_to_a_longer_senior_curve` |
| Live prints did not move the market factor | The API's live path behaved differently from the backtest | Apply the same clipped-median market move at end of day | `test_live_prints_move_the_market_factor_at_end_of_day` |
| Live prints did not update the conformal pool | Live intervals stopped adapting after deployment | Feed live scores to ACI | `test_live_prints_update_adaptive_conformal` |
| Horizon too short to train | Obscure failure deep in fitting | Fail fast with a clear message | `test_too_short_horizon_fails_fast_with_a_clear_message` |
| Baseline intervals ignored α | The baseline comparison was not like for like at other coverage levels | Calibrate baselines to the requested α | `test_baseline_calibration_follows_alpha` |

---

## 3. Defects found by measurement against a reference

| Defect | How it was found | Fix |
|---|---|---|
| 30/360 broken first period counted directly from settlement | Random-bond parity check against QuantLib 1.38 (`compare/quantlib_parity.py`). Clean-date unit tests had passed. | Street convention: broken period = full period − accrued fraction. Price, accrued and yield now agree to < 1e-12 (accrued < 1e-14, yield < 1e-13). |
| Month-end clamping (Nov-29 → Feb-28) read as an irregular stub | Same parity check | Clamped periods are regular and pay the fixed coupon c/f. The one remaining documented difference: QuantLib's `Thirty360` pays its day-count fraction in clamped periods. |
| No-arbitrage PAV applied to the **total** spread | Walk-forward accuracy fell (16.9 vs 14.1 bps). Residuals showed legitimate liquidity premia being flattened: you cannot short an illiquid bond to arbitrage it. | Project only the credit component (total minus the bond's liquidity premium). Cost well under 1 bp; 0 published violations. |

## 4. Other corrections

- **Scaling of the comparables graph.** The original build was dense O(n²): 8.8 s and 1.3 GB at 5,000 bonds. All
  edges join bonds of the same sector, so the matrix is block-diagonal. Building per sector takes 0.40 s, and a rating
  action rebuilds one sector in 45 ms. `test_sector_blocked_graph_equals_dense_reference` checks that the result
  equals the dense reference exactly.
- **Explainer wording.** The page first said the band contains "the true value" 9 times out of 10. What is actually
  measured is coverage of the **next real trade**, so the wording was corrected.
- **Explainer showcase.** The "thin evidence" example bond first picked had a recent credit event, so its wide band was
  not a pure data gap. Selection is now restricted to bonds with no event variance.

---

## 5. Considered and deferred

| Idea | Why deferred |
|---|---|
| DtACI / AgACI | The seed 23 problem was the cap, not slow ACI recovery. Worth testing for faster post-shock recovery. |
| Asymmetric (skewed) intervals | Credit spreads widen faster than they tighten. Needs separate upper and lower score pools and re-evaluation. |
| Indicative bid-ask band from epistemic σ | A natural product on top of `/voi`. Needs a pricing policy, not just a model. |
| Market-implied watchlist (prints clipping wide for k days running) | Cheap to add on top of the print filter. Needs a precision/recall study against later downgrades. |
