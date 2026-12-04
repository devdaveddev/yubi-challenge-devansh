**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** VIT | [Roll Number]  
**GitHub Repository Link:** https://github.com/devdaveddev/yubi-challenge-devansh  
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Most Indian corporate bonds rarely trade but need a daily fair price with an honest range: narrow with recent evidence, wide without, surviving bad prints, downgrades and regime shifts.

## 2. Solution Approach with use case
1. **Ingest** prints and rating actions as spreads over the G-sec curve.
2. **Filter**: reject prints beyond 5σ, clip beyond 2σ, so one print has bounded influence.
3. **Price**: matrix curve + market move + comparable-bond evidence + monotone ML correction, projected onto no-arbitrage credit curves.
4. **Publish** price, 90% range, High/Medium/Low badge, a plain reason ("market noise" vs "data gap") and an attribution waterfall.
5. **VOI**: ranks bonds by rupees of uncertainty one RFQ would remove.

**Trade-offs:**
- Layered, interpretable model over a black box: a risk desk must audit every mark.
- Conformal calibration: coverage without assuming Gaussian errors.

## 3. User Interface Design
- `explainer.html` (at `/`): interactive page from real engine runs: noise-vs-gap price ruler, staleness sliders, manipulation and downgrade demos.
- `report.html`: calibration evidence.
- API: `/bonds/{id}`, `/bonds/{id}/card`, `/voi`, `POST /trades`, `POST /rating-actions`.

## 4. System Architecture & Technical Approach
- **Bond maths:** ACT/365F and 30/360 day counts, matching QuantLib to 1e-12. Newton yield solve with a bracketed fallback.
- **Spread:** PAV-monotone Huber grid + per-bucket market factor + graph signal + HistGBR residual.
  - **Graph:** sparse, sector-blocked comparables; one message-passing round whose denominator is n_eff (effective recent observations).
- **Uncertainty:** σ² = σ_a² + κ²/(prior + n_eff) + ρ²·min(age, 250) + event variance.
  - First term = market noise; the rest = data gap. Fitted by Gaussian maximum likelihood.
- **Calibration:** recency-weighted, per-rating-bucket adaptive conformal (ACI) sets the multiplier Q.
- **Stack:** NumPy, SciPy sparse, scikit-learn; vectorised repricing; block-diagonal graph costs Σn_s², not n².

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (64 tests):**
- No credit-curve inversion by tenor or seniority: 0 published violations (4,336 raw).
- One print moves a mark by at most 2·k_clip·σ + 2·η·c_mkt.
- A downgrade never raises a price or shrinks a range.
- Duplicate, unsolvable and replayed prints change nothing.
- Bitwise-deterministic fits.

**Edge cases:** weekend/same-day rating actions, matured bonds, unknown ratings, short history, fat fingers.

**Concurrency:** single-process API, one lock, serialised updates.

## 6. Empirical Benchmarks & Performance Metrics
**Setup:**
- Synthetic market, known truth: 516 bonds, 500 days, 26,156 prints, ~1.3% bad, shock on day 410.
- Walk-forward: train days 0–260, score days 320–500 (10,504 genuine prints, same rows for all models).
- Ryzen 5 5500U, Python 3.12.

| Seed 7 | Engine | MAPIE CQR | Matrix |
|---|---|---|---|
| 90% coverage, post-shock | **0.910** | 0.786 | — |
| MAE vs truth (bps) | **17.2** | 21.4 | 37.7 |
| Interval score | **157.6** | 181.7 | 223.2 |

**Badge MAE:** High 13.5, Medium 17.7, Low 26.8 bps.

**8 out-of-sample markets:** beats MAPIE accuracy 8/8 (sign test p = 0.004) and CQR interval score 8/8; coverage 0.905–0.913.

**Latency:** reprice 516 bonds 16 ms; valuation p99 0.75 ms; yield solve p50 117 µs; pipeline ~55 s.

## 7. Trade-Off Analysis & Scalability Limits
**Trade-offs:**
- Clipped message passing, not a GNN: bounded, auditable influence.
- Pickled state, not a database: simple, deterministic, no event-sourced recovery.

**At 10× (5k bonds, 260k prints):**
- Per-print Python yield solve (~31 s) and per-issuer projection loop: vectorise with Numba.
- Single lock: sector-sharded workers behind a trade stream, event log + snapshots.
- Graph already scales: 0.40 s at 5k bonds (dense: 8.8 s, 1.3 GB).

## 8. AI Assistance Audit Log
**Tools:** Kimi 2.5 (code); Qwen and [Gemma/Gemini], custom open-weights models run locally (planning, research); Claude Opus 5.5 via Claude Code (final phase: optimisation, evaluation, UI, docs).

**Flawed AI output, diagnosed and fixed:**
1. **Day-count conventions** (`conventions.py`): random-bond parity against QuantLib 1.38 exposed two bugs: the 30/360 broken first period was counted from settlement instead of *full period − accrued*, and month-end clamping (Nov-29 → Feb-28) was misread as an irregular stub. Fixed; price, accrued and yield now agree to < 1e-12.
2. **No-arbitrage** (`arbitrage.py`): PAV on the *total* spread removed inversions but raised error (16.9 vs 14.1 bps) by flattening legitimate liquidity premia. Now only the credit component is projected (< 1 bp cost, 0 violations).
3. **Conformal cap** (`conformal.py`): an infinite interval was replaced by 1.5 × max score. Seed 23 scored 376 vs CQR's 209 with fine coverage; Claude first blamed slow ACI recovery. Per-day analysis showed Q = 906 on two days, set by one rejected fat-finger print kept in the pool. A weighted 99% quantile fixed it (160), confirmed on three fresh markets.

Full log: `docs/ENGINEERING_LOG.md`
