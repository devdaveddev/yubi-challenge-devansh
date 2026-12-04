# yubi-challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Prices Indian corporate bonds that rarely trade. Each price comes with a **90% range whose coverage is
statistically guaranteed**, an exact **attribution waterfall**, a **"market noise vs. lack of data"**
explanation, and a **provable cap on how far one manipulated print can move any price**.

## Run it (one command)

```bash
make run          # docker build + run: generate data -> fit -> walk-forward backtest -> compare -> report  (~1-2 min)
```

Outputs land in `output/`:

| File | What it is |
|---|---|
| `explainer.html` | **Start here.** Interactive page for newcomers: drag staleness/evidence sliders and watch the range move, feed a fake trade, trigger a downgrade. All numbers come from real engine runs |
| `report.html` | Charts and tables: calibration, accuracy vs truth, competitors, bond cards, value of information, latency |
| `scorecard.md` | Competitor scorecard: engine vs matrix, last trade, MAPIE split and MAPIE CQR on identical rows, plus 8 out-of-sample markets |
| `metrics.json` | Every number in the write-up, machine-readable |
| `valuations_latest.csv` | Latest mark for every bond: price, range, confidence badge, reason |
| `engine.pkl` | Fitted engine, served by `make serve` |

Other entry points:

```bash
make test         # 65 unit / invariant / API tests (in Docker)
make robustness   # rerun on 8 out-of-sample markets (new seeds, 2x shock, rally, thinner + dirtier, bigger), ~8 min
make serve        # HTTP API on :8000  ->  / (explainer), /bonds/{id}, /bonds/{id}/card, /voi, POST /trades, POST /rating-actions
make local-setup local-run local-test   # same pinned env without Docker (uv)
```

To price your own data, put `bonds.csv`, `ratings.csv`, `gsec_quotes.csv` and `trades.csv` in a folder
(schemas in [src/yubival/data.py](src/yubival/data.py)) and run `python -m yubival run --data <folder>`.
Without a `truth.npz`, truth-based metrics are skipped and everything else runs unchanged.

## How it works: seven small layers, each one file

```
            trades (sparse, noisy, sometimes manipulated)         G-sec quotes      rating actions
                 |                                                     |                  |
   [0] state.py         robust filter: reject >5σ, Huber-clip the rest  |                  |
                 |                                                     v                  |
   [1] base_model.py    matrix grid: rating+sector+seniority+tenor+size  <- curve.py (Nelson-Siegel)
   [2] state.py         market factor per rating bucket (clipped median)                  |
   [3] graph.py         comparable-bond graph: illiquid bonds borrow signal from peers <--+ contagion
   [4] residual_model   monotone GBM: non-linear leftovers (liquidity, rating x tenor)
   [6] arbitrage.py     no-arbitrage projection of each issuer's CREDIT curve (PAV)
                 |
   [5a] uncertainty.py  σ² = aleatoric(bucket) + κ²/(prior+n_eff) + ρ²·staleness + event
   [5b] conformal.py    interval = spread ± Q·σ ;  Q = weighted, per-rating-bucket, adaptive (ACI)
                 |
        valuation.py  -> price, range, attribution waterfall, confidence badge + reason
        voi.py        -> "which bond should the desk get a quote on next?"
```

[engine.py](src/yubival/engine.py) composes the layers and runs one identical daily loop in backtest and
live use: **advance clock → mark every bond from yesterday's information → absorb today's prints → update
conformal**.

### Module map (read in this order)

| Module | Responsibility |
|---|---|
| [domain.py](src/yubival/domain.py) | Ratings, sectors, seniority, calibration buckets |
| [conventions.py](src/yubival/conventions.py) | Day counts, schedules, price ↔ yield. **Exact parity with QuantLib** |
| [curve.py](src/yubival/curve.py) | Daily Nelson-Siegel G-sec curve (deterministic τ-grid fit) |
| [data.py](src/yubival/data.py) | CSV inputs → `MarketData`, with validation |
| [simulate.py](src/yubival/simulate.py) | Synthetic market with a **known true fair value** (the only way to measure illiquid accuracy) |
| [base_model.py](src/yubival/base_model.py), [isotonic.py](src/yubival/isotonic.py) | Layer 1: Huber matrix grid, monotone in rating |
| [state.py](src/yubival/state.py) | Layers 0 + 2: robust print update and the influence bound |
| [graph.py](src/yubival/graph.py) | Layer 3: comparable-bond message passing, `n_eff` |
| [residual_model.py](src/yubival/residual_model.py) | Layer 4: monotone GBM correction |
| [uncertainty.py](src/yubival/uncertainty.py) | Layer 5a: aleatoric / epistemic variance model |
| [conformal.py](src/yubival/conformal.py) | Layer 5b: weighted + Mondrian + adaptive conformal |
| [arbitrage.py](src/yubival/arbitrage.py) | Layer 6: credit-curve no-arbitrage projection |
| [engine.py](src/yubival/engine.py) | Composition, daily loop, credit events, fitting (backfitting) |
| [backtest.py](src/yubival/backtest.py) → [evaluate.py](src/yubival/evaluate.py) | Walk-forward replay; scoring on the same rows for every model |
| [baselines.py](src/yubival/baselines.py), [compare/](src/yubival/compare/) | Matrix / last-trade baselines; **MAPIE** and **QuantLib** comparisons |
| [valuation.py](src/yubival/valuation.py), [voi.py](src/yubival/voi.py), [api.py](src/yubival/api.py), [report.py](src/yubival/report.py) | Outputs: explainable marks, value of information, HTTP, HTML |
| [config.py](src/yubival/config.py) | Every hyper-parameter, each with a one-line meaning. Frozen; never tuned on test data |

### Walk-forward protocol (no look-ahead)

`[0, 52%)` train (base grid → backfit graph + GBM → variance model on a held-out tail) ·
`[52%, 64%)` conformal burn-in · `[64%, 100%)` **evaluation**, with a rate + credit shock at 82%. Marks for day
*t* use only information from before *t*. Ground truth is read only by `evaluate.py`.

## Invariants (each one has a test in [tests/](tests/))

| Invariant | How it is guaranteed | Test |
|---|---|---|
| 90% intervals cover ~90% out of sample, per rating bucket, through regime shifts | Weighted Mondrian conformal + ACI | `test_out_of_sample_coverage_near_target`, `test_aci_restores_long_run_coverage…` |
| Zero credit-curve arbitrage (tenor and seniority) | PAV projection + lift | `test_zero_published_credit_curve_arbitrage` |
| Interval never narrows as a bond gets staler | σ² terms monotone in age by construction | `test_interval_never_narrows…` |
| Losing comparables raises epistemic (not aleatoric) uncertainty | κ²/(prior+n_eff) | `test_epistemic_uncertainty_rises…` |
| One bad print moves **any** fair value ≤ 2·k·σ + 2·η·c bps | Huber clip, η≤1, convex graph weights, non-expansive PAV | `test_one_bad_print_moves_any_fair_value…` |
| A downgrade never raises the price of the issuer's bonds or linked peers, and never narrows the issuer's range | Post-projection floor + variance top-up | `test_downgrade_never_raises_a_price…` |
| Matrix + ML layers monotone in rating | PAV grid + `monotonic_cst` | `test_matrix_and_ml_layers_are_monotone_in_rating` |
| Attribution sums exactly to the published yield | Additive construction | `test_attribution_sums_exactly…` |
| Price/yield/accrued match QuantLib to 1e-12 | Street-convention math | `test_exact_parity_with_quantlib` |
| Duplicate / garbage prints change nothing; replay is idempotent | trade-id set, solver guards | `test_unsolvable_and_duplicate…`, `test_trade_is_idempotent_on_replay` |
| Bitwise determinism | Fixed seeds, no early stopping, deterministic NS fit | `test_fit_and_backtest_are_bitwise_deterministic` |

## Generalisation (8 out-of-sample markets, `make robustness`)

| Market | Coverage | Post-shock | MAE engine / MAPIE / matrix (bps) | Interval score engine / CQR |
|---|---|---|---|---|
| seed 11 | 0.908 | 0.907 | 15.5 / 22.3 / 38.1 | 154 / 186 |
| seed 101, 220 issuers | 0.909 | 0.910 | 17.1 / 22.1 / 39.1 | 149 / 178 |
| seed 23, 2x shock † | 0.906 | 0.906 | 16.8 / 23.8 / 41.0 | 160 / 209 |
| seed 42, thin + dirty | 0.913 | 0.910 | 18.9 / 24.7 / 40.3 | 159 / 197 |
| seed 77, rally | 0.909 | 0.907 | 15.3 / 21.9 / 36.9 | 154 / 185 |
| seed 2027, 2.5x shock, 2x fat fingers ‡ | 0.910 | 0.912 | 17.0 / 26.7 / 42.4 | 162 / 217 |
| seed 314, very thin, 2x downgrades ‡ | 0.905 | 0.902 | 22.6 / 30.8 / 46.1 | 169 / 317 |
| seed 58, earlier rate-led shock ‡ | 0.910 | 0.910 | 16.1 / 20.9 / 33.2 | 168 / 198 |

The engine is more accurate than MAPIE in 8 of 8 markets (one-sided sign test p = 0.004) and has a better
interval score than MAPIE CQR in 8 of 8. Coverage holds at 90.5 to 91.3% overall and 90.2 to 91.2% after the shock.

† Seed 23 first scored 376 vs CQR's 209. Diagnosis: for two days after the shock, one bucket's band was about
50,000 bps wide. ACI had asked for an infinite interval, and the finite stand-in was 1.5 x the largest score in the
pool, which was set by a single fat-finger print. The stand-in is now the pool's weighted 99% quantile
(`conformal.py`, regression test `test_infinite_interval_stand_in_ignores_a_single_bad_print`). Because seed 23
informed this fix, it is no longer strictly held out. ‡ These three markets were therefore added, with their settings
fixed before the fixed engine was run on them. Details are in [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md).

## Reproducibility

Base image pinned (`python:3.12.8-slim-bookworm`). Every dependency, transitive ones included, is pinned
**with hashes** in `requirements.lock` (`pip install --require-hashes`). `pyproject.toml` mirrors the top-level pins.
