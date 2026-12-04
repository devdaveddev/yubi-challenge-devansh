# yubi-challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Prices Indian corporate bonds that rarely trade. Every price comes with a 90% range checked against trades the
model never saw, a line-by-line breakdown of where the price comes from, and a proven cap on how far one bad trade
can move any price.

## Run (one command)

Needs Docker and `make`.

```bash
make run     # build image -> generate sample data -> fit -> walk-forward backtest -> compare -> write output/
```

Measured at 166 s from a cold clone, image build included. Then open `output/explainer.html` (interactive) and
`output/report.html` (calibration evidence).

```bash
make test         # 66 unit, edge-case and invariant tests, in Docker
make robustness   # rerun on 8 out-of-sample markets (~8 min)
make serve        # HTTP API on :8000: /, /bonds/{id}, /bonds/{id}/card, /voi, POST /trades, POST /rating-actions, /docs
make local-setup local-run local-test   # same pinned environment without Docker (needs uv)
```

**Your own data.** Put `bonds.csv`, `ratings.csv`, `gsec_quotes.csv` and `trades.csv` in a folder (schemas in
[data.py](src/yubival/data.py)), then:

```bash
docker run --rm -v "$PWD/mydata:/app/data/mine:z" -v "$PWD/output:/app/output:z" yubival:1.0 \
  python -m yubival run --data data/mine
```

Accuracy against the true value needs `truth.npz`, which only simulated markets have; without it that part is
skipped and everything else runs.

| Output | Contents |
|---|---|
| `explainer.html` | Drag staleness and evidence sliders, feed a fake trade, trigger a downgrade. Real engine runs |
| `report.html` | Calibration, accuracy, competitors, bond cards, latency |
| `scorecard.md` | Engine vs matrix, last trade, MAPIE split and MAPIE CQR on identical rows |
| `metrics.json`, `valuations_latest.csv`, `engine.pkl` | Every number; latest marks; fitted engine for `make serve` |

## How it works

```
 trades (sparse, noisy, sometimes manipulated)      G-sec quotes      rating actions
        |                                                |                  |
 [0] state.py        reject >5σ prints, Huber-clip the rest                  |
 [1] base_model.py   matrix grid: rating, sector, seniority, tenor, size  <- curve.py (Nelson-Siegel)
 [2] state.py        market move per rating bucket (clipped median)          |
 [3] graph.py        illiquid bonds borrow signal from comparable bonds  <---+ contagion
 [4] residual_model  monotone gradient boosting for non-linear leftovers
 [6] arbitrage.py    no-arbitrage projection of each issuer's credit curve
        |
 [5a] uncertainty.py σ² = market noise + κ²/(prior + n_eff) + ρ²·staleness + event
 [5b] conformal.py   range = spread ± Q·σ, Q from adaptive conformal per rating bucket
        |
 valuation.py -> price, range, attribution, confidence badge + reason     voi.py -> which bond to quote next
```

[engine.py](src/yubival/engine.py) runs the same daily loop in backtest and live use: mark every bond from
yesterday's information, absorb today's prints, update the conformal pool. Walk-forward split: train on the first
52% of days, conformal burn-in to 64%, evaluate on the rest, with a rate and credit shock at 82%. Ground truth is
read only by `evaluate.py`.

## Invariants (each tested in [tests/](tests/))

| Invariant | Test |
|---|---|
| 90% ranges cover ~90% out of sample, per rating bucket, through the shock | `test_out_of_sample_coverage_near_target` |
| Zero published credit-curve arbitrage across tenor and seniority | `test_zero_published_credit_curve_arbitrage` |
| One bad print moves any fair value by at most 2·k·σ + 2·η·c bps | `test_one_bad_print_moves_any_fair_value…` |
| A downgrade never raises a linked price or narrows the issuer's range | `test_downgrade_never_raises_a_price…` |
| A range never narrows as a bond gets staler | `test_interval_never_narrows…` |
| Attribution sums exactly to the published yield | `test_attribution_sums_exactly…` |
| Price, yield and accrued match QuantLib to 1e-12 | `test_exact_parity_with_quantlib` |
| Duplicate, unsolvable and replayed prints change nothing | `test_unsolvable_and_duplicate…`, `test_trade_is_idempotent_on_replay` |
| Data without a truth file still produces every output | `test_pipeline_runs_on_real_style_data_without_truth` |
| Fits and backtests are bitwise deterministic | `test_fit_and_backtest_are_bitwise_deterministic` |

## Results

Development market (seed 7): post-shock coverage 0.910 (MAPIE CQR 0.786), error vs true value 17.2 bps (matrix
37.7), interval score 157.6 (CQR 181.7). Across 8 out-of-sample markets the engine beats MAPIE on accuracy and CQR
on interval score in 8 of 8 (sign test p = 0.004), with coverage 0.905–0.913. Full tables:
[output/scorecard.md](output/scorecard.md).

## Reproducibility

Base image pinned by digest; every dependency, transitive ones included, pinned with hashes in `requirements.lock`
(`pip install --require-hashes`). Seeds are fixed and hyper-parameters are frozen in
[config.py](src/yubival/config.py).

## More

[SUBMISSION.md](SUBMISSION.md) (write-up) · [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md) (defects found and
fixed) · [docs/COMPARISON.md](docs/COMPARISON.md) (vs BVAL, ICE, CRISIL/ICRA and open-source tools)
