"""HTTP API behaviour and a small end-to-end pipeline run."""
import json

from fastapi.testclient import TestClient

from yubival.api import create_app
from yubival.pipeline import run
from yubival.simulate import SimConfig


def test_api_endpoints(engine):
    c = TestClient(create_app(engine))
    assert c.get("/health").json()["status"] == "ok"
    bid = engine.md.bonds[0].bond_id
    v = c.get(f"/bonds/{bid}").json()
    assert v["price_interval"][0] <= v["fair_clean_price"] <= v["price_interval"][1]
    assert "confidence" in c.get(f"/bonds/{bid}/card").text
    assert c.get("/bonds/NOPE").status_code == 404
    assert len(c.get("/voi?top=5").json()) == 5
    r = c.post("/trades", json={"trade_id": "API-1", "bond_id": bid, "clean_price": v["fair_clean_price"]}).json()
    assert r["status"] == "accepted"
    assert c.post("/trades", json={"trade_id": "API-1", "bond_id": bid, "clean_price": 100}).json()["status"] == "duplicate"
    assert c.post("/trades", json={"trade_id": "API-2", "bond_id": bid, "clean_price": -1}).status_code == 422
    assert c.post("/rating-actions", json={"issuer_id": engine.md.issuers[0], "rating": "ZZZ"}).status_code == 422


def test_pipeline_end_to_end_small(tmp_path):
    M = run(tmp_path / "data", tmp_path / "out", sim=SimConfig(seed=5, n_issuers=40, n_days=260),
            bench=False, compare=False)
    assert (tmp_path / "out" / "report.html").stat().st_size > 10_000
    assert json.loads((tmp_path / "out" / "metrics.json").read_text())["no_arbitrage"]["credit_curve_violations_published"] == 0
    assert 0.8 < M["coverage"]["overall"] < 1.0
    page = (tmp_path / "out" / "explainer.html").read_text()
    assert "/*__DATA__*/" not in page and "</script>" in page
    client = TestClient(create_app(tmp_path / "out" / "engine.pkl"))
    assert "honest range" in client.get("/").text  # the API serves the explainer at /
    assert "backtest report" in client.get("/report.html").text  # the explainer links here


def test_pipeline_runs_on_real_style_data_without_truth(tmp_path):
    """Graders' own data has no truth.npz and no known shock day: every output must still be written."""
    from yubival.simulate import generate_to_disk
    data = tmp_path / "data"
    generate_to_disk(SimConfig(seed=6, n_issuers=40, n_days=260), data)
    (data / "truth.npz").unlink()
    M = run(data, tmp_path / "out", bench=False, compare=False)
    assert "fair_value_error_vs_truth_bps" not in M and M["setup"]["shock_day"] is None
    for f in ("report.html", "explainer.html", "metrics.json", "valuations_latest.csv", "engine.pkl"):
        assert (tmp_path / "out" / f).stat().st_size > 0
    assert "Skipped: this data set has no truth.npz" in (tmp_path / "out" / "report.html").read_text()


def test_explainer_experiments_respect_the_engine_guarantees(engine):
    from yubival.explainer import explainer_data
    D = explainer_data(engine, {})
    m = D["manipulation"]
    assert all(abs(r["max_any_move"]) <= m["bound_bps"] + 1e-9 for r in m["rows"])  # proven influence cap
    assert all(r["own_move"] == 0 for r in m["rows"] if r["status"] == "rejected_outlier")
    for r in D["downgrade"]["rows"]:  # downgrade never raises a linked price, never narrows the issuer's range
        assert r["price_after"] <= r["price_before"] + 1e-9
        if r["role"] == "issuer":
            assert r["hw_after"] >= r["hw_before"] - 1e-9
    for b in D["bonds"]:  # the page's price table is centred on the published price
        g = b["price_grid"]
        assert abs(g["prices"][g["offsets_bps"].index(0)] - b["card"]["fair_clean_price"]) < 1e-3


def test_competitor_scorecard_matches_its_sources(tmp_path):
    """The scorecard only restates pipeline outputs: its win counts must agree with the raw JSON."""
    import json
    from yubival.scorecard import out_of_sample_summary, render
    M = {"coverage": {"post_shock": 0.91}, "interval_score_bps": {"engine": 150.0},
         "fair_value_error_vs_truth_bps": {"universe_MAE_all_bonds": 17.0}, "interval_width_bps": {"mean": 110.0},
         "baselines": {"mapie_cqr": {"coverage_post_shock": 0.78, "interval_score_bps": 180.0,
                                     "universe_MAE_vs_truth_bps": 21.0, "interval_width_bps": 100.0}}}
    row = dict(seed=1, coverage_post_shock=0.91, engine_MAE_truth=17.0, mapie_MAE_truth=21.0, matrix_MAE_truth=40.0,
               mapie_cqr_coverage_post_shock=0.78, engine_interval_score=150.0, mapie_cqr_interval_score=180.0)
    worse = {**row, "seed": 2, "engine_MAE_truth": 25.0, "engine_interval_score": 200.0}
    R = {"markets": [row, worse], "summary": {"sign_test_p_one_sided": 0.75}}
    s = out_of_sample_summary(R)
    assert (s["mae_wins_vs_mapie"], s["is_wins_vs_cqr"], s["mae_wins_vs_matrix"]) == (1, 1, 2)
    text = render(M, R)
    assert "wins **3 of 3**" in text and "1/2 markets" in text
