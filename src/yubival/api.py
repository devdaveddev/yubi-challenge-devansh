"""HTTP API over a fitted engine.

  GET  /health
  GET  /bonds/{bond_id}           JSON valuation (price, interval, attribution, uncertainty split)
  GET  /bonds/{bond_id}/card      investor-facing HTML confidence card
  GET  /voi?top=10                where a fresh quote would cut uncertainty most
  POST /trades                    ingest a live print; marks update immediately
  POST /rating-actions            apply a rating action (contagion + downgrade floor)

A single lock serialises writes. Reads use the cached snapshot, which is
rebuilt after each write.
"""
from __future__ import annotations

import pickle
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .domain import RATING_INDEX
from .report import CSS, bond_card
from .valuation import value_bond
from .voi import value_of_information


class TradeIn(BaseModel):
    trade_id: str
    bond_id: str
    clean_price: float = Field(gt=0)


class RatingIn(BaseModel):
    issuer_id: str
    rating: str


def create_app(engine_or_path) -> FastAPI:
    engine = engine_or_path
    explainer = None  # the newcomer page written next to engine.pkl by the pipeline
    if isinstance(engine_or_path, (str, Path)):
        explainer = Path(engine_or_path).with_name("explainer.html")
        with open(engine_or_path, "rb") as f:
            engine = pickle.load(f)
    lock = threading.Lock()
    app = FastAPI(title="Illiquid bond valuation", version="1.0")

    def _bond(bond_id: str) -> int:
        b = engine.md.bond_index.get(bond_id)
        if b is None:
            raise HTTPException(404, f"unknown bond {bond_id}")
        return b

    @app.get("/", response_class=HTMLResponse)
    def home():
        if explainer is not None and explainer.exists():
            return explainer.read_text(encoding="utf-8")
        return "<p>Run <code>python -m yubival run</code> to build the explainer, or see <a href='/docs'>/docs</a>.</p>"

    @app.get("/report.html", response_class=HTMLResponse)
    def report():
        page = explainer.with_name("report.html") if explainer is not None else None
        if page is None or not page.exists():
            raise HTTPException(404, "run `python -m yubival run` to build the report")
        return page.read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"status": "ok", "as_of": engine.md.dates[engine.day].isoformat(), "bonds": engine.md.n_bonds}

    @app.get("/bonds/{bond_id}")
    def bond(bond_id: str):
        with lock:
            v = value_bond(engine, _bond(bond_id))
        if v["status"] != "live":
            raise HTTPException(409, f"{bond_id} has matured on {v['maturity']}")
        return v

    @app.get("/bonds/{bond_id}/card", response_class=HTMLResponse)
    def card(bond_id: str):
        with lock:
            v = value_bond(engine, _bond(bond_id))
        if v["status"] != "live":
            raise HTTPException(409, f"{bond_id} has matured")
        return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body><div class='viz-root' style='max-width:420px'>{bond_card(v)}</div></body></html>"

    @app.get("/voi")
    def voi(top: int = 10):
        with lock:
            return value_of_information(engine, top=max(1, min(top, 100)))

    @app.post("/trades")
    def trade(t: TradeIn):
        with lock:
            b = _bond(t.bond_id)
            before = value_bond(engine, b)
            if before["status"] != "live":
                raise HTTPException(409, f"{t.bond_id} has matured")
            status = engine.ingest_trade(t.trade_id, t.bond_id, t.clean_price)
            after = value_bond(engine, b)
        return {"status": status, "fair_price_before": before["fair_clean_price"],
                "fair_price_after": after["fair_clean_price"],
                "interval_after": after["price_interval"], "confidence_after": after["confidence"]}

    @app.post("/rating-actions")
    def rating(r: RatingIn):
        if r.rating not in RATING_INDEX:
            raise HTTPException(422, f"unknown rating {r.rating}")
        try:
            i = engine.md.issuers.index(r.issuer_id)
        except ValueError:
            raise HTTPException(404, f"unknown issuer {r.issuer_id}")
        with lock:
            engine.apply_rating_action(i, RATING_INDEX[r.rating])
        return {"status": "applied"}

    return app
