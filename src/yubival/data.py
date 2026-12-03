"""Market data container and CSV input/output.

The engine only ever reads these four CSVs, so it can be pointed at any
out-of-sample dataset with the same columns:

    bonds.csv        bond_id, issuer_id, sector, seniority, issue_date, maturity,
                     coupon, freq, daycount, issue_size_cr
    ratings.csv      date, issuer_id, rating          (initial ratings + actions)
    gsec_quotes.csv  date, tenor, yield               (benchmark G-sec yields)
    trades.csv       trade_id, date, bond_id, clean_price, size_lakh

Ground truth (only available for synthetic data) lives in truth.npz and is
read by the evaluator, never by the engine.
"""
from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .conventions import BondSpec
from .domain import RATING_INDEX, SECTOR_INDEX, SENIORITY


@dataclass
class Trades:
    trade_id: list[str]
    day: np.ndarray  # int, index into MarketData.dates
    bond: np.ndarray  # int, index into MarketData.bonds
    clean_price: np.ndarray
    size_lakh: np.ndarray

    def __len__(self) -> int:
        return len(self.trade_id)


@dataclass
class MarketData:
    dates: list[dt.date]
    bonds: list[BondSpec]
    issuers: list[str]
    gsec_quotes: list[tuple[np.ndarray, np.ndarray]]  # per day: (tenors, yields)
    rating_actions: list[tuple[int, int, int]]  # (day, issuer_idx, notch), sorted
    trades: Trades

    # Derived per-bond integer arrays, filled in __post_init__.
    def __post_init__(self) -> None:
        self.load_report: dict = {}
        iidx = {iss: i for i, iss in enumerate(self.issuers)}
        self.bond_issuer = np.array([iidx[b.issuer_id] for b in self.bonds])
        self.bond_sector = np.array([SECTOR_INDEX[b.sector] for b in self.bonds])
        self.bond_seniority = np.array([b.seniority for b in self.bonds])
        self.bond_size = np.array([b.issue_size_cr for b in self.bonds])
        self.bond_maturity_ord = np.array([b.maturity.toordinal() for b in self.bonds])
        self.date_ord = np.array([d.toordinal() for d in self.dates])
        self.bond_index = {b.bond_id: i for i, b in enumerate(self.bonds)}

    @property
    def n_days(self) -> int:
        return len(self.dates)

    @property
    def n_bonds(self) -> int:
        return len(self.bonds)

    def remaining_tenor(self, day: int) -> np.ndarray:
        """Remaining years to maturity (ACT/365F) of every bond on `day`."""
        return (self.bond_maturity_ord - self.date_ord[day]) / 365.0


# ----------------------------------------------------------------------------- IO

def _iso(d: dt.date) -> str:
    return d.isoformat()


def write_market(md: MarketData, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bonds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bond_id", "issuer_id", "sector", "seniority", "issue_date", "maturity",
                    "coupon", "freq", "daycount", "issue_size_cr"])
        for b in md.bonds:
            w.writerow([b.bond_id, b.issuer_id, b.sector, SENIORITY[b.seniority], _iso(b.issue_date),
                        _iso(b.maturity), f"{b.coupon:.6f}", b.freq, b.daycount, f"{b.issue_size_cr:.2f}"])
    from .domain import RATINGS
    with open(out / "ratings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "issuer_id", "rating"])
        for day, i, notch in md.rating_actions:
            w.writerow([_iso(md.dates[day]), md.issuers[i], RATINGS[notch]])
    with open(out / "gsec_quotes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "tenor", "yield"])
        for d, (ten, yl) in zip(md.dates, md.gsec_quotes):
            for t, y in zip(ten, yl):
                w.writerow([_iso(d), f"{t:g}", f"{y:.7f}"])
    t = md.trades
    with open(out / "trades.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trade_id", "date", "bond_id", "clean_price", "size_lakh"])
        for k in range(len(t)):
            w.writerow([t.trade_id[k], _iso(md.dates[t.day[k]]), md.bonds[t.bond[k]].bond_id,
                        f"{t.clean_price[k]:.4f}", f"{t.size_lakh[k]:g}"])


def read_market(src: Path) -> MarketData:
    """Load and validate the four CSVs. The trading calendar is the set of G-sec quote dates.

    * Rating actions dated off-calendar (weekend, holiday, or before the first quote) take
      effect on the NEXT calendar day: news is never dropped. Same-day actions keep file order.
    * Trades dated off-calendar, or on unknown bonds, are dropped: re-dating a price would
      change its yield. Bonds or rating rows with unknown reference values are dropped too.
    Every drop is counted in MarketData.load_report, never silently discarded.
    """
    src = Path(src)
    report = {"bonds_dropped_bad_reference": 0, "rating_rows_dropped": 0, "rating_actions_rolled_forward": 0,
              "trades_dropped_off_calendar_or_unknown_bond": 0}
    quotes: dict[dt.date, list[tuple[float, float]]] = {}
    with open(src / "gsec_quotes.csv") as f:
        for r in csv.DictReader(f):
            quotes.setdefault(dt.date.fromisoformat(r["date"]), []).append(
                (float(r["tenor"]), float(r["yield"])))
    dates = sorted(quotes)
    day_of = {d: i for i, d in enumerate(dates)}
    ords = np.array([d.toordinal() for d in dates])
    gsec = [(np.array([q[0] for q in quotes[d]]), np.array([q[1] for q in quotes[d]])) for d in dates]

    bonds: list[BondSpec] = []
    with open(src / "bonds.csv") as f:
        for r in csv.DictReader(f):
            if r["sector"] not in SECTOR_INDEX or r["seniority"] not in SENIORITY:
                report["bonds_dropped_bad_reference"] += 1
                continue
            bonds.append(BondSpec(
                bond_id=r["bond_id"], issuer_id=r["issuer_id"], sector=r["sector"],
                seniority=SENIORITY.index(r["seniority"]),
                issue_date=dt.date.fromisoformat(r["issue_date"]),
                maturity=dt.date.fromisoformat(r["maturity"]),
                coupon=float(r["coupon"]), freq=int(r["freq"]), daycount=r["daycount"],
                issue_size_cr=float(r["issue_size_cr"])))
    issuers = sorted({b.issuer_id for b in bonds})
    iidx = {iss: i for i, iss in enumerate(issuers)}

    actions = []
    with open(src / "ratings.csv") as f:
        for r in csv.DictReader(f):
            d = dt.date.fromisoformat(r["date"])
            if r["issuer_id"] not in iidx or r["rating"] not in RATING_INDEX:
                report["rating_rows_dropped"] += 1
                continue
            day = int(np.searchsorted(ords, d.toordinal(), side="left"))  # next calendar day on/after d
            if day >= len(dates):
                report["rating_rows_dropped"] += 1
                continue
            if d not in day_of and d.toordinal() >= ords[0]:
                report["rating_actions_rolled_forward"] += 1
            actions.append((day, iidx[r["issuer_id"]], RATING_INDEX[r["rating"]]))
    actions.sort(key=lambda a: a[0])  # stable: same-day actions keep file order (last one wins)
    rated = {i for d, i, _ in actions if d == 0}
    if rated != set(range(len(issuers))):
        raise ValueError("ratings.csv must give every issuer a rating on or before the first date")

    bidx = {b.bond_id: i for i, b in enumerate(bonds)}
    tid, tday, tbond, tpx, tsz = [], [], [], [], []
    with open(src / "trades.csv") as f:
        for r in csv.DictReader(f):
            d = dt.date.fromisoformat(r["date"])
            if d not in day_of or r["bond_id"] not in bidx:
                report["trades_dropped_off_calendar_or_unknown_bond"] += 1
                continue
            tid.append(r["trade_id"])
            tday.append(day_of[d])
            tbond.append(bidx[r["bond_id"]])
            try:
                tpx.append(float(r["clean_price"]))
            except ValueError:
                tpx.append(float("nan"))
            tsz.append(float(r["size_lakh"] or 0.0))
    order = np.argsort(np.array(tday), kind="stable")
    trades = Trades([tid[i] for i in order], np.array(tday, int)[order], np.array(tbond, int)[order],
                    np.array(tpx, float)[order], np.array(tsz, float)[order])
    md = MarketData(dates, bonds, issuers, gsec, actions, trades)
    md.load_report = report
    return md
