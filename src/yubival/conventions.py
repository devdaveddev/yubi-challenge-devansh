"""Fixed-income conventions: day counts, coupon schedules, price <-> yield.

Indian corporate bonds are quoted on a clean-price basis and (per the SEBI
2016 circular) yields are computed XIRR-style: cash flows are discounted with
annual compounding on ACT/365 year fractions. We implement the general form

    dirty(y) = sum_k CF_k * (1 + y/f) ** (-f * t_k)

where t_k is the year fraction (bond's day-count) from settlement to the k-th
payment and f is the compounding frequency (f=1 reproduces the SEBI XIRR
convention). Everything here is pure, deterministic float64 math.
"""
from __future__ import annotations

import calendar
import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

ACT_365F = "ACT/365F"
THIRTY_360 = "30/360"
ACT_ACT = "ACT/ACT"
DAYCOUNTS = (ACT_365F, THIRTY_360, ACT_ACT)

FACE = 100.0


def _days_in_year(y: int) -> int:
    return 366 if calendar.isleap(y) else 365


def year_fraction(d1: dt.date, d2: dt.date, dc: str) -> float:
    """Year fraction between two dates under a day-count convention (signed)."""
    if d2 < d1:
        return -year_fraction(d2, d1, dc)
    if dc == ACT_365F:
        return (d2 - d1).days / 365.0
    if dc == THIRTY_360:  # 30/360 US bond basis
        D1 = min(d1.day, 30)
        D2 = d2.day
        if D2 == 31 and D1 == 30:
            D2 = 30
        return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)) / 360.0
    if dc == ACT_ACT:  # ISDA: split by calendar year
        if d1.year == d2.year:
            return (d2 - d1).days / _days_in_year(d1.year)
        yf = (dt.date(d1.year + 1, 1, 1) - d1).days / _days_in_year(d1.year)
        yf += d2.year - d1.year - 1
        yf += (d2 - dt.date(d2.year, 1, 1)).days / _days_in_year(d2.year)
        return yf
    raise ValueError(f"unknown day count {dc!r}")


def add_months(d: dt.date, n: int) -> dt.date:
    """Shift by n months, clamping the day to the target month's length."""
    m = d.month - 1 + n
    y = d.year + m // 12
    m = m % 12 + 1
    return dt.date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def business_days(start: dt.date, n: int) -> list[dt.date]:
    """n consecutive weekdays starting at (or after) `start`."""
    out: list[dt.date] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


@dataclass(frozen=True)
class BondSpec:
    bond_id: str
    issuer_id: str
    sector: str
    seniority: int  # 0 secured, 1 senior unsecured, 2 subordinated
    issue_date: dt.date
    maturity: dt.date
    coupon: float  # annual rate, decimal (0.085 = 8.5%)
    freq: int  # coupons per year: 1, 2 or 4
    daycount: str
    issue_size_cr: float  # issue size in INR crore

    def __post_init__(self) -> None:
        if self.freq not in (1, 2, 4):
            raise ValueError(f"{self.bond_id}: unsupported frequency {self.freq}")
        if self.daycount not in DAYCOUNTS:
            raise ValueError(f"{self.bond_id}: unsupported day count {self.daycount}")
        if self.maturity <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity must follow issue date")
        if not (0.0 <= self.coupon < 1.0):
            raise ValueError(f"{self.bond_id}: coupon out of range")


@dataclass
class Schedule:
    """Coupon schedule generated backward from maturity (short first stub)."""

    spec: BondSpec
    pay_dates: list[dt.date] = field(init=False)
    starts: list[dt.date] = field(init=False)
    amounts: np.ndarray = field(init=False)  # coupon amounts per 100 face

    def __post_init__(self) -> None:
        s = self.spec
        step = 12 // s.freq
        dates: list[dt.date] = []
        k = 0
        while True:
            d = add_months(s.maturity, -k * step)
            if d <= s.issue_date:
                break
            dates.append(d)
            k += 1
        dates.reverse()
        self.pay_dates = dates
        self.starts = [s.issue_date] + dates[:-1]
        regular = FACE * s.coupon / s.freq
        # Every generated period is regular (pays c/f), even when month-end clamping
        # makes its length unusual (e.g. Nov-29 -> Feb-28). Only the first period,
        # which starts at the issue date, can be an irregular stub: it is pro-rated
        # against the notional regular period that would have started it.
        amts = np.full(len(dates), regular)
        nominal_start = add_months(s.maturity, -len(dates) * step)
        if s.issue_date != nominal_start:
            amts[0] = regular * year_fraction(s.issue_date, dates[0], s.daycount) \
                / year_fraction(nominal_start, dates[0], s.daycount)
        self.amounts = amts
        self._pay_ord = np.array([d.toordinal() for d in dates])

    def _next_idx(self, settle: dt.date) -> int:
        if settle >= self.spec.maturity:
            raise ValueError(f"{self.spec.bond_id}: settlement {settle} on/after maturity")
        return int(np.searchsorted(self._pay_ord, settle.toordinal(), side="right"))

    def accrued(self, settle: dt.date) -> float:
        i = self._next_idx(settle)
        st, en = self.starts[i], self.pay_dates[i]
        if settle <= st:
            return 0.0
        dc = self.spec.daycount
        return float(self.amounts[i] * year_fraction(st, settle, dc) / year_fraction(st, en, dc))

    def flows(self, settle: dt.date) -> tuple[np.ndarray, np.ndarray]:
        """(times in years under the bond's day count, cash amounts) after settle."""
        i = self._next_idx(settle)
        dc = self.spec.daycount
        cf = self.amounts[i:].copy()
        cf[-1] += FACE
        # Street convention (matches QuantLib): the broken first period is the full
        # period minus the accrued fraction, so discounting and accrued interest agree
        # even for non-additive day counts such as 30/360.
        st = self.starts[i]
        first = year_fraction(st, self.pay_dates[i], dc) - year_fraction(st, max(st, settle), dc)
        if settle < st:  # only before the first accrual start (not reachable for live bonds)
            first = year_fraction(settle, self.pay_dates[i], dc)
        steps = [year_fraction(a, b, dc) for a, b in zip(self.pay_dates[i:-1], self.pay_dates[i + 1:])]
        t = np.cumsum([first] + steps)
        return t, cf


_SCHEDULE_CACHE: dict[BondSpec, Schedule] = {}


def schedule(spec: BondSpec) -> Schedule:
    sch = _SCHEDULE_CACHE.get(spec)
    if sch is None:
        sch = _SCHEDULE_CACHE[spec] = Schedule(spec)
    return sch


def dirty_from_yield(spec: BondSpec, settle: dt.date, y: float) -> float:
    t, cf = schedule(spec).flows(settle)
    f = spec.freq
    base = 1.0 + y / f
    if base <= 0:
        raise ValueError("yield below -frequency is undefined")
    return float(np.sum(cf * base ** (-f * t)))


def clean_from_yield(spec: BondSpec, settle: dt.date, y: float) -> float:
    return dirty_from_yield(spec, settle, y) - schedule(spec).accrued(settle)


def accrued_interest(spec: BondSpec, settle: dt.date) -> float:
    return schedule(spec).accrued(settle)


def yield_from_clean(spec: BondSpec, settle: dt.date, clean: float,
                     tol: float = 1e-13, max_iter: int = 60) -> float:
    """Solve dirty(y) = clean + accrued. Newton with a bracketed fallback.

    Raises ValueError when no yield in (-0.5, 5.0) reproduces the price
    (e.g. a fat-fingered or negative print)."""
    if not math.isfinite(clean) or clean <= 0:
        raise ValueError("price must be positive and finite")
    sch = schedule(spec)
    t, cf = sch.flows(settle)
    target = clean + sch.accrued(settle)
    f = spec.freq

    def g(y: float) -> float:
        return float(np.sum(cf * (1.0 + y / f) ** (-f * t))) - target

    y = spec.coupon if spec.coupon > 0 else 0.05
    for _ in range(max_iter):
        base = 1.0 + y / f
        if base <= 0.05:
            break
        disc = base ** (-f * t)
        p = float(np.sum(cf * disc)) - target
        dp = float(-np.sum(cf * t * disc / base))
        if dp == 0:
            break
        step = p / dp
        y -= step
        if abs(step) < tol:
            if -0.5 < y < 5.0:
                return y
            break
    lo, hi = -0.5, 5.0
    glo, ghi = g(lo), g(hi)
    if glo * ghi > 0:
        raise ValueError("price not attainable for any yield in (-50%, 500%)")
    return float(brentq(g, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200))


def remaining_tenor(spec: BondSpec, d: dt.date) -> float:
    return (spec.maturity - d).days / 365.0


def modified_duration(spec: BondSpec, settle: dt.date, y: float) -> float:
    t, cf = schedule(spec).flows(settle)
    f = spec.freq
    base = 1.0 + y / f
    disc = base ** (-f * t)
    p = float(np.sum(cf * disc))
    return float(np.sum(cf * t * disc / base)) / p
