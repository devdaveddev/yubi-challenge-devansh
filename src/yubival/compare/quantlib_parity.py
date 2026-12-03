"""Cross-check our price/yield/accrued math against QuantLib, the industry reference library.

Mapping of conventions (ours -> QuantLib):
  coupon accrual "period fraction" on the bond's day count  -> FixedRateBond with
      ActualActual(ISMA) [ACT/365F bonds] or Thirty360(BondBasis) [30/360 bonds]
      as the coupon day counter (regular coupons = c/f, accrual pro-rata within period)
  discounting (1 + y/f)^(-f t), t on the bond's day count     -> InterestRate(y, dc, Compounded, f)
  unadjusted dates, backward schedule, short first stub, T+0  -> NullCalendar, Unadjusted,
      DateGeneration.Backward, settlementDays=0

Returns max absolute differences, which the test suite asserts are ~1e-10.

One documented convention difference: for 30/360 bonds maturing on day 29-31,
month-end clamping makes some periods "short" (e.g. Nov-29 -> Feb-28). QuantLib's
Thirty360 coupon then pays its day-count fraction (89/360), while we pay the fixed
regular coupon c/f (ICMA practice). Those bonds are excluded from strict parity
and reported separately.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from ..conventions import ACT_365F, THIRTY_360, BondSpec, accrued_interest, clean_from_yield, yield_from_clean


def _ql():
    import QuantLib as ql  # optional dependency, pinned in requirements.lock
    return ql


def ql_bond(spec: BondSpec):
    ql = _ql()
    d = lambda x: ql.Date(x.day, x.month, x.year)  # noqa: E731
    sched = ql.Schedule(d(spec.issue_date), d(spec.maturity), ql.Period(12 // spec.freq, ql.Months), ql.NullCalendar(),
                        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
    coupon_dc = ql.ActualActual(ql.ActualActual.ISMA) if spec.daycount == ACT_365F else ql.Thirty360(ql.Thirty360.BondBasis)
    bond = ql.FixedRateBond(0, 100.0, sched, [spec.coupon], coupon_dc)
    yield_dc = ql.Actual365Fixed() if spec.daycount == ACT_365F else ql.Thirty360(ql.Thirty360.BondBasis)
    return bond, yield_dc


def compare(spec: BondSpec, settle: dt.date, y: float) -> dict:
    ql = _ql()
    bond, ydc = ql_bond(spec)
    s = ql.Date(settle.day, settle.month, settle.year)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly}[spec.freq]
    ql_clean = ql.BondFunctions.cleanPrice(bond, ql.InterestRate(y, ydc, ql.Compounded, freq), s)
    ql_acc = ql.BondFunctions.accruedAmount(bond, s)
    ours_clean = clean_from_yield(spec, settle, y)
    ql_yield = ql.BondFunctions.bondYield(bond, ql.BondPrice(ours_clean, ql.BondPrice.Clean), ydc, ql.Compounded, freq, s,
                                          1e-14, 200, y)
    return {"clean_diff": abs(ql_clean - ours_clean), "accrued_diff": abs(ql_acc - accrued_interest(spec, settle)),
            "yield_diff": abs(ql_yield - yield_from_clean(spec, settle, ours_clean))}


def random_parity_check(n: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    worst = {"clean_diff": 0.0, "accrued_diff": 0.0, "yield_diff": 0.0}
    for i in range(n):
        issue = dt.date(2015, 1, 1) + dt.timedelta(days=int(rng.integers(0, 2500)))
        mat = issue + dt.timedelta(days=int(rng.integers(400, 7300)))
        dc = str(rng.choice([ACT_365F, THIRTY_360]))
        if dc == THIRTY_360 and mat.day > 28:  # documented convention difference, see docstring
            mat = mat.replace(day=28)
        settle = issue + dt.timedelta(days=int(rng.integers(1, (mat - issue).days - 1)))
        spec = BondSpec(f"P{i}", "X", "NBFC", 0, issue, mat, round(float(rng.uniform(0.0, 0.14)), 4),
                        int(rng.choice([1, 2, 4])), dc, 100.0)
        r = compare(spec, settle, float(rng.uniform(0.0, 0.25)))
        for k in worst:
            worst[k] = max(worst[k], r[k])
    return worst
