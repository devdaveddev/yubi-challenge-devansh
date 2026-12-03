"""Fixed-income math: exact round trips, known values, edge dates, QuantLib parity."""
import datetime as dt

import numpy as np
import pytest

from yubival.conventions import (ACT_365F, ACT_ACT, THIRTY_360, BondSpec, accrued_interest, add_months,
                                 clean_from_yield, dirty_from_yield, schedule, year_fraction, yield_from_clean)


def bond(dc=ACT_365F, freq=1, coupon=0.085, issue=dt.date(2020, 3, 15), mat=dt.date(2030, 3, 15)):
    return BondSpec("B", "I", "NBFC", 0, issue, mat, coupon, freq, dc, 500.0)


@pytest.mark.parametrize("dc", [ACT_365F, THIRTY_360, ACT_ACT])
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_price_yield_round_trip_is_exact(dc, freq):
    rng = np.random.default_rng(0)
    b = bond(dc, freq)
    for _ in range(50):
        settle = dt.date(2020, 3, 16) + dt.timedelta(days=int(rng.integers(0, 3600)))
        y = float(rng.uniform(-0.02, 0.40))
        assert abs(yield_from_clean(b, settle, clean_from_yield(b, settle, y)) - y) < 1e-11


def test_price_strictly_decreasing_in_yield():
    b, s = bond(), dt.date(2024, 7, 1)
    ys = np.linspace(0.0, 0.3, 61)
    p = [clean_from_yield(b, s, y) for y in ys]
    assert np.all(np.diff(p) < 0)


def test_par_bond_prices_at_par_on_coupon_date():
    # Exact under 30/360 (every period is exactly 1/f years). Under ACT/365F a leap-year
    # period is 366/365 years while the coupon stays c/f, so par is only approximate.
    b = bond(dc=THIRTY_360, coupon=0.09, freq=2)
    assert abs(clean_from_yield(b, dt.date(2025, 3, 15), 0.09) - 100.0) < 1e-10
    assert accrued_interest(b, dt.date(2025, 3, 15)) == 0.0
    assert abs(clean_from_yield(bond(coupon=0.09), dt.date(2025, 3, 15), 0.09) - 100.0) < 0.05


def test_accrued_is_linear_within_period():
    b = bond(freq=2, coupon=0.08)
    a1 = accrued_interest(b, dt.date(2024, 3, 16))
    assert abs(a1 - 4.0 / 184) < 1e-12  # 1 day of a 184-day period of a 4.0 coupon


def test_30_360_known_values():
    assert year_fraction(dt.date(2024, 1, 31), dt.date(2024, 3, 31), THIRTY_360) == 60 / 360
    assert year_fraction(dt.date(2024, 1, 30), dt.date(2024, 2, 29), THIRTY_360) == 29 / 360
    assert year_fraction(dt.date(2023, 12, 1), dt.date(2024, 12, 1), ACT_365F) == 366 / 365
    assert year_fraction(dt.date(2023, 7, 1), dt.date(2024, 7, 1), ACT_ACT) == pytest.approx(
        184 / 365 + 182 / 366, abs=1e-15)


def test_month_end_clamping_and_regular_coupons():
    assert add_months(dt.date(2024, 1, 31), 1) == dt.date(2024, 2, 29)
    b = bond(freq=4, issue=dt.date(2019, 11, 29), mat=dt.date(2024, 11, 29))
    sch = schedule(b)
    assert np.allclose(sch.amounts, 100 * 0.085 / 4)  # Feb-28 periods are still regular


def test_short_first_stub_is_prorated():
    b = bond(freq=1, issue=dt.date(2024, 9, 15), mat=dt.date(2030, 3, 15))
    sch = schedule(b)
    assert sch.amounts[0] == pytest.approx(8.5 * 181 / 365, rel=1e-12)
    assert np.allclose(sch.amounts[1:], 8.5)


@pytest.mark.parametrize("px", [0.0, -5.0, float("nan"), float("inf"), 1e-9, 1e9])
def test_garbage_prices_raise_not_crash(px):
    with pytest.raises(ValueError):
        yield_from_clean(bond(), dt.date(2024, 7, 1), px)


def test_settlement_on_or_after_maturity_raises():
    with pytest.raises(ValueError):
        dirty_from_yield(bond(), dt.date(2030, 3, 15), 0.08)


def test_invalid_bond_spec_rejected():
    with pytest.raises(ValueError):
        BondSpec("B", "I", "NBFC", 0, dt.date(2020, 1, 1), dt.date(2019, 1, 1), 0.08, 1, ACT_365F, 1.0)
    with pytest.raises(ValueError):
        BondSpec("B", "I", "NBFC", 0, dt.date(2020, 1, 1), dt.date(2025, 1, 1), 0.08, 3, ACT_365F, 1.0)


def test_exact_parity_with_quantlib():
    pytest.importorskip("QuantLib")
    from yubival.compare.quantlib_parity import random_parity_check
    worst = random_parity_check(n=400, seed=11)
    assert worst["clean_diff"] < 1e-9
    assert worst["accrued_diff"] < 1e-10
    assert worst["yield_diff"] < 1e-10
