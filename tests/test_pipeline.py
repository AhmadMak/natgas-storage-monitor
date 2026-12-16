"""Tests on synthetic data with known answers (no internet or API key needed).

The fake market is built so that:
  * a +10 Bcf storage surprise moves the price by about -1%, and
  * storage 1% above normal lowers the c1/c2 spread by about 0.5 percentage points.
The tests check the pipeline recovers those relationships, has no look-ahead
in the 5-year norm, and removes the artificial jumps at contract rolls.
"""
import numpy as np
import pandas as pd
import pytest

from natgas import data, features, models
from natgas.run import run

RNG = np.random.default_rng(7)
TRUE_RET_PER_10BCF = -0.01
TRUE_SPREAD_PER_PCT = -0.005


@pytest.fixture(scope="module")
def market():
    weeks = pd.date_range("2008-01-04", "2026-12-04", freq="W-FRI")
    doy = weeks.dayofyear.values
    seasonal_change = -90 * np.cos(2 * np.pi * (doy - 20) / 365)  # withdrawals in winter, injections in summer
    surprises = RNG.normal(0, 12, len(weeks))
    changes = seasonal_change + surprises
    storage = pd.Series(2500 + np.cumsum(changes - changes.mean()), index=weeks)

    days = pd.bdate_range("2008-01-01", "2026-12-11")
    noise = RNG.normal(0, 0.02, len(days))
    log_c1 = np.log(3.0) + np.cumsum(noise)
    c1 = pd.Series(np.exp(log_c1), index=days)
    return storage, c1, surprises


def _prices_with_effects(storage, c1_base, feats):
    """Inject the known storage effects into the synthetic prices."""
    c1 = c1_base.copy()
    ev_dates = feats.index + pd.Timedelta(days=6)
    for d, s in zip(ev_dates, feats["surprise"]):
        if np.isnan(s) or d not in c1.index:
            continue
        c1.loc[c1.index >= d] *= np.exp(TRUE_RET_PER_10BCF * s / 10)
    dev = feats["deviation_pct"].reindex(c1.index, method="ffill").fillna(0)
    month_shape = 0.02 * np.sin(2 * np.pi * c1.index.month / 12)
    spread = TRUE_SPREAD_PER_PCT * dev * 100 + month_shape + RNG.normal(0, 0.002, len(c1))
    c2 = c1 * np.exp(-spread)
    return pd.DataFrame({"c1": c1, "c2": c2})


def test_five_year_norm_uses_only_past_years():
    idx = pd.date_range("2015-01-02", "2022-12-30", freq="W-FRI")
    s = pd.Series(idx.year.astype(float), index=idx)  # value = calendar year
    stats = features.five_year_stats(s)
    row = stats.loc[stats.index.year == 2021].iloc[10]
    assert row["avg5"] == pytest.approx(np.mean([2016, 2017, 2018, 2019, 2020]))
    assert stats.loc[stats.index.year < 2020, "avg5"].isna().all()


def test_roll_adjustment_removes_artificial_jumps():
    days = pd.bdate_range("2024-01-01", "2024-06-28")
    c1 = pd.Series(3.0, index=days)
    c2 = pd.Series(3.3, index=days)
    for exp in features.last_trading_days(days[0], days[-1]):
        c1[days > exp] += 0.3   # after each expiry, contract 1 jumps up to the old contract 2
        c2[days > exp] += 0.3
    px = features.roll_adjusted_returns(pd.DataFrame({"c1": c1, "c2": c2}))
    assert px["is_roll"].sum() >= 4
    assert px["ret"].dropna().abs().max() < 1e-9


def test_pipeline_recovers_known_effects(market, tmp_path):
    storage, c1_base, _ = market
    feats = features.build_storage_features(storage)
    prices = _prices_with_effects(storage, c1_base, feats)

    out = run(storage, prices, tmp_path)
    all_weeks = out["surprise"][0]
    assert all_weeks.coef == pytest.approx(TRUE_RET_PER_10BCF * 100, abs=0.25)
    assert all_weeks.p_value < 0.01
    assert out["spread"].coef == pytest.approx(TRUE_SPREAD_PER_PCT * 100, abs=0.1)

    for name in ["storage_vs_5yr_range.png", "surprise_vs_return.png",
                 "storage_vs_curve_spread.png", "weekly_monitor.md", "results.md", "events.csv"]:
        assert (tmp_path / name).exists()


def test_monitor_never_shows_stale_prices(market, tmp_path):
    storage, c1_base, _ = market
    prices = _prices_with_effects(storage, c1_base, features.build_storage_features(storage))

    current = run(storage, prices, tmp_path)["snapshot"]
    assert "/MMBtu" in current and "not available" not in current

    stale = run(storage, prices.loc[:"2024-04-05"], tmp_path)["snapshot"]
    assert "/MMBtu" not in stale
    assert "released on 04 Apr 2024" in stale


@pytest.mark.parametrize("delivery, expiry", [
    ("2024-04-01", "2024-03-26"),  # Good Friday
    ("2016-06-01", "2016-05-26"),  # Memorial Day
    ("2014-12-01", "2014-11-25"),  # Thanksgiving
    ("2024-03-01", "2024-02-27"),  # no holiday
])
def test_expiry_dates_skip_exchange_holidays(delivery, expiry):
    start = pd.Timestamp(delivery) - pd.DateOffset(months=1)
    assert pd.Timestamp(expiry) in features.last_trading_days(start, pd.Timestamp(delivery))


def test_holiday_price_rows_are_dropped():
    days = pd.to_datetime(["2018-11-21", "2018-11-22", "2018-11-23"])  # 22 Nov = Thanksgiving
    prices = pd.DataFrame({"c1": [4.451, 4.451, 4.308], "c2": [4.477, 4.477, 4.3]}, index=days)
    assert list(data.drop_holiday_rows(prices).index) == [days[0], days[2]]
