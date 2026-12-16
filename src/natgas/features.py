"""Turn raw storage and price data into the variables the models use.

Key ideas
---------
* Seasonal norm: gas storage has a strong yearly cycle (injections Apr-Oct,
  withdrawals Nov-Mar), so a raw storage level means little on its own. For
  each week we compare it with the same week in the PREVIOUS five years.
  Only past years are used, so there is no look-ahead bias.
* Storage surprise: this week's change in storage minus the 5-year average
  change for the same week. Positive = more gas than normal (bearish),
  negative = less gas than normal (bullish). This is a proxy: the market
  actually reacts to the gap versus analyst consensus, which is not free data.
* Roll-adjusted returns: the "contract 1" price series jumps when the front
  contract expires and the next one becomes contract 1. Those jumps are not
  real returns, so on roll days we measure the return of the contract that
  became the front month (yesterday's contract 2 -> today's contract 1).
* Curve spread: log(c1 / c2). Positive = backwardation (prompt gas dearer
  than next month), negative = contango.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay

YEARS_IN_NORM = 5


class NymexHolidays(AbstractHolidayCalendar):
    """Regular NYMEX full-day holidays (one-off closures are not included)."""
    rules = [
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


NYMEX_BDAY = CustomBusinessDay(calendar=NymexHolidays())


def _week_of_year(idx: pd.DatetimeIndex) -> pd.Index:
    # ISO week; week 53 (some years) is folded into week 52 so every year has the same weeks.
    weeks = idx.isocalendar().week.astype(int).clip(upper=52)
    return pd.Index(weeks.values, name="week")


def five_year_stats(values: pd.Series, min_years: int = YEARS_IN_NORM) -> pd.DataFrame:
    """For each date, the mean / min / max of the same ISO week over the previous 5 years."""
    df = pd.DataFrame({"value": values.values,
                       "year": values.index.year,
                       "week": _week_of_year(values.index)}, index=values.index)
    # One value per (week, year); if a year has two rows in a week, keep the last.
    table = df.pivot_table(index="week", columns="year", values="value", aggfunc="last")

    means, mins, maxs = [], [], []
    for _, row in df.iterrows():
        prior_years = [y for y in range(int(row.year) - YEARS_IN_NORM, int(row.year)) if y in table.columns]
        hist = table.loc[int(row.week), prior_years].dropna() if prior_years else pd.Series(dtype=float)
        ok = len(hist) >= min_years
        means.append(hist.mean() if ok else np.nan)
        mins.append(hist.min() if ok else np.nan)
        maxs.append(hist.max() if ok else np.nan)
    return pd.DataFrame({"avg5": means, "min5": mins, "max5": maxs}, index=values.index)


def build_storage_features(storage: pd.Series) -> pd.DataFrame:
    """Storage level, weekly change, 5-year norms, deviation and surprise."""
    out = pd.DataFrame({"storage": storage})
    out["change"] = out["storage"].diff()
    # Only use a weekly change when the previous row really is the previous week.
    gap_days = out.index.to_series().diff().dt.days
    out.loc[gap_days != 7, "change"] = np.nan

    level = five_year_stats(out["storage"])
    out[["avg5", "min5", "max5"]] = level.values
    out["change_avg5"] = five_year_stats(out["change"].dropna()).reindex(out.index)["avg5"]

    out["deviation_bcf"] = out["storage"] - out["avg5"]
    out["deviation_pct"] = out["deviation_bcf"] / out["avg5"]
    out["surprise"] = out["change"] - out["change_avg5"]

    out["month"] = out.index.month
    out["season"] = np.where(out["month"].between(4, 10), "injection", "withdrawal")
    return out


def last_trading_days(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """NYMEX Henry Hub expiry dates: 3 business days before the first calendar
    day of each delivery month, skipping exchange holidays."""
    months = pd.date_range(start.to_period("M").to_timestamp(),
                           (end + pd.offsets.MonthBegin(2)).to_period("M").to_timestamp(), freq="MS")
    return [m - 3 * NYMEX_BDAY for m in months]


def roll_adjusted_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns of the front-month contract, corrected for contract rolls."""
    p = prices.sort_index().copy()
    log_c1, log_c2 = np.log(p["c1"]), np.log(p["c2"])
    ret = log_c1 - log_c1.shift(1)

    dates = p.index
    expiries = last_trading_days(dates[0], dates[-1])
    roll_days = set()
    for exp in expiries:
        after = dates[dates > exp]
        if len(after):
            roll_days.add(after[0])
    is_roll = dates.isin(list(roll_days))
    # On a roll day the new contract 1 was yesterday's contract 2.
    ret[is_roll] = (log_c1 - log_c2.shift(1))[is_roll]

    p["ret"] = ret
    p["is_roll"] = is_roll
    p["spread"] = log_c1 - log_c2
    return p


def build_event_table(storage_feats: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """One row per weekly storage report, joined to the price reaction.

    The report for the week ending Friday is released the following Thursday
    (period + 6 days). If that date is not a trading day (holiday weeks), we
    use the next trading day. The reaction is the close-to-close return into
    the release day, i.e. Wednesday close -> Thursday close in a normal week.
    """
    px = roll_adjusted_returns(prices)
    trading_days = px.index

    events = storage_feats.copy()
    events["release_date"] = events.index + pd.Timedelta(days=6)
    pos = trading_days.searchsorted(events["release_date"].values, side="left")
    valid = pos < len(trading_days)
    events = events[valid].copy()
    events["price_date"] = trading_days[pos[valid]]
    # Drop events where the nearest trading day is more than 3 days after the release (data gaps).
    events = events[(events["price_date"] - events["release_date"]).dt.days <= 3]

    joined = px.loc[events["price_date"], ["c1", "c2", "ret", "is_roll", "spread"]]
    joined.index = events.index
    events = pd.concat([events, joined], axis=1)
    return events.dropna(subset=["surprise", "ret", "spread", "deviation_pct"])
