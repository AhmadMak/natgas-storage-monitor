"""Weekly one-page snapshot: where storage, the latest surprise and the curve sit today."""
from __future__ import annotations

import pandas as pd


def _pct_rank(series: pd.Series, value: float) -> float:
    s = series.dropna()
    return float((s <= value).mean() * 100) if len(s) else float("nan")


def _ordinal(x: float) -> str:
    n = int(round(x))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def weekly_snapshot(feats: pd.DataFrame, events: pd.DataFrame) -> str:
    last = feats.dropna(subset=["avg5"]).iloc[-1]
    week = feats.dropna(subset=["avg5"]).index[-1]
    ev = events.iloc[-1]
    # Prices can lag storage (EIA's futures series end on 5 Apr 2024). Only show
    # a price and curve reading if it belongs to the same report as the storage data.
    has_price = events.index[-1] == week
    dev_rank = _pct_rank(feats["deviation_pct"], last["deviation_pct"])
    spread_rank = _pct_rank(events["spread"], ev["spread"])
    surprise_word = "bearish (more gas than normal)" if last["surprise"] > 0 else "bullish (less gas than normal)"
    curve_word = "backwardation" if ev["spread"] > 0 else "contango"

    lines = [
        f"# Weekly natural gas storage monitor: week ending {week:%d %b %Y}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Working gas in storage | {last['storage']:,.0f} Bcf |",
        f"| 5-year average for this week | {last['avg5']:,.0f} Bcf |",
        f"| Deviation from 5-year average | {last['deviation_bcf']:+,.0f} Bcf ({last['deviation_pct']*100:+.1f}%) |",
        f"| 5-year range for this week | {last['min5']:,.0f} to {last['max5']:,.0f} Bcf |",
        f"| Weekly change | {last['change']:+,.0f} Bcf (5-year average {last['change_avg5']:+,.0f} Bcf) |",
        f"| Storage surprise | {last['surprise']:+,.0f} Bcf, {surprise_word} |",
    ]
    if has_price:
        lines += [
            f"| Front-month price on report day ({ev['price_date']:%d %b %Y}) | ${ev['c1']:.3f}/MMBtu, {ev['ret']*100:+.2f}% |",
            f"| Front vs second month | {ev['spread']*100:+.2f}% ({curve_word}) |",
        ]
    else:
        lines += ["| Front-month price on report day | not available |",
                  "| Front vs second month | not available |"]

    ranks = f"Storage deviation sits at the {_ordinal(dev_rank)} percentile of all weeks since the sample began"
    ranks += f"; the curve spread sits at the {_ordinal(spread_rank)} percentile." if has_price else "."
    lines += ["", ranks, ""]
    if not has_price:
        lines += [f"No futures prices are available for this report: the latest report with price data was "
                  f"released on {ev['release_date']:%d %b %Y}.", ""]
    lines += [
        "Surprise is measured against the 5-year average change, a proxy for the analyst consensus "
        "the market actually trades on.",
    ]
    return "\n".join(lines)
