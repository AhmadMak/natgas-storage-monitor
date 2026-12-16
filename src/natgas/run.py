"""Run the whole pipeline: load data, build features, fit models, save charts and results.

Usage (from the project folder):
    python -m natgas.run              # uses cached data if present, otherwise downloads
    python -m natgas.run --refresh    # re-download the latest data from EIA
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import data, features, models, monitor, plots

OUT_DIR = Path(__file__).resolve().parents[2] / "outputs"


def _fmt_results(results: list[models.RegResult]) -> str:
    lines = ["| Test | N | Coefficient | HAC std err | t-stat | p-value | R-squared |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.name} | {r.n} | {r.coef:.3f} | {r.std_err:.3f} | {r.t_stat:.2f} | "
                     f"{r.p_value:.3f} | {r.r_squared:.3f} |")
    return "\n".join(lines)


def run(storage: pd.Series, prices: pd.DataFrame, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    feats = features.build_storage_features(storage)
    events = features.build_event_table(feats, prices)

    surprise_res = models.surprise_regressions(events)
    spread_res, _ = models.spread_regression(events)

    plots.storage_band(feats, out_dir / "storage_vs_5yr_range.png")
    plots.surprise_scatter(events, out_dir / "surprise_vs_return.png")
    plots.spread_scatter(events, out_dir / "storage_vs_curve_spread.png")

    snapshot = monitor.weekly_snapshot(feats, events)
    (out_dir / "weekly_monitor.md").write_text(snapshot + "\n")

    results_md = "\n".join([
        "# Results",
        "",
        f"Sample: {events.index.min():%b %Y} to {events.index.max():%b %Y}, {len(events)} weekly storage reports "
        f"({int(events['is_roll'].sum())} on contract roll days, roll-adjusted).",
        "",
        "## 1. Storage surprises and the release-day price reaction",
        "Dependent variable: front-month return on report day (%). Regressor: storage surprise (per 10 Bcf).",
        "",
        _fmt_results(surprise_res),
        "",
        "## 2. Theory of storage: inventories and the shape of the curve",
        "Dependent variable: log(c1/c2) x 100. Regressor: storage vs 5-year average (%), with month fixed effects.",
        "",
        _fmt_results([spread_res]),
        "",
        "Standard errors are HAC (Newey-West): 4 lags for returns, 8 lags for the persistent spread.",
    ])
    (out_dir / "results.md").write_text(results_md + "\n")
    events.to_csv(out_dir / "events.csv")

    return {"features": feats, "events": events, "surprise": surprise_res, "spread": spread_res,
            "snapshot": snapshot}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2010-01-01", help="first date to download")
    parser.add_argument("--refresh", action="store_true", help="re-download data from EIA")
    args = parser.parse_args()

    try:
        storage = data.load_storage(args.start, args.refresh)
        prices = data.load_futures(args.start, args.refresh)
    except RuntimeError as err:
        raise SystemExit(f"Error: {err}")
    out = run(storage, prices)

    print(out["snapshot"])
    print()
    print((OUT_DIR / "results.md").read_text())
    print(f"Charts and tables saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
