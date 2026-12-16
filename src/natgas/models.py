"""The two statistical tests.

1. Storage surprise -> price reaction
   ret_release_day = a + b * surprise + error
   Expect b < 0: more gas than normal (positive surprise) is bearish.
   Run on the full sample and separately for injection (Apr-Oct) and
   withdrawal (Nov-Mar) seasons, because the market cares more about
   storage when winter supply is at stake.

2. Theory of storage -> curve shape
   spread = a + b * deviation_pct + month effects + error
   spread = log(c1 / c2). The theory of storage says that when inventories
   are scarce, prompt gas commands a premium over later delivery
   (backwardation). So expect b < 0: storage below normal -> higher spread.
   Month dummies are included because the gas curve has its own seasonal
   shape (e.g. winter contracts trade above autumn ones every year).

Both use OLS with HAC (Newey-West) standard errors, which stay valid when
the errors are heteroskedastic (volatility varies a lot by season and
regime) or autocorrelated (the weekly spread is very persistent).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd
import statsmodels.formula.api as smf


@dataclass
class RegResult:
    name: str
    n: int
    coef: float
    std_err: float
    t_stat: float
    p_value: float
    r_squared: float
    description: str

    def as_dict(self) -> dict:
        return asdict(self)


def _fit(formula: str, data: pd.DataFrame, term: str, lags: int, name: str, description: str):
    model = smf.ols(formula, data=data).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    res = RegResult(
        name=name,
        n=int(model.nobs),
        coef=float(model.params[term]),
        std_err=float(model.bse[term]),
        t_stat=float(model.tvalues[term]),
        p_value=float(model.pvalues[term]),
        r_squared=float(model.rsquared),
        description=description,
    )
    return res, model


def surprise_regressions(events: pd.DataFrame, hac_lags: int = 4) -> list[RegResult]:
    """Release-day return (in %) on the storage surprise (in 10 Bcf units)."""
    d = events.assign(ret_pct=events["ret"] * 100, surprise_10bcf=events["surprise"] / 10)
    results = []
    for label, subset in [("all weeks", d),
                          ("injection season (Apr-Oct)", d[d["season"] == "injection"]),
                          ("withdrawal season (Nov-Mar)", d[d["season"] == "withdrawal"])]:
        if len(subset) < 30:
            continue
        res, _ = _fit("ret_pct ~ surprise_10bcf", subset, "surprise_10bcf", hac_lags,
                      f"Surprise vs release-day return: {label}",
                      "Coefficient = % change in front-month price per +10 Bcf storage surprise")
        results.append(res)
    return results


def spread_regression(events: pd.DataFrame, hac_lags: int = 8) -> tuple[RegResult, object]:
    """Curve spread (in %) on storage deviation from the 5-year average (in %), with month effects."""
    d = events.assign(spread_pct=events["spread"] * 100, deviation_pct_pts=events["deviation_pct"] * 100)
    return _fit("spread_pct ~ deviation_pct_pts + C(month)", d, "deviation_pct_pts", hac_lags,
                "Theory of storage: c1/c2 spread vs storage deviation",
                "Coefficient = change in log(c1/c2) spread (% points) per 1% of storage above the 5-year average")


def results_table(results: list[RegResult]) -> pd.DataFrame:
    return pd.DataFrame([r.as_dict() for r in results]).set_index("name")
