# Results

Sample: Jan 2015 to Mar 2024, 479 weekly storage reports (45 on contract roll days, roll-adjusted).

## 1. Storage surprises and the release-day price reaction
Dependent variable: front-month return on report day (%). Regressor: storage surprise (per 10 Bcf).

| Test | N | Coefficient | HAC std err | t-stat | p-value | R-squared |
|---|---|---|---|---|---|---|
| Surprise vs release-day return: all weeks | 479 | 0.005 | 0.034 | 0.16 | 0.873 | 0.000 |
| Surprise vs release-day return: injection season (Apr-Oct) | 275 | -0.118 | 0.074 | -1.60 | 0.110 | 0.007 |
| Surprise vs release-day return: withdrawal season (Nov-Mar) | 204 | 0.033 | 0.038 | 0.88 | 0.379 | 0.002 |

## 2. Theory of storage: inventories and the shape of the curve
Dependent variable: log(c1/c2) x 100. Regressor: storage vs 5-year average (%), with month fixed effects.

| Test | N | Coefficient | HAC std err | t-stat | p-value | R-squared |
|---|---|---|---|---|---|---|
| Theory of storage: c1/c2 spread vs storage deviation | 479 | -0.118 | 0.019 | -6.09 | 0.000 | 0.466 |

Standard errors are HAC (Newey-West): 4 lags for returns, 8 lags for the persistent spread.
