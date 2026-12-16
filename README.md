# US Natural Gas Storage Monitor

A Python pipeline that tracks US natural gas inventories against their seasonal norm and tests two questions with EIA data:

1. **Do weekly storage surprises move prices?** When the EIA's Thursday storage report shows more (or less) gas than normal for that week, how much does the front-month Henry Hub futures price react on the day?
2. **Does the storage level explain the shape of the futures curve?** The theory of storage says scarce inventories should push prompt gas to a premium over later delivery (backwardation). Does the front-minus-second-month spread fall when storage is above normal?

It also produces a one-page **weekly monitor**: where storage sits against its 5-year range, the latest surprise and where the curve sits historically.

## Data

All data comes from the free [EIA Open Data API](https://www.eia.gov/opendata/):

| Data | EIA series | Frequency |
|---|---|---|
| Lower 48 working gas in underground storage (Bcf) | `NW2_EPG0_SWO_R48_BCF` | Weekly (week ending Friday, released the following Thursday 10:30 ET) |
| NYMEX Henry Hub futures, contract 1 (front month) | `RNGC1` | Daily |
| NYMEX Henry Hub futures, contract 2 (second month) | `RNGC2` | Daily |

The futures series include 20 rows dated on exchange holidays (2014, 2018 and 2019) that only repeat the previous close. These are removed when the data is loaded.

## Method

**Seasonal norm.** Storage has a strong yearly cycle, so each week is compared with the same ISO week in the *previous five years* only (no look-ahead).

**Storage surprise.** `surprise = weekly change - 5-year average change for the same week`. Positive means more gas than normal (bearish).

**Price reaction.** The front-month log return from the close before the report to the close on report day (normally Wednesday to Thursday). The contract 1 series jumps when the front contract expires, so on roll days the return is measured on the contract that became the front month (yesterday's contract 2 to today's contract 1). Expiry is 3 business days before the delivery month, skipping exchange holidays.

**Model 1: surprise and returns.** `return = a + b * surprise`, estimated on all weeks and separately for the injection (Apr to Oct) and withdrawal (Nov to Mar) seasons.

**Model 2: theory of storage.** `log(c1/c2) = a + b * storage deviation from 5-year average + month effects`. Month dummies absorb the curve's own seasonal shape.

Both models use OLS with **HAC (Newey-West) standard errors**, because return volatility varies strongly across seasons and regimes, and the weekly spread is highly persistent (autocorrelated).

## Results

Run the pipeline to generate the latest results in `outputs/`:

- `results.md`: regression tables
- `weekly_monitor.md`: this week's snapshot
- `storage_vs_5yr_range.png`, `surprise_vs_return.png`, `storage_vs_curve_spread.png`: charts
- `events.csv`: the full weekly dataset

### Headline findings

Across 479 weekly storage reports from January 2015 to March 2024, storage levels help explain the shape of the futures curve: each 1% of storage above the 5-year average goes with a front-minus-second-month spread about 0.12 percentage points lower (t = -6.09, p < 0.001), as the theory of storage predicts. Storage surprises, however, show no statistically significant link with the front-month return on report day: the coefficient per +10 Bcf is +0.007% across all weeks (p = 0.83). The injection-season estimate has the expected negative sign (-0.111%, p = 0.13) and the withdrawal-season estimate does not (+0.035%, p = 0.36), but neither can be distinguished from zero. One likely reason is that the 5-year average change is a weak proxy for the analyst consensus that the market trades on.

![Front-minus-second-month futures spread against storage deviation from the 5-year average, with a downward-sloping fit](outputs/storage_vs_curve_spread.png)

![Front-month return on report day against storage surprise, with an almost flat fit](outputs/surprise_vs_return.png)

![Lower 48 working gas in storage over the last three years against its 5-year range and average](outputs/storage_vs_5yr_range.png)

## Limitations

- **Futures prices end on 5 April 2024.** EIA's `RNGC1` and `RNGC2` series stop there, while storage data is still updated. Both regressions therefore stop in spring 2024, and the weekly monitor shows current storage but marks price and curve readings as not available. Extending them needs another futures data source.
- **Surprise is a proxy.** Markets react to the gap against analyst consensus, which is not freely available; the 5-year average change is a rough stand-in, so the true effect is likely understated.
- **Daily closes, not the release moment.** The report lands at 10:30 ET, but the return uses daily settlements, so other news that day adds noise.
- **Calculated roll dates.** Expiry dates come from the contract rule and a calendar of regular exchange holidays, not an official expiry list, so one-off closures are not covered.
- **Holiday release weeks.** Release dates are assumed to be the Thursday after the week ends; when that is not a trading day, the next trading day is used.
- The 5-year norm needs five prior years, so with data from 2010 the tested sample starts around 2015.

## How to run

Requires Python 3.10+.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the package and its dependencies
pip install -r requirements.txt
pip install -e .

# 3. Add your free EIA API key
cp .env.example .env               # Windows: copy .env.example .env
# then open .env and paste your key after EIA_API_KEY=

# 4. Run the tests (synthetic data, no key needed)
pytest

# 5. Run the pipeline
python -m natgas.run               # add --refresh to re-download the latest data
```

## Project structure

```
src/natgas/
  data.py       download and cache EIA series
  features.py   5-year norms, storage surprise, roll-adjusted returns, event table
  models.py     the two HAC regressions
  plots.py      charts
  monitor.py    weekly snapshot
  run.py        runs everything and writes outputs/
tests/
  test_pipeline.py   checks on synthetic data with known answers
```

## Next steps

- Replace the proxy with real consensus estimates if available.
- Add weather (heating degree days) as a demand control.
- Extend the monitor to European gas storage (GIE AGSI+) and the TTF curve.
