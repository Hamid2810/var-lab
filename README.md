# VaR and Expected Shortfall Backtesting Lab

How well do common Value at Risk (VaR) models hold up on real market data? This
project forecasts one-day 99% VaR for the S&P 500 with four models, then tests
whether the forecasts kept their promise.

## Results

A correct 99% VaR should be breached on about 1% of days: roughly 45 times over
the 4,529 days tested (December 2000 to December 2018).

| Model | Breaches | Kupiec | Christoffersen |
|---|---|---|---|
| Normal, 500-day window | 113 | 72.2 (reject) | 24.9 (reject) |
| Historical simulation, 500-day window | 73 | 14.5 (reject) | 10.6 (reject) |
| EWMA, weight 0.94 | 94 | 40.4 (reject) | 1.7 (pass) |
| Filtered historical simulation | 58 | 3.3 (pass) | 7.3 (reject) |

Scores above 3.84 are rejected at the 5% level. Kupiec tests whether the
*number* of breaches is right. Christoffersen tests whether a breach is more
likely the day after another one.

**No model passed both tests.** Each one got something wrong, and the reasons go
back to two things I saw in the returns before building any model.

**1. Wild days follow wild days (volatility clustering).** The normal and
historical models look back 500 days and treat every day equally, so they were
slow to notice the 2008 crisis. The normal model was breached 28 times that year.
EWMA gives recent days more weight, reacted much faster, and was breached 8 times.

**2. Extreme days happen more than a normal curve says (fat tails).** Over the
full sample, 15 days were more than 5 standard deviations from the mean. A normal
curve predicts about 0.003. This is why EWMA still had too many breaches: it
reacts quickly, but it still assumes normal returns.

**The best model combined both ideas.** Filtered historical simulation uses EWMA
to measure how wild the market is now, and past returns to measure how fat the
tails are. It came closest to the right number of breaches (58 against 45), but
they were still somewhat bunched together.

**When losses went past VaR, they were worse than expected.** On its breach days,
the normal model forecast an average loss (Expected Shortfall) of 2.56%. The
actual average was 3.25%, about 27% larger.

![VaR forecasts through the 2008 crisis](docs/rolling_var.png)

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_explore_returns.py   # fat tails and volatility clustering
python scripts/02_rolling_var.py       # normal vs. historical VaR
python scripts/03_backtest.py          # the results above
python -m pytest
```

Developed with Python 3.14. The price data ships with the `arch` package, so no
download or API key is needed.

## Layout

- `src/data.py`, `src/returns.py`: load prices and compute log returns
- `src/var.py`: VaR and Expected Shortfall forecasts
- `src/backtest.py`: Kupiec, Christoffersen and breach statistics
- `scripts/`: one script per step of the analysis
- `tests/`: small checks, mostly against hand calculations

Each day's forecast uses only earlier returns. The settings (500 days, 0.94) are
common defaults and were not tuned to this data.

## Limitations

- One index and one period, ending in 2018.
- Expected Shortfall is only checked for the normal model, by comparing averages
  rather than with a formal test.
- The Christoffersen test only looks one day back. The EWMA and filtered results
  each rest on just 4 back-to-back breaches, so they are fragile.

## About

A learning project, built step by step with an AI assistant (Claude Code).
