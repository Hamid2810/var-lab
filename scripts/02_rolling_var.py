"""Stage 2: compare rolling normal and historical 99% VaR forecasts.

Run from the project folder:  python scripts/02_rolling_var.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # lets Python find the src/ folder

import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd

from src.data import load_prices
from src.returns import log_returns
from src.var import historical_var, normal_var

returns = 100 * log_returns(load_prices())  # in percent
forecasts = pd.DataFrame(
    {"Normal": normal_var(returns), "Historical": historical_var(returns)}
).dropna()  # the first 500 days have no forecast
returns = returns.loc[forecasts.index]

print(f"Forecast days: {len(returns)}, from {returns.index[0]:%Y-%m-%d}")
print(f"Expected breaches at 99%: {0.01 * len(returns):.0f}\n")

by_year = {}
for name, var in forecasts.items():
    breaches = returns < -var
    print(f"{name:<10}  breaches {breaches.sum():3d}   rate {breaches.mean():.2%}   average VaR {var.mean():.2f}%")
    by_year[name] = breaches.groupby(breaches.index.year).sum()
print("\nBreaches by year:")
print(pd.DataFrame(by_year).T.to_string())

print("\nVaR forecast on selected days (%):")
for day in ("2008-09-02", "2008-10-01", "2008-10-15", "2008-12-01", "2009-06-01", "2010-06-01"):
    row = forecasts.loc[day]
    print(f"  {day}  normal {row['Normal']:.2f}   historical {row['Historical']:.2f}   return {returns.loc[day]:6.2f}")

plots = ROOT / "plots"
plots.mkdir(exist_ok=True)
period = slice("2007-01-01", "2011-12-31")
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(returns.loc[period], color="grey", linewidth=0.6, label="Daily return")
for name, color in (("Normal", "tab:blue"), ("Historical", "tab:orange")):
    ax.plot(-forecasts[name].loc[period], color=color, label=f"{name} VaR (as a return)")
ax.set(title="99% VaR forecasts from the previous 500 days", ylabel="Return (%)")
ax.legend()
fig.tight_layout()
fig.savefig(plots / "02_rolling_var.png", dpi=150)
print(f"\nPlot saved in {plots}")
