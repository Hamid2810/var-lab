"""Stages 3-6: backtest the rolling 99% VaR and Expected Shortfall forecasts.

Run from the project folder:  python scripts/03_backtest.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # lets Python find the src/ folder

from src.backtest import christoffersen, kupiec
from src.data import load_prices
from src.returns import log_returns
from src.var import ewma_var, filtered_var, historical_var, normal_es, normal_var

LIMIT = 3.84  # 5% level, chi-squared with 1 degree of freedom

all_returns = 100 * log_returns(load_prices())  # in percent
# Judge every model on the same days: those where the slowest starter has a forecast.
days = filtered_var(all_returns).dropna().index
returns = all_returns.loc[days]

print("VaR: right number of breaches, and no bunching?")
models = {
    "Normal": normal_var,
    "Historical": historical_var,
    "EWMA": ewma_var,
    "Filtered": filtered_var,
}
for name, model in models.items():
    var = model(all_returns).loc[days]
    breaches = returns < -var
    print(f"  {name:<10}  breaches {breaches.sum()} (expected {0.01 * len(returns):.0f})")
    for test in (kupiec, christoffersen):
        score = test(breaches)
        print(f"    {test.__name__:<15} {score:6.2f}  {'reject' if score > LIMIT else 'pass'}")

print("\nES: on breach days, were losses as big as forecast? (normal model)")
var = normal_var(all_returns).loc[days]
es = normal_es(all_returns).loc[days]
breaches = returns < -var

forecast = es[breaches].mean()
actual = -returns[breaches].mean()
print(f"  forecast {forecast:.2f}%   actual {actual:.2f}%   ratio {actual / forecast:.2f}")
worse = (-returns[breaches] > es[breaches]).sum()
print(f"  loss was bigger than the ES forecast on {worse} of {breaches.sum()} breach days")
