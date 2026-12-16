"""Stage 1: look at S&P 500 daily log returns before modelling them.

Run from the project folder:  python scripts/01_explore_returns.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # lets Python find the src/ folder

import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.data import load_prices
from src.returns import log_returns

returns = 100 * log_returns(load_prices())  # in percent
mean, std = returns.mean(), returns.std()

# --- Numbers -----------------------------------------------------------
print(f"Days: {len(returns)}, {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}")
print(f"Mean {mean:.3f}%   Std {std:.3f}%   Kurtosis {stats.kurtosis(returns, fisher=False):.1f} (normal = 3)")
print("\nFive worst days (log return, simple return):")
for date, r in returns.nsmallest(5).items():
    print(f"  {date:%Y-%m-%d}  {r:6.2f}%  {100 * (np.exp(r / 100) - 1):6.2f}%")

print("\nDays further than k standard deviations from the mean:")
distance = (returns - mean).abs() / std
for k in (1, 2, 3, 4, 5):
    expected = 2 * stats.norm.sf(k) * len(returns)
    print(f"  k={k}: actual {(distance > k).sum():5d}   normal predicts {expected:8.3f}")

big = distance > 2
after_big = big.shift(1, fill_value=False)
print(f"\nChance of a >2 std day: any day {big.mean():.1%}, the day after one {big[after_big].mean():.1%}")
print(f"Lag-1 autocorrelation: returns {returns.autocorr(1):.2f}, absolute returns {returns.abs().autocorr(1):.2f}")

# --- Plots -------------------------------------------------------------
plots = ROOT / "plots"
plots.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(returns.index, returns, linewidth=0.6)
ax.set(title="S&P 500 daily log returns", ylabel="Return (%)")
fig.tight_layout()
fig.savefig(plots / "01_returns.png", dpi=150)

x = np.linspace(returns.min(), returns.max(), 500)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax in axes:
    ax.hist(returns, bins=120, density=True, alpha=0.6, label="Actual returns")
    ax.plot(x, stats.norm.pdf(x, mean, std), color="black", label="Normal curve")
    ax.set(xlabel="Return (%)", ylabel="Density")
axes[0].set_title("Whole distribution")
axes[0].legend()
axes[1].set_title("Left tail, zoomed in")
axes[1].set(xlim=(returns.min() - 0.5, -3), ylim=(0, 0.03))
fig.tight_layout()
fig.savefig(plots / "01_histogram.png", dpi=150)
print(f"\nPlots saved in {plots}")
