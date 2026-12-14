"""Demo on synthetic data: PBO separates 'best of many random variants' from a real edge.

Run:  python examples/demo.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svt import (TrialLog, block_matrix, cscv_pbo, drawdown_distribution,
                 is_oos_split, stop_review_threshold, summarize)

rng = np.random.default_rng(42)
T, N = 800, 50                                   # 800 periods, 50 parameter variants

# Case 1: every variant is pure noise. The "best" backtest is luck.
noise = rng.normal(0, 1, size=(T, N))
r1 = cscv_pbo(block_matrix(noise, 8))
print("pure noise      ->", r1.summary())

# Case 2: variants share a real edge of different strength, plus noise.
edge = np.linspace(0.0, 0.3, N)                 # variant j earns edge[j] per period on average
real = rng.normal(0, 1, size=(T, N)) + edge
r2 = cscv_pbo(block_matrix(real, 8))
print("real edge       ->", r2.summary())

# IS/OOS on a trade log, with every tried variant counted
times = pd.date_range("2024-01-01", periods=300, freq="2D")
log = TrialLog()
for thr in (1.0, 1.5, 2.0, 2.5):
    pnl = rng.normal(0.2 * thr, 2.0, size=len(times))
    trades = pd.DataFrame({"time": times, "pnl": pnl})
    is_df, _ = is_oos_split(trades, "2025-06-01")
    log.add(f"thr={thr}", {"thr": thr}, summarize(is_df.pnl))
best = log.pick_on_is("is_mean")
print(f"variants tried: {log.n_trials}; chosen on IS: {best['name']} (IS mean {best['is_mean']:+.2f})")

# Monte Carlo: when should a live drawdown trigger a review?
trades = rng.normal(0.3, 2.0, size=120)
dd = drawdown_distribution(trades, n_paths=5000)
print(f"median max drawdown {np.median(dd):.1f}, review threshold (95%) {stop_review_threshold(trades, n_paths=5000):.1f}")
