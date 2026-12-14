"""Monte Carlo of trade order: what drawdown should I expect from this trade distribution?

A live drawdown deeper than the worst ~5% of simulated paths is a signal that something
structural changed — not ordinary variance.
"""
from __future__ import annotations

import numpy as np


def drawdown_distribution(trade_pnl, n_paths: int = 10_000, seed: int = 0, bootstrap: bool = True) -> np.ndarray:
    """Max drawdown per simulated path (positive numbers, in PnL units).

    bootstrap=True resamples trades with replacement (also varies the mix);
    bootstrap=False only shuffles the order.
    """
    p = np.asarray(trade_pnl, dtype=float)
    if p.size == 0:
        raise ValueError("no trades")
    rng = np.random.default_rng(seed)
    dds = np.empty(n_paths)
    for i in range(n_paths):
        path = rng.choice(p, size=p.size, replace=True) if bootstrap else rng.permutation(p)
        eq = np.cumsum(path)
        dds[i] = np.max(np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq)
    return dds


def stop_review_threshold(trade_pnl, quantile: float = 0.95, **kw) -> float:
    """Drawdown level that should trigger a strategy review."""
    return float(np.quantile(drawdown_distribution(trade_pnl, **kw), quantile))
