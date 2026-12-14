"""Honest in-sample / out-of-sample evaluation helpers.

Rules the helpers enforce:
- the split date is fixed before results are looked at;
- parameters are chosen on IS only, OOS is evaluated once for the chosen variant;
- every tried variant is counted, so the final result can be discounted for multiple testing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def summarize(pnl: pd.Series) -> dict:
    """Per-trade statistics that matter more than a single total."""
    p = pd.Series(pnl, dtype=float).dropna()
    if p.empty:
        return {"trades": 0}
    wins, losses = p[p > 0], p[p < 0]
    pf = wins.sum() / -losses.sum() if len(losses) else np.inf
    return {
        "trades": int(len(p)),
        "total": float(p.sum()),
        "mean": float(p.mean()),
        "median": float(p.median()),
        "win_rate": float((p > 0).mean()),
        "profit_factor": float(pf),
        "worst": float(p.min()),
        "best": float(p.max()),
    }


def is_oos_split(trades: pd.DataFrame, split: str, time_col: str = "time"):
    """Split a trade log by a fixed date. Returns (is_df, oos_df)."""
    t = pd.to_datetime(trades[time_col])
    cut = pd.Timestamp(split)
    return trades[t < cut], trades[t >= cut]


@dataclass
class TrialLog:
    """Counts every variant you run. Report `n_trials` next to any result."""
    trials: list = field(default_factory=list)

    def add(self, name: str, params: dict, is_stats: dict) -> None:
        self.trials.append({"name": name, **params, **{f"is_{k}": v for k, v in is_stats.items()}})

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.trials)

    def pick_on_is(self, key: str = "is_mean") -> dict:
        """Choose the variant on IS only. OOS must not be part of this choice."""
        if not self.trials:
            raise ValueError("no trials logged")
        return max(self.trials, key=lambda r: r.get(key, -np.inf))
