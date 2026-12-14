"""Control and placebo tests: is the signal better than a comparable random entry?

- Control: at the SAME moment, enter random other instruments with a similar recent move.
  If the signal is not better than the control, the edge is the market regime, not the signal.
- Placebo: the SAME instrument, entered at a random shifted time.
  If the placebo is as good, the edge is the instrument, not the timing.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def matched_controls(
    events: pd.DataFrame,
    universe_returns: pd.DataFrame,
    lookback_col: str,
    tolerance: float,
    k: int = 3,
    seed: int = 0,
) -> pd.DataFrame:
    """For each event (columns: time, symbol, <lookback_col>), sample up to k other symbols
    whose return over the same lookback, at the same time, is within +/- tolerance.

    `universe_returns`: index = time, columns = symbols, values = trailing return used for matching.
    Returns rows (event_id, time, symbol) to be evaluated with the SAME trade rules.
    """
    rng = np.random.default_rng(seed)
    out = []
    for eid, ev in events.reset_index(drop=True).iterrows():
        if ev["time"] not in universe_returns.index:
            continue
        row = universe_returns.loc[ev["time"]].drop(labels=[ev["symbol"]], errors="ignore").dropna()
        pool = row[(row - ev[lookback_col]).abs() <= tolerance]
        if pool.empty:
            continue
        pick = rng.choice(pool.index.to_numpy(), size=min(k, len(pool)), replace=False)
        out += [{"event_id": eid, "time": ev["time"], "symbol": s} for s in pick]
    return pd.DataFrame(out)


def placebo_times(
    events: pd.DataFrame, min_shift_days: int, max_shift_days: int, seed: int = 0
) -> pd.DataFrame:
    """Same symbol, entry moved back by a random number of days in [min, max]."""
    rng = np.random.default_rng(seed)
    shift = rng.integers(min_shift_days, max_shift_days + 1, size=len(events))
    p = events[["time", "symbol"]].copy()
    p["time"] = pd.to_datetime(p["time"]) - pd.to_timedelta(shift, unit="D")
    return p


def compare(signal_pnl, control_pnl, placebo_pnl=None, stat: Callable = np.mean) -> pd.Series:
    """One-line comparison table."""
    d = {"signal": stat(signal_pnl), "control": stat(control_pnl)}
    if placebo_pnl is not None:
        d["placebo"] = stat(placebo_pnl)
    d["signal_minus_control"] = d["signal"] - d["control"]
    return pd.Series(d)
