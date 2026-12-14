"""Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation (CSCV).

Reference: Bailey, Borwein, Lopez de Prado, Zhu (2015),
"The Probability of Backtest Overfitting", Journal of Computational Finance.

Idea: split the history into S equal time blocks. For every way of choosing S/2 blocks
as in-sample (IS), the rest is out-of-sample (OOS). Pick the variant that is best on IS and
check where it ranks on OOS. PBO = share of splits where the IS winner lands in the
bottom half on OOS. Low PBO means the selection process generalises.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class PBOResult:
    pbo: float                 # share of splits where the IS-best is below the OOS median
    n_splits: int
    logits: np.ndarray         # logit of the IS-best's relative OOS rank, one per split
    is_best_perf: np.ndarray   # IS score of the IS-best, per split
    oos_of_is_best: np.ndarray # OOS score of the IS-best, per split
    oos_loss_rate: float       # share of splits where the IS-best loses money on OOS

    def summary(self) -> str:
        return (f"splits {self.n_splits} | PBO {self.pbo:.0%} | "
                f"IS-best: mean IS {self.is_best_perf.mean():+.2f} -> mean OOS {self.oos_of_is_best.mean():+.2f} | "
                f"IS-best loses on OOS in {self.oos_loss_rate:.0%} of splits")


def block_matrix(pnl: np.ndarray, n_blocks: int) -> np.ndarray:
    """Turn a (T, N) matrix of per-period PnL for N variants into (n_blocks, N) block sums.

    T rows must be in time order. Blocks are contiguous and as equal as possible.
    """
    pnl = np.asarray(pnl, dtype=float)
    if pnl.ndim != 2:
        raise ValueError("pnl must be 2-D: (periods, variants)")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even number >= 2")
    if pnl.shape[0] < n_blocks:
        raise ValueError("need at least one period per block")
    parts = np.array_split(np.arange(pnl.shape[0]), n_blocks)
    return np.vstack([pnl[idx].sum(axis=0) for idx in parts])


def cscv_pbo(block_scores: np.ndarray, metric=np.sum) -> PBOResult:
    """Run CSCV on an (S, N) matrix: S time blocks x N strategy variants.

    `metric` aggregates the selected blocks into one score per variant (sum of PnL by default;
    pass e.g. a Sharpe function for risk-adjusted selection).
    """
    M = np.asarray(block_scores, dtype=float)
    S, N = M.shape
    if S % 2:
        raise ValueError("number of blocks must be even")
    if N < 2:
        raise ValueError("need at least two variants to measure selection bias")

    logits, is_best, oos_best = [], [], []
    for is_idx in itertools.combinations(range(S), S // 2):
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_score = metric(M[list(is_idx)], axis=0)
        oos_score = metric(M[oos_idx], axis=0)
        best = int(np.argmax(is_score))
        # relative rank of the IS winner among OOS scores, in (0, 1); ties count half
        below = (oos_score < oos_score[best]).sum()
        ties = (oos_score == oos_score[best]).sum() - 1
        w = (below + 0.5 * ties + 1) / (N + 1)
        logits.append(np.log(w / (1 - w)))
        is_best.append(is_score[best])
        oos_best.append(oos_score[best])

    logits = np.array(logits)
    oos_best = np.array(oos_best)
    return PBOResult(
        pbo=float((logits <= 0).mean()),
        n_splits=len(logits),
        logits=logits,
        is_best_perf=np.array(is_best),
        oos_of_is_best=oos_best,
        oos_loss_rate=float((oos_best < 0).mean()),
    )
