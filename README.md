# strategy-validation-toolkit

Small Python toolkit I use to check whether a trading strategy has a real edge or just a lucky backtest.

Most backtests look good because many variants were tried and the best one was kept. This toolkit makes that visible and measurable.

## What's inside

| Module | What it does |
| --- | --- |
| `svt/pbo.py` | Probability of Backtest Overfitting with CSCV (Bailey, Borwein, López de Prado, Zhu, 2015) |
| `svt/splits.py` | Fixed-date in-sample / out-of-sample split, per-trade statistics, a log that counts every variant tried |
| `svt/controls.py` | Matched control entries (same moment, similar recent move) and placebo entries (same instrument, shifted time) |
| `svt/montecarlo.py` | Max-drawdown distribution from trade order, and a drawdown level that should trigger a review |
| `PROTOCOL_TEMPLATE.md` | Pre-registration template: hypothesis, test and success criteria written before the run |

## Quick start

```bash
pip install -r requirements.txt
python examples/demo.py
pytest -q
```

Demo output on synthetic data (50 variants, 8 blocks, 70 splits):

```
pure noise -> PBO 76% | IS-best: mean IS +45.2 -> mean OOS -6.7 | loses on OOS in 70% of splits
real edge  -> PBO 14% | IS-best: mean IS +131.3 -> mean OOS +84.2 | loses on OOS in 0% of splits
```

When every variant is noise, the "best" backtest is luck and falls apart out of sample. When the variants share a real edge, the in-sample winner stays good.

## How I use it

1. Write the hypothesis and success criteria first (`PROTOCOL_TEMPLATE.md`).
2. Build a PnL matrix: periods × parameter variants, using only data available at decision time.
3. `cscv_pbo(block_matrix(pnl, 8))` — if PBO is high, the selection process doesn't generalise.
4. Choose parameters on in-sample only (`TrialLog.pick_on_is`), then look at out-of-sample once.
5. Compare with matched controls and placebo. If the signal isn't better than a random comparable entry, there's no edge.
6. Forward-test with criteria fixed in advance; use the Monte Carlo drawdown level as the review trigger.

## Context

I built this while validating my own crypto strategies (event-driven shorts on low-liquidity tokens, cross-exchange perpetual spreads). The strategies themselves are private; this repository contains only the generic validation tools.

## License

MIT
