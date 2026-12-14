# Research protocol template

Write this **before** running the test. Results that come from a protocol written afterwards don't count.

## Entry N — <short name> — <date>

**Idea.** One or two sentences: which participant is forced to act, and why that creates a price effect.

**Data.** Source files, period, universe, known gaps.

**Hypothesis.** Direction and size of the expected effect, stated so it can be wrong.

**Test.**
- Signal definition (only data available at the decision time).
- Trade rules: entry, exit, size, costs, funding, slippage.
- Split: in-sample before `<date>`, out-of-sample after. OOS is looked at once.
- Control: same moment, comparable instruments. Placebo: same instrument, shifted time.

**Success criteria.** What result confirms the hypothesis on BOTH periods, and what result rejects it.

**Result.** Filled in after the run: numbers for IS, OOS, control, placebo; number of variants tried.

**Decision.** Adopt / reject / keep as an observation for forward testing — and why.

---

## Forward test criteria (example)

Fixed before the first live trade:

- Confirmed after 20 trades: mean PnL > 0, wipeouts ≤ 3, take-profit rate ≥ 60%.
- Stop and review: 3 wipeouts in the first 10 trades, or mean PnL < 0 after 20.
- In between: keep trading the frozen rules, change nothing.
