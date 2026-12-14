import numpy as np
import pandas as pd
import pytest

from svt import (TrialLog, block_matrix, cscv_pbo, drawdown_distribution, is_oos_split,
                 matched_controls, placebo_times, summarize)


def test_block_matrix_sums_preserved():
    x = np.arange(20.0).reshape(10, 2)
    m = block_matrix(x, 2)
    assert m.shape == (2, 2)
    assert np.allclose(m.sum(axis=0), x.sum(axis=0))


def test_block_matrix_rejects_odd_blocks():
    with pytest.raises(ValueError):
        block_matrix(np.zeros((10, 3)), 3)


def test_pbo_noise_is_high_and_edge_is_low():
    rng = np.random.default_rng(0)
    noise = cscv_pbo(block_matrix(rng.normal(size=(800, 40)), 8))
    edge = cscv_pbo(block_matrix(rng.normal(size=(800, 40)) + np.linspace(0, 0.2, 40), 8))
    assert noise.pbo > 0.25
    assert edge.pbo < 0.1
    assert noise.n_splits == 70


def test_dominant_variant_has_zero_pbo():
    m = np.ones((8, 5))
    m[:, 3] = 10.0
    r = cscv_pbo(m)
    assert r.pbo == 0.0
    assert r.oos_loss_rate == 0.0


def test_summarize_and_split():
    t = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=4), "pnl": [1, -1, 2, 3]})
    a, b = is_oos_split(t, "2025-01-03")
    assert len(a) == 2 and len(b) == 2
    s = summarize(t.pnl)
    assert s["trades"] == 4 and s["win_rate"] == 0.75 and s["profit_factor"] == 6.0


def test_trial_log_counts_everything():
    log = TrialLog()
    log.add("a", {"x": 1}, {"mean": 0.1})
    log.add("b", {"x": 2}, {"mean": 0.3})
    assert log.n_trials == 2
    assert log.pick_on_is("is_mean")["name"] == "b"


def test_controls_exclude_event_symbol_and_respect_tolerance():
    t = pd.Timestamp("2025-01-01")
    uni = pd.DataFrame({"A": [0.10], "B": [0.12], "C": [0.50], "D": [0.09]}, index=[t])
    ev = pd.DataFrame({"time": [t], "symbol": ["A"], "r7": [0.10]})
    c = matched_controls(ev, uni, "r7", tolerance=0.05, k=5)
    assert set(c.symbol) == {"B", "D"}


def test_placebo_shifts_back():
    ev = pd.DataFrame({"time": [pd.Timestamp("2025-03-01")], "symbol": ["A"]})
    p = placebo_times(ev, 10, 30)
    delta = (ev.time.iloc[0] - p.time.iloc[0]).days
    assert 10 <= delta <= 30


def test_drawdown_nonnegative_and_known_case():
    dd = drawdown_distribution([1, -3, 1], n_paths=50, bootstrap=False)
    assert (dd >= 0).all()
    assert dd.max() == 3
