import numpy as np
import pandas as pd
import pytest

from vol_trading.backtest import asset_returns, binary_rule, schedule, simulate, spy_targets
from vol_trading.signals import month_end_dates
from vol_trading.timing_experiment import (
    BASELINE,
    TimingConfig,
    binary_path_returns,
    stationary_bootstrap_index,
    timing_weights,
    week_end_dates,
)


def _ratio(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_monthly_baseline_matches_the_binary_rule():
    rng = np.random.default_rng(1)
    ratio = _ratio(1.0 + rng.normal(scale=0.08, size=400))
    dates = month_end_dates(ratio.index)

    weights = timing_weights(ratio, BASELINE, dates[0])

    pd.testing.assert_series_equal(weights, binary_rule(ratio.loc[dates]), check_names=False, check_freq=False)


def test_hysteresis_waits_for_the_higher_reentry_level():
    ratio = _ratio([1.2, 0.9, 1.02, 1.04, 1.06, 0.99])
    config = TimingConfig("daily", "daily", enter_above=1.05)

    weights = timing_weights(ratio, config, ratio.index[0])

    assert list(weights) == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_confirmation_needs_consecutive_sessions_above():
    ratio = _ratio([1.2, 1.2, 1.2, 0.9, 1.1, 1.1, 0.95, 1.1, 1.1, 1.1])
    config = TimingConfig("daily", "daily", enter_above=1.0, confirm_days=3)

    weights = timing_weights(ratio, config, ratio.index[2])

    assert list(weights) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_daily_exit_monthly_entry_only_returns_at_month_end():
    ratio = _ratio([1.2] * 10 + [0.9] + [1.2] * 30, start="2024-01-15")
    config = TimingConfig("daily", "monthly", enter_above=1.0)

    weights = timing_weights(ratio, config, ratio.index[0])

    exit_day = ratio.index[10]
    assert weights.loc[exit_day] == 0.0
    assert weights.loc["2024-01-30"] == 0.0
    back_in = weights[weights == 1.0].loc[exit_day:]
    assert back_in.index[0] == pd.Timestamp("2024-01-31")


def test_week_end_dates_handle_short_weeks():
    days = pd.DatetimeIndex(["2024-03-25", "2024-03-26", "2024-03-28", "2024-04-01", "2024-04-05"])
    assert list(week_end_dates(days)) == [pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-05")]


def test_fast_binary_returns_match_the_simulator():
    days = pd.bdate_range("2024-01-02", periods=30)
    rng = np.random.default_rng(3)
    panel = pd.DataFrame(
        {"spy_ret": rng.normal(scale=0.01, size=30), "ief_ret": 0.0, "cash_ret": 0.0002}, index=days
    )
    weights = pd.Series(rng.integers(0, 2, size=29).astype(float), index=days[:29])
    result = simulate("x", asset_returns(panel), schedule(spy_targets(weights), days), cost_bps=5.0)

    index = result.returns.index
    fast = binary_path_returns(
        result.weights["SPY"].to_numpy(),
        panel.loc[index, "spy_ret"].to_numpy(),
        panel.loc[index, "cash_ret"].to_numpy(),
        5.0,
    )

    np.testing.assert_allclose(fast, result.returns.to_numpy(), atol=1e-12)


def test_stationary_bootstrap_index_stays_in_range_and_runs_in_blocks():
    index = stationary_bootstrap_index(1000, 50, np.random.default_rng(0))
    assert index.min() >= 0 and index.max() < 1000
    steps = np.diff(index)
    assert np.mean((steps == 1) | (steps == -999)) > 0.9
