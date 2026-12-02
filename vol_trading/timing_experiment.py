"""Signal-check frequency and re-entry hysteresis experiment for the binary term-structure rule.

Like the grid search, this is isolated from the main pipeline. It reuses the engine,
benchmarks, metrics, crisis windows, and lead/lag table without changing them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import (
    CRISIS_WINDOWS,
    DEFAULT_COST_BPS,
    BacktestResult,
    asset_returns,
    schedule,
    simulate,
    spy_targets,
)
from .signals import TRADING_DAYS, month_end_dates

FREQUENCIES = ("monthly", "weekly", "daily")
EXIT_AT = 1.0
# (re-entry threshold, consecutive sessions the ratio must stay above it)
REENTRY_RULES = ((1.00, 1), (1.05, 1), (1.10, 1), (1.00, 10))
MIXED_REENTRY_THRESHOLDS = (1.00, 1.05)
EXPERIMENT_PAIRS = (("3M/1M", "2010-09-30"), ("12M/1M", "2007-01-31"))

# The Lehman sub-window sits inside the full 2008 window, so savings count 2008 once.
SAVING_WINDOWS = tuple(window for window in CRISIS_WINDOWS if window[0] != "Fall 2008 Lehman crash")
DOMINANT_WINDOWS = ("2008 financial crisis", "Mar 2020 COVID crash")
PLACEBO_STEP_DAYS = 21
PLACEBO_MIN_SHIFT_DAYS = 126
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_BLOCK_DAYS = 63


@dataclass(frozen=True)
class TimingConfig:
    exit_check: str
    entry_check: str
    enter_above: float
    confirm_days: int = 1
    exit_at: float = EXIT_AT

    @property
    def name(self) -> str:
        if self.exit_check == self.entry_check:
            check = self.exit_check
        else:
            check = f"{self.exit_check} exit, {self.entry_check} entry"
        confirm = f" for {self.confirm_days} days" if self.confirm_days > 1 else ""
        return f"{check}, re-enter > {self.enter_above:.2f}{confirm}"


BASELINE = TimingConfig("monthly", "monthly", 1.00)


def timing_configs() -> list[TimingConfig]:
    configs = [
        TimingConfig(frequency, frequency, above, days)
        for frequency in FREQUENCIES
        for above, days in REENTRY_RULES
    ]
    configs += [TimingConfig("daily", "monthly", above) for above in MIXED_REENTRY_THRESHOLDS]
    return configs


def week_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each Monday-to-Friday week in `index`."""
    frame = pd.Series(index, index=index)
    return pd.DatetimeIndex(frame.groupby(index.to_period("W-FRI")).max().to_numpy())


def check_dates(index: pd.DatetimeIndex, frequency: str) -> pd.DatetimeIndex:
    if frequency == "monthly":
        return month_end_dates(index)
    if frequency == "weekly":
        return week_end_dates(index)
    if frequency == "daily":
        return index
    raise ValueError(f"unknown check frequency {frequency!r}")


def timing_weights(ratio: pd.Series, config: TimingConfig, start: pd.Timestamp) -> pd.Series:
    """SPY weight on each check date from `start`, either 0 or 1.

    An invested book exits on an exit check when the ratio is at or below `exit_at`. A book
    in cash re-enters on an entry check once the ratio has been above `enter_above` for
    `confirm_days` straight sessions. The first check is invested if re-entry would be allowed.
    """
    exit_dates = check_dates(ratio.index, config.exit_check)
    entry_dates = check_dates(ratio.index, config.entry_check)
    dates = exit_dates.union(entry_dates)
    dates = dates[dates >= start]
    above = (ratio > config.enter_above).astype(float).where(ratio.notna())
    can_enter = above.rolling(config.confirm_days, min_periods=config.confirm_days).min() == 1.0
    can_exit = ratio <= config.exit_at
    exit_set, entry_set = set(exit_dates), set(entry_dates)

    state: float | None = None
    weights: dict[pd.Timestamp, float] = {}
    for day in dates:
        if pd.isna(ratio.at[day]):
            if state is not None:
                weights[day] = state
            continue
        if state is None:
            state = 1.0 if can_enter.at[day] else 0.0
        elif state == 1.0 and day in exit_set and can_exit.at[day]:
            state = 0.0
        elif state == 0.0 and day in entry_set and can_enter.at[day]:
            state = 1.0
        weights[day] = state
    return pd.Series(weights, dtype=float)


def run_timing(
    panel: pd.DataFrame,
    signals: pd.DataFrame,
    config: TimingConfig,
    pair: str,
    start: pd.Timestamp,
    cost_bps: float = DEFAULT_COST_BPS,
) -> BacktestResult:
    weights = timing_weights(signals[f"ratio:{pair}"], config, start)
    trades = schedule(spy_targets(weights), panel.index)
    return simulate(config.name, asset_returns(panel), trades, cost_bps)


def binary_path_returns(held: np.ndarray, spy_ret: np.ndarray, cash_ret: np.ndarray, cost_bps: float) -> np.ndarray:
    """Daily returns of a book that is all SPY or all cash, given its end-of-day SPY weight.

    Matches `simulate` because 0 and 1 weights do not drift: the book starts in cash, earns
    nothing on its first day, and pays `cost_bps` on each switch.
    """
    previous = np.concatenate([[0.0], held[:-1]])
    gross = previous * spy_ret + (1.0 - previous) * cash_ret
    gross[0] = 0.0
    cost = np.abs(held - previous) * cost_bps / 10_000.0
    return (1.0 + gross) * (1.0 - cost) - 1.0


def stationary_bootstrap_index(n: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano resample of positions 0..n-1 with geometric block lengths, wrapping at the end."""
    starts_block = rng.random(n) < 1.0 / mean_block
    starts_block[0] = True
    block = np.cumsum(starts_block) - 1
    origin = rng.integers(n, size=block[-1] + 1)
    position = np.arange(n)
    first = position[starts_block]
    return (origin[block] + position - first[block]) % n


def _sharpe(returns: np.ndarray, cash: np.ndarray) -> np.ndarray:
    excess = returns - cash[:, None] if returns.ndim == 2 else returns - cash
    return excess.mean(axis=0) / excess.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)


def _max_drawdown(returns: np.ndarray) -> np.ndarray:
    equity = np.cumprod(1.0 + returns, axis=0)
    return (equity / np.maximum.accumulate(equity, axis=0) - 1.0).min(axis=0)


def _window_masks(index: pd.DatetimeIndex, windows) -> tuple[list[str], np.ndarray]:
    labels, masks = [], []
    for label, start, end in windows:
        if index[0] > pd.Timestamp(start):
            continue
        labels.append(label)
        masks.append((index > pd.Timestamp(start)) & (index <= pd.Timestamp(end)))
    return labels, np.array(masks)


def _savings(returns: np.ndarray, spy: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Window return minus SPY's window return, one value per window."""
    growth = np.array([np.prod(1.0 + returns[mask]) for mask in masks])
    spy_growth = np.array([np.prod(1.0 + spy[mask]) for mask in masks])
    return growth - spy_growth


def significance_table(
    strategies: dict[str, BacktestResult],
    benchmarks: dict[str, BacktestResult],
    cash: pd.Series,
    cost_bps: float = DEFAULT_COST_BPS,
    seed: int = 7,
) -> pd.DataFrame:
    """Timing placebo and block bootstrap for each strategy on the common return window.

    The placebo rotates the strategy's own daily SPY-weight path by whole months, which keeps
    its exposure and switching but moves the dates. P-values are the share of placebos, or of
    bootstrap draws, that do at least as well as the strategy.
    """
    spy_name, vt_name = "SPY buy-and-hold", "Vol target 15%"
    baseline_name = BASELINE.name
    frame = pd.DataFrame({name: result.returns for name, result in {**strategies, **benchmarks}.items()}).dropna()
    index = frame.index
    cash_ret = cash.reindex(index).fillna(0.0).to_numpy()
    spy_ret = frame[spy_name].to_numpy()
    labels, masks = _window_masks(index, SAVING_WINDOWS)
    keep = np.array([label not in DOMINANT_WINDOWS for label in labels])

    rng = np.random.default_rng(seed)
    matrix = frame.to_numpy()
    columns = list(frame.columns)
    draws_sharpe, draws_dd = [], []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = stationary_bootstrap_index(len(index), BOOTSTRAP_BLOCK_DAYS, rng)
        draws_sharpe.append(_sharpe(matrix[sample], cash_ret[sample]))
        draws_dd.append(_max_drawdown(matrix[sample]))
    draws_sharpe, draws_dd = np.array(draws_sharpe), np.array(draws_dd)

    def boot(name: str, other: str, draws: np.ndarray) -> tuple[float, float, float]:
        diff = draws[:, columns.index(name)] - draws[:, columns.index(other)]
        return float(np.quantile(diff, 0.05)), float(np.quantile(diff, 0.95)), float(np.mean(diff <= 0.0))

    rows = []
    for name, result in strategies.items():
        returns = frame[name].to_numpy()
        held = result.weights["SPY"].reindex(index).to_numpy()
        saving = _savings(returns, spy_ret, masks)
        shifts = range(PLACEBO_MIN_SHIFT_DAYS, len(index) - PLACEBO_MIN_SHIFT_DAYS, PLACEBO_STEP_DAYS)
        placebo = []
        for shift in shifts:
            path = binary_path_returns(np.roll(held, shift), frame[spy_name].to_numpy(), cash_ret, cost_bps)
            path_saving = _savings(path, spy_ret, masks)
            placebo.append((_sharpe(path, cash_ret), _max_drawdown(path), path_saving.mean(), path_saving[keep].mean()))
        placebo = np.array(placebo)
        real = (float(_sharpe(returns, cash_ret)), float(_max_drawdown(returns)), saving.mean(), saving[keep].mean())

        row = {
            "strategy": name,
            "start": index[0].strftime("%Y-%m-%d"),
            "avg_spy_weight": float(held.mean()),
            "switches_per_year": float(np.abs(np.diff(held)).sum() / (len(index) / TRADING_DAYS)),
            "sharpe": real[0],
            "max_drawdown": real[1],
            "crisis_saving": real[2],
            "crisis_saving_ex_2008_covid": real[3],
            "windows_saved": int((saving > 0.001).sum()),
            "windows_worse": int((saving < -0.001).sum()),
            "placebo_sharpe_median": float(np.median(placebo[:, 0])),
            "placebo_sharpe_p": float(np.mean(placebo[:, 0] >= real[0])),
            "placebo_max_drawdown_median": float(np.median(placebo[:, 1])),
            "placebo_max_drawdown_p": float(np.mean(placebo[:, 1] >= real[1])),
            "placebo_saving_median": float(np.median(placebo[:, 2])),
            "placebo_saving_p": float(np.mean(placebo[:, 2] >= real[2])),
            "placebo_saving_ex_2008_covid_median": float(np.median(placebo[:, 3])),
            "placebo_saving_ex_2008_covid_p": float(np.mean(placebo[:, 3] >= real[3])),
            "placebo_count": len(placebo),
        }
        for label, other in (("spy", spy_name), ("vol_target", vt_name), ("baseline", baseline_name)):
            if other == name or other not in columns:
                continue
            for metric, draws in (("sharpe", draws_sharpe), ("max_drawdown", draws_dd)):
                low, high, p = boot(name, other, draws)
                row[f"boot_{metric}_vs_{label}_ci_low"] = low
                row[f"boot_{metric}_vs_{label}_ci_high"] = high
                row[f"boot_{metric}_vs_{label}_p"] = p
        rows.append(row)
    return pd.DataFrame(rows)
