"""Run the isolated check-frequency and re-entry hysteresis experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from vol_trading.backtest import CRISIS_WINDOWS, crisis_table, metrics_table, returns_frame, spy_weight_frame
from vol_trading.grid_search_experiment import first_ratio_signal, run_existing_benchmarks
from vol_trading.signals import build_panel, build_signals
from vol_trading.stats import lead_lag_table
from vol_trading.timing_experiment import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_DRAWS,
    EXPERIMENT_PAIRS,
    run_timing,
    significance_table,
    timing_configs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test weekly and daily signal checks and re-entry hysteresis.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/timing_experiment"))
    parser.add_argument("--cost-bps", type=float, default=5.0)
    return parser.parse_args()


def _write_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    frame.to_csv(path, index=index, lineterminator="\n", float_format="%.10g")


def main() -> int:
    args = parse_args()
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    panel = build_panel(args.raw_dir)
    signals = build_signals(panel)
    cash = panel["cash_ret"]

    metrics, crises, lead_lags, significance, info = [], [], [], [], {}
    for pair, start in EXPERIMENT_PAIRS:
        first_signal = first_ratio_signal(signals, pair, start)
        strategies = {
            config.name: run_timing(panel, signals, config, pair, first_signal, args.cost_bps)
            for config in timing_configs()
        }
        benchmarks = run_existing_benchmarks(panel, signals, first_signal, args.cost_bps)
        everything = {**strategies, **benchmarks}

        metrics.append(metrics_table(everything, cash).reset_index().assign(pair=pair))
        crises.append(crisis_table(everything).assign(pair=pair))
        lead_lags.append(
            pd.concat(
                [
                    lead_lag_table(panel, signals, result, pair, windows=CRISIS_WINDOWS).assign(strategy=name)
                    for name, result in strategies.items()
                ],
                ignore_index=True,
            ).assign(pair=pair)
        )
        significance.append(significance_table(strategies, benchmarks, cash, args.cost_bps).assign(pair=pair))
        slug = pair.replace("/", "_")
        _write_csv(returns_frame(everything), out / f"returns_{slug}.csv", index=True)
        _write_csv(spy_weight_frame(everything), out / f"spy_weights_{slug}.csv", index=True)
        info[pair] = first_signal.strftime("%Y-%m-%d")

    _write_csv(pd.concat(metrics, ignore_index=True), out / "metrics.csv")
    _write_csv(pd.concat(crises, ignore_index=True), out / "crisis_windows.csv")
    _write_csv(pd.concat(lead_lags, ignore_index=True), out / "lead_lag.csv")
    significance = pd.concat(significance, ignore_index=True)
    _write_csv(significance, out / "significance.csv")
    (out / "run_info.json").write_text(
        json.dumps(
            {
                "first_signal": info,
                "data_end": panel.index[-1].strftime("%Y-%m-%d"),
                "cost_bps": args.cost_bps,
                "variants_per_pair": len(timing_configs()),
                "bootstrap_draws": BOOTSTRAP_DRAWS,
                "bootstrap_mean_block_days": BOOTSTRAP_BLOCK_DAYS,
            },
            indent=2,
        )
        + "\n"
    )

    columns = [
        "sharpe", "max_drawdown", "switches_per_year", "crisis_saving", "placebo_saving_p",
        "crisis_saving_ex_2008_covid", "placebo_saving_ex_2008_covid_p", "boot_max_drawdown_vs_spy_p",
    ]
    for pair, group in significance.groupby("pair", sort=False):
        print(f"\n{pair}, first signal {info[pair]}, data through {panel.index[-1].date()}, {args.cost_bps:g} bps")
        print(group.set_index("strategy")[columns].round(3).to_string())
    print(f"\nResults written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
