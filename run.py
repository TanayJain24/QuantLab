"""Compare trading models on historical data with fake money, then build the dashboard.

Every (starting cash, start date) pair is a separate, fresh simulation. Cash matters beyond
scaling: option contracts come in whole units, so a small account can't take some trades.

Example:
    .venv/bin/python calibrate.py    # optional: refit option pricing to today's real quotes
    .venv/bin/python audit.py        # optional: bias checks shown on the dashboard
    .venv/bin/python run.py
    .venv/bin/python run.py --starts 2023-01-01 2025-06-01 --cash 25000 75000 --default-cash 75000
    open results/dashboard.html
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from papertrader.backtest import metrics, run_backtest
from papertrader.data import load_benchmark, load_prices
from papertrader.legends import ALL_LEGENDS, LEGEND_TICKERS
from papertrader.multi_options import ALL_MULTI, load_market, run_multi_backtest
from papertrader.options import ALL_VARIANTS, load_spy_vix, options_metrics, run_options_backtest
from papertrader.strategies import ALL_STRATEGIES, STOCKS

DEFAULT_STARTS = ["2020-01-01", "2022-01-01", "2024-01-01", "2025-01-01", "2026-01-01"]
DEFAULT_CASH = [10_000, 25_000, 50_000, 100_000]
BENCHMARK = "VOO"
FAMILIES = ["Legends", "Stock rules", "Options"]
TEMPLATE = Path(__file__).resolve().parent / "papertrader" / "dashboard_template.html"


def model_entry(equity: pd.Series, row: dict, family: str, description: str, rules: list[str],
                trades: list[dict], benchmark: bool = False) -> dict:
    return {
        "name": equity.name,
        "family": family,
        "description": description,
        "rules": rules,
        "benchmark": benchmark,
        "equity": [round(float(x), 2) for x in equity.values],
        "metrics": {k: round(float(v), 4) for k, v in row.items() if k != "Model"},
        "trades": trades,
    }


def on_dates(equity: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Line every model up on the same trading days (options data can miss a day here and there)."""
    return equity.reindex(dates).ffill().bfill().rename(equity.name)


def run_one_start(start: str, prices, spy_vix: pd.DataFrame, market: pd.DataFrame, bench: pd.Series,
                  cash: float, slippage_bps: float, tickers: list[str]) -> dict:
    trade_start = pd.Timestamp(start)
    models, dates = [], None
    rf = prices["Close"]["^IRX"] / 100  # T-bill rate, for Sharpe ratios

    for strat in ALL_STRATEGIES(tickers) + ALL_LEGENDS():
        equity, broker = run_backtest(strat, prices, cash, trade_start, slippage_bps)
        dates = equity.index if dates is None else dates
        trades = [{"date": str(t.date.date()), "ticker": t.ticker, "shares": round(float(t.shares), 4),
                   "price": round(float(t.price), 2)} for t in broker.trades]
        models.append(model_entry(on_dates(equity, dates), metrics(equity, broker, rf), strat.family,
                                  strat.description, strat.rules, trades[-80:]))

    for v in ALL_VARIANTS:
        equity, acct = run_options_backtest(v, spy_vix, cash, trade_start)
        row = {**metrics(equity, acct, rf), **options_metrics(equity, acct)}
        models.append(model_entry(on_dates(equity, dates), row, "Options", v.description, v.rules,
                                  [t.__dict__ for t in acct.trades]))

    for strat in ALL_MULTI():
        equity, acct = run_multi_backtest(strat, market, cash, trade_start)
        row = {**metrics(equity, acct, rf), **options_metrics(equity, acct)}
        models.append(model_entry(on_dates(equity, dates), row, strat.family, strat.description,
                                  strat.rules, [t.__dict__ for t in acct.trades]))

    s = bench.reindex(dates, method="ffill")
    eq = (s / s.iloc[0] * cash).rename(f"{BENCHMARK} Buy & Hold")
    row = metrics(eq, type("OneTrade", (), {"trades": [None]})(), rf)
    models.insert(0, model_entry(eq, row, "Benchmark", f"The benchmark: put all ${cash:,.0f} into {BENCHMARK} "
                                 "(the S&P 500 index fund) on day one and hold it, dividends reinvested.",
                                 [f"Day one: buy {BENCHMARK} with all the cash.", "Never sells."], [], benchmark=True))
    rf_days = rf.reindex(dates).ffill().bfill()
    return {"start": start, "cash": cash, "dates": [str(d.date()) for d in dates], "models": models,
            "rf": [round(float(x), 5) for x in rf_days.values]}


def board_for(run: dict) -> pd.DataFrame:
    board = pd.DataFrame([{"Model": m["name"], "Family": m["family"], **m["metrics"]} for m in run["models"]])
    board = board.sort_values("Final $", ascending=False).reset_index(drop=True)
    board.index += 1
    return board


def print_board(run: dict) -> None:
    board = board_for(run)
    cols = [c for c in ["Model", "Family", "Final $", "CAGR %", "Sharpe", "Max DD %", "Trades", "Win %"] if c in board]
    with pd.option_context("display.float_format", "{:,.1f}".format, "display.width", 160):
        print(f"\n[{run['start']}, ${run['cash']:,.0f}]  {run['dates'][0]} -> {run['dates'][-1]}")
        print(board[cols].to_string())


def write_dashboard(payload: dict) -> None:
    template = TEMPLATE.read_text()
    page = template.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    # Local only: a self-contained file you open in your browser
    Path("results/dashboard.html").write_text(
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        '</head><body>\n' + page + "\n</body></html>\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=STOCKS, help="stocks for the stock-rule models")
    ap.add_argument("--starts", nargs="+", default=DEFAULT_STARTS, help="start dates to simulate (YYYY-MM-DD)")
    ap.add_argument("--end", default=None, help="last day (default: today)")
    ap.add_argument("--cash", type=float, nargs="+", default=DEFAULT_CASH,
                    help="starting cash levels to simulate (each model gets this much)")
    ap.add_argument("--default-cash", type=float, default=50_000, help="cash level the dashboard opens on")
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    starts = sorted(args.starts)
    first = pd.Timestamp(starts[0])
    data_start = (first - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
    print("Loading data...")
    prices = load_prices(sorted(set(args.tickers) | set(LEGEND_TICKERS)) + ["^IRX"], data_start, args.end)
    spy_vix = load_spy_vix((first - pd.DateOffset(months=2)).strftime("%Y-%m-%d"), args.end)
    market = load_market(data_start, args.end)
    bench = load_benchmark(BENCHMARK, (first - pd.DateOffset(months=1)).strftime("%Y-%m-%d"), args.end)

    cash_levels = sorted(set(args.cash) | {args.default_cash})
    jobs = [(c, s) for c in cash_levels for s in starts]
    print(f"Simulating {len(jobs)} runs in parallel: starts {', '.join(starts)} x cash "
          f"{', '.join(f'${c:,.0f}' for c in cash_levels)}")
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(run_one_start, s, prices, spy_vix, market, bench, c,
                               args.slippage_bps, args.tickers) for c, s in jobs]
        runs = [f.result() for f in futures]

    for r in runs:
        if r["cash"] == args.default_cash:
            print_board(r)
    pd.concat([board_for(r).assign(start=r["start"], cash=r["cash"]) for r in runs]).to_csv(
        "results/leaderboard.csv", index=False)

    audit = json.loads(Path("results/audit.json").read_text()) if Path("results/audit.json").exists() else None
    write_dashboard({"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "default_cash": args.default_cash,
                     "benchmark": BENCHMARK, "families": FAMILIES, "runs": runs, "audit": audit})
    print("\nSaved results/dashboard.html (open it in a browser) and results/leaderboard.csv")


if __name__ == "__main__":
    main()
