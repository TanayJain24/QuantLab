"""Compare trading models on historical data with fake money, then build the dashboard.

Every (starting cash, start date) pair is a separate, fresh simulation. Cash matters beyond
scaling: option contracts come in whole units, so a small account can't take some trades.
Each run is then scored against VOO with papertrader/evaluate.py, and evolved finalists from
evolve.py (selected on 2020-2023 only) join the race.

Example:
    .venv/bin/python calibrate.py    # optional: refit option pricing to today's real quotes
    .venv/bin/python audit.py        # optional: no-lookahead and pricing checks
    .venv/bin/python evolve.py       # optional: evolve variants of the best models (train data only)
    .venv/bin/python run.py
    .venv/bin/python run.py --starts 2023-01-01 2025-06-01 --cash 25000 75000 --default-cash 75000
    open results/dashboard.html

Data comes from the shared snapshot in data_cache/snapshot_all.pkl (delete it to pull fresh prices).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

# Brokers and strategies iterate over ticker sets; pin the hash seed so every run repeats exactly.
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import pandas as pd

from papertrader import train_data
from papertrader.backtest import metrics, run_backtest
from papertrader.evaluate import evaluate_models, final_verdicts, METHODS
from papertrader.evolution import build_finalists
from papertrader.lab.pipeline import report as lab_report
from papertrader.legends import ALL_LEGENDS
from papertrader.multi_options import ALL_MULTI, run_multi_backtest
from papertrader.options import ALL_VARIANTS, load_spy_vix, options_metrics, run_options_backtest
from papertrader.strategies import ALL_STRATEGIES, STOCKS

DEFAULT_STARTS = ["2020-01-01", "2022-01-01", "2024-01-01", "2025-01-01", "2026-01-01"]
DEFAULT_CASH = [10_000, 25_000, 50_000, 100_000]
BENCHMARK = "VOO"
BENCH_NAME = f"{BENCHMARK} Buy & Hold"
FAMILIES = ["Legends", "Stock rules", "Options", "Evolved"]
# Hand-built models were chosen from every model ever tried in this project, after seeing all years:
# 7 first stock models + 13 iron fly variants + 6 multi-asset options + 7 legends. The Deflated Sharpe
# uses this as their number of trials.
HAND_BUILT_TRIALS = 33
EVOLUTION = Path("results/evolution/summary.json")
TEMPLATE = Path(__file__).resolve().parent / "papertrader" / "dashboard_template.html"


def model_entry(equity: pd.Series, row: dict, family: str, description: str, rules: list[str],
                trades: list[dict], benchmark: bool = False, **extra) -> dict:
    return {
        "name": equity.name,
        "family": family,
        "description": description,
        "rules": rules,
        "benchmark": benchmark,
        "equity": [round(float(x), 2) for x in equity.values],
        "metrics": {k: round(float(v), 4) for k, v in row.items() if k != "Model"},
        "trades": trades,
        **extra,
    }


def on_dates(equity: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Line every model up on the same trading days (options data can miss a day here and there)."""
    return equity.reindex(dates).ffill().bfill().rename(equity.name)


def stock_trades(broker) -> list[dict]:
    return [{"date": str(t.date.date()), "ticker": t.ticker, "shares": round(float(t.shares), 4),
             "price": round(float(t.price), 2)} for t in broker.trades]


def run_one_start(start: str, prices, spy_vix: pd.DataFrame, market: pd.DataFrame, bench: pd.Series,
                  cash: float, slippage_bps: float, tickers: list[str], evolution: dict | None) -> dict:
    trade_start = pd.Timestamp(start)
    models, dates = [], None
    rf = train_data.risk_free(prices)

    for strat in ALL_STRATEGIES(tickers) + ALL_LEGENDS():
        equity, broker = run_backtest(strat, prices, cash, trade_start, slippage_bps)
        dates = equity.index if dates is None else dates
        models.append(model_entry(on_dates(equity, dates), metrics(equity, broker, rf), strat.family,
                                  strat.description, strat.rules, stock_trades(broker)[-80:]))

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

    for strat in (build_finalists(evolution) if evolution else []):
        if strat.engine == "multi":
            equity, acct = run_multi_backtest(strat, market, cash, trade_start)
            row = {**metrics(equity, acct, rf), **options_metrics(equity, acct)}
            trades = [t.__dict__ for t in acct.trades]
        else:
            equity, broker = run_backtest(strat, prices, cash, trade_start, slippage_bps)
            row, trades = metrics(equity, broker, rf), stock_trades(broker)[-80:]
        models.append(model_entry(on_dates(equity, dates), row, "Evolved", strat.description, strat.rules,
                                  trades, parent=strat.parent, promoted=strat.promoted))

    s = bench.reindex(dates, method="ffill")
    eq = (s / s.iloc[0] * cash).rename(BENCH_NAME)
    row = metrics(eq, type("OneTrade", (), {"trades": [None]})(), rf)
    models.insert(0, model_entry(eq, row, "Benchmark", f"The benchmark: put all ${cash:,.0f} into {BENCHMARK} "
                                 "(the S&P 500 index fund) on day one and hold it, dividends reinvested.",
                                 [f"Day one: buy {BENCHMARK} with all the cash.", "Never sells."], [], benchmark=True))
    run = {"start": start, "cash": cash, "dates": [str(d.date()) for d in dates], "models": models,
           "rf": [round(float(x), 5) for x in rf.reindex(dates).ffill().bfill().values]}
    run.update(score_run(run, rf, evolution))
    return run


def score_run(run: dict, rf: pd.Series, evolution: dict | None) -> dict:
    """Evaluate every model vs VOO over the whole run, and (when the run covers it) on the
    2020-2023 train period and the 2024+ test period separately."""
    eq = pd.DataFrame({m["name"]: m["equity"] for m in run["models"]}, index=pd.to_datetime(run["dates"]))
    fam_of = {m["name"]: m for m in run["models"]}
    evo_fams = {f["finalist"]["name"]: f for f in (evolution or {}).get("families", {}).values()}
    trials, n_trades = {}, {}
    for name, m in fam_of.items():
        if m["benchmark"]:
            continue
        n_trades[name] = int(m["metrics"].get("Trades", 0))
        if name in evo_fams:
            f = evo_fams[name]
            trials[name] = {"n_trials": f["n_trials"], "sharpe_var_annual": f["train_sharpe_var"]}
        else:
            trials[name] = {"n_trials": HAND_BUILT_TRIALS}
    kw = dict(trials=trials, n_trades=n_trades, seed=7)
    out = {"evaluation": evaluate_models(eq, BENCH_NAME, rf, **kw)}
    if eq.index[0] <= pd.Timestamp(train_data.TRAIN_START) + pd.Timedelta(days=7):
        train = evaluate_models(eq.loc[:train_data.TRAIN_END], BENCH_NAME, rf, **kw)
        test = evaluate_models(eq.loc[train_data.TEST_START:], BENCH_NAME, rf, **kw)
        out["holdout"] = {"train": train, "test": test, "labels": final_verdicts(train, test)}
    return out


def board_for(run: dict) -> pd.DataFrame:
    board = pd.DataFrame([{"Model": m["name"], "Family": m["family"], **m["metrics"]} for m in run["models"]])
    board = board.sort_values("Final $", ascending=False).reset_index(drop=True)
    board.index += 1
    return board


def print_board(run: dict) -> None:
    board = board_for(run)
    grades = {k: v["grade"] for k, v in run["evaluation"]["verdicts"].items()}
    board["Grade"] = board["Model"].map(grades)
    cols = [c for c in ["Model", "Family", "Final $", "CAGR %", "Sharpe", "Max DD %", "Trades", "Grade"] if c in board]
    with pd.option_context("display.float_format", "{:,.1f}".format, "display.width", 160):
        print(f"\n[{run['start']}, ${run['cash']:,.0f}]  {run['dates'][0]} -> {run['dates'][-1]}")
        print(board[cols].to_string())


def evolution_payload(evolution: dict | None) -> dict | None:
    """The parts of evolve.py's summary the dashboard shows (selection used 2020-2023 only)."""
    if not evolution:
        return None
    fams = {}
    for fam, f in evolution["families"].items():
        fin = f["finalist"]
        fams[fam] = {
            "parent": f["parent"], "engine": f["engine"], "n_trials": f["n_trials"], "space_size": f["space_size"],
            "space": f["space"], "seed": f["seed"],
            "generations": [{k: g.get(k) for k in ("gen", "best_name", "best_fitness", "n_new", "kind")}
                            for g in f["generations"]],
            "trials": [{"gen": t["gen"], "fitness": t["fitness"], "smoothed": t["smoothed"], "name": t["name"]}
                       for t in f["trials"]],
            "finalist": {"name": fin["name"], "params": fin["params"], "is_seed": fin["gate"]["is_seed"],
                         "beats_parent_by": fin["gate"]["beats_seed_by"], "train": fin["train"],
                         "promotion": fin.get("promotion")},
        }
    return {"protocol": {k: evolution["protocol"].get(k) for k in ("train", "test", "generations", "pop", "elites",
                                                                   "seed", "fitness", "smoothing")},
            "total_trials": evolution["total_trials"], "families": fams}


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
    ap.add_argument("--cash", type=float, nargs="+", default=DEFAULT_CASH,
                    help="starting cash levels to simulate (each model gets this much)")
    ap.add_argument("--default-cash", type=float, default=50_000, help="cash level the dashboard opens on")
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    unknown = set(args.tickers) - set(train_data.ALLOWED_TICKERS)
    if unknown:
        sys.exit(f"Tickers not in the data snapshot: {sorted(unknown)} (add them to train_data.ALLOWED_TICKERS)")

    starts = sorted(args.starts)
    print("Loading data...")
    prices, market, bench = train_data.load_all()
    spy_vix = load_spy_vix((pd.Timestamp(starts[0]) - pd.DateOffset(months=2)).strftime("%Y-%m-%d"), None)
    evolution = json.loads(EVOLUTION.read_text()) if EVOLUTION.exists() else None
    if evolution is None:
        print("No results/evolution/summary.json yet: run evolve.py to add evolved models.")

    cash_levels = sorted(set(args.cash) | {args.default_cash})
    jobs = [(c, s) for c in cash_levels for s in starts]
    print(f"Simulating and scoring {len(jobs)} runs in parallel: starts {', '.join(starts)} x cash "
          f"{', '.join(f'${c:,.0f}' for c in cash_levels)}")
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(run_one_start, s, prices, spy_vix, market, bench, c,
                               args.slippage_bps, args.tickers, evolution) for c, s in jobs]
        runs = [f.result() for f in futures]

    for r in runs:
        if r["cash"] == args.default_cash:
            print_board(r)
    pd.concat([board_for(r).assign(start=r["start"], cash=r["cash"]) for r in runs]).to_csv(
        "results/leaderboard.csv", index=False)

    audit = json.loads(Path("results/audit.json").read_text()) if Path("results/audit.json").exists() else None
    write_dashboard({"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "default_cash": args.default_cash,
                     "benchmark": BENCHMARK, "families": FAMILIES, "runs": runs, "audit": audit,
                     "evolution": evolution_payload(evolution), "methods": METHODS,
                     "hand_built_trials": HAND_BUILT_TRIALS, "lab": lab_report(),
                     "split": {"train": [train_data.TRAIN_START, train_data.TRAIN_END], "test_start": train_data.TEST_START}})
    print("\nSaved results/dashboard.html (open it in a browser) and results/leaderboard.csv")


if __name__ == "__main__":
    main()
