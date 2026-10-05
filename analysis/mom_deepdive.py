"""Deep dive on the evolved momentum finalist "Mom 126d top2 r10 EW >Tbill".

Questions:
  1. How much of its return comes from the hand-picked (hindsight) 10-stock list?
     -> rerun on ex-ante universes: ~30 largest US stocks at end-2019 (for 2020-2026) and at
        end-2009 (a fully unseen decade, 2010-2019), plus random 10-stock subsets of them.
  2. Which stocks made the money? Leave-one-out sensitivity.
  3. Costs, turnover and holding periods (taxes).
  4. Is the chosen setting on a plateau in an unbiased universe?
  5. Statistics: Sharpe vs benchmark, PSR / Deflated Sharpe, bootstrap, worst stretches.

    PYTHONHASHSEED=0 .venv/bin/python analysis/mom_deepdive.py
Writes results/analysis/mom_deepdive.json (local only).
"""
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from papertrader.backtest import run_backtest  # noqa: E402
from papertrader.data import load_benchmark, load_prices  # noqa: E402
from papertrader.evaluate import evaluate_models  # noqa: E402
from papertrader.strategies import STOCKS, BuyAndHold  # noqa: E402
from papertrader.variants.momentum import build  # noqa: E402

PARAMS = {"lookback": 126, "skip": 0, "top_n": 2, "rebalance_every": 10, "weighting": "equal", "filter": "tbill"}
CASH = 50_000
OUT = Path("results/analysis")

# Approximately the 30 largest US companies by market cap at the END of each year, written down
# from public rankings of that time (not chosen by later performance). Approximate, but ex-ante.
TOP30_2019 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "BRK-B", "JPM", "V", "JNJ", "WMT", "PG", "MA", "BAC",
              "INTC", "T", "UNH", "HD", "XOM", "VZ", "DIS", "KO", "MRK", "CVX", "PFE", "CSCO", "PEP", "CMCSA",
              "WFC", "BA", "ORCL"]
TOP30_2009 = ["XOM", "MSFT", "WMT", "GOOGL", "AAPL", "JNJ", "PG", "IBM", "JPM", "GE", "T", "CVX", "WFC", "KO",
              "PFE", "ORCL", "BAC", "CSCO", "HPQ", "MRK", "PEP", "VZ", "INTC", "PM", "ABT", "QCOM", "SLB", "C",
              "MO", "DIS"]

PERIODS = {
    "hindsight10": (STOCKS, "2018-01-01", "2020-01-01", None, "VOO"),
    "top30_2019": (TOP30_2019, "2018-01-01", "2020-01-01", None, "VOO"),
    "top30_2009": (TOP30_2009, "2008-06-01", "2010-01-01", "2019-12-31", "SPY"),
}

_DATA = {}


def momentum(tickers, params=PARAMS):
    s = build(dict(params))
    s.tickers = list(tickers)
    s.universe = list(tickers) + (["SPY"] if s.regime else [])
    return s


def load(key):
    tickers, data_start, start, end, bench = PERIODS[key]
    extra = ["SPY"] if "SPY" not in tickers else []
    prices = load_prices(sorted(set(tickers) | set(extra)) + ["^IRX"], data_start, None)
    if end:
        prices = {k: v.loc[:end] for k, v in prices.items()}
    b = load_benchmark(bench, data_start, None)
    if end:
        b = b.loc[:end]
    return prices, b


def _init(path):
    _DATA.update(pd.read_pickle(path))


def _run(job):
    """job = (period key, kind, tickers, params, slippage_bps) -> equity Series plus trades."""
    key, kind, tickers, params, slip = job
    prices, _ = _DATA[key]
    start = pd.Timestamp(PERIODS[key][2])
    strat = momentum(tickers, params) if kind == "mom" else BuyAndHold(tickers)
    eq, broker = run_backtest(strat, prices, CASH, start, slip)
    return eq, [(t.date, t.ticker, t.shares, t.price) for t in broker.trades]


def stats(eq: pd.Series, rf: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    ex = r - rf.reindex(r.index).ffill().fillna(0).shift(1).fillna(0) / 252
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1), "sharpe": float(ex.mean() / r.std() * np.sqrt(252)),
            "max_dd": float((eq / eq.cummax() - 1).min()), "final": float(eq.iloc[-1])}


def bench_eq(b: pd.Series, dates) -> pd.Series:
    s = b.reindex(dates, method="ffill")
    return s / s.iloc[0] * CASH


def attribution(trades, prices, dates):
    """Profit per ticker from daily positions rebuilt from the fill log (ignores slippage, small)."""
    close = prices["Close"]
    tr = pd.DataFrame(trades, columns=["date", "ticker", "shares", "price"])
    pos = tr.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum").reindex(dates).fillna(0).cumsum()
    px = close[pos.columns].reindex(dates)
    pnl = (pos.shift(1) * px.diff()).sum()
    held_days = (pos > 1e-9).sum()
    return pnl.sort_values(ascending=False), held_days


def holding_periods(trades):
    """FIFO lot matching -> list of (days held, gain fraction) per closed lot."""
    lots, out = {}, []
    for date, t, sh, px in trades:
        q = lots.setdefault(t, [])
        if sh > 0:
            q.append([date, sh, px])
            continue
        left = -sh
        while left > 1e-9 and q:
            lot = q[0]
            take = min(left, lot[1])
            out.append(((date - lot[0]).days, px / lot[2] - 1, take * lot[2]))
            lot[1] -= take
            left -= take
            if lot[1] <= 1e-9:
                q.pop(0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"params": PARAMS, "cash": CASH}
    keys = list(PERIODS)
    rng = random.Random(42)

    jobs = []
    for k in keys:
        tick = PERIODS[k][0]
        jobs += [(k, "mom", tick, PARAMS, 5.0), (k, "ew", tick, PARAMS, 5.0)]
        for slip in (20.0, 50.0, 100.0):
            jobs.append((k, "mom", tick, PARAMS, slip))
    for t in STOCKS:  # leave-one-out on the hand-picked list
        jobs.append(("hindsight10", "mom", [x for x in STOCKS if x != t], PARAMS, 5.0))
    jobs.append(("hindsight10", "mom", [x for x in STOCKS if x not in ("NVDA", "META")], PARAMS, 5.0))
    subsets = {k: [sorted(rng.sample(PERIODS[k][0], 10)) for _ in range(150)] for k in ("top30_2019", "top30_2009")}
    for k, subs in subsets.items():
        for sub in subs:
            jobs += [(k, "mom", sub, PARAMS, 5.0), (k, "ew", sub, PARAMS, 5.0)]
    grid = [{**PARAMS, "lookback": lb, "top_n": n, "rebalance_every": rb}
            for lb in (63, 126, 189, 252) for n in (1, 2, 3, 4, 5) for rb in (5, 10, 21)]
    for k in ("top30_2019", "top30_2009"):
        for p in grid:
            jobs.append((k, "mom", PERIODS[k][0], p, 5.0))

    print("Downloading data once...")
    data = {k: load(k) for k in keys}
    shared = OUT / "_data.pkl"
    pd.to_pickle(data, shared)
    print(f"Running {len(jobs)} backtests...")
    with ProcessPoolExecutor(initializer=_init, initargs=(str(shared),)) as pool:
        res = list(pool.map(_run, jobs, chunksize=4))
    shared.unlink()
    R = dict(zip(range(len(jobs)), res))
    it = iter(range(len(jobs)))

    # ---- 1. headline per universe + cost sensitivity
    report["universes"] = {}
    for k in keys:
        prices, b = data[k]
        rf = prices["Close"]["^IRX"] / 100
        mom_eq, mom_tr = R[next(it)]
        ew_eq, _ = R[next(it)]
        voo = bench_eq(b, mom_eq.index)
        costs = {}
        for slip in (20.0, 50.0, 100.0):
            costs[str(int(slip))] = stats(R[next(it)][0], rf)
        dates = mom_eq.index
        pnl, held = attribution(mom_tr, prices, dates)
        hp = holding_periods(mom_tr)
        yrs = (dates[-1] - dates[0]).days / 365.25
        traded = sum(abs(sh * px) for _, _, sh, px in mom_tr)
        eqdf = pd.DataFrame({"Momentum": mom_eq, "Equal-weight same stocks": ew_eq, "Benchmark": voo})
        ev = evaluate_models(eqdf, "Benchmark", rf, trials={"Momentum": {"n_trials": 50}}, seed=7)
        yearly = {str(y): float(g.iloc[-1] / g.iloc[0] - 1) for y, g in mom_eq.groupby(mom_eq.index.year)}
        yearly_b = {str(y): float(g.iloc[-1] / g.iloc[0] - 1) for y, g in voo.groupby(voo.index.year)}
        roll = mom_eq.pct_change(21) - voo.pct_change(21)
        report["universes"][k] = {
            "tickers": PERIODS[k][0], "benchmark": PERIODS[k][4], "start": str(dates[0].date()), "end": str(dates[-1].date()),
            "momentum": stats(mom_eq, rf), "equal_weight": stats(ew_eq, rf), "benchmark_stats": stats(voo, rf),
            "cost_sensitivity_bps": costs,
            "pnl_by_ticker": {t: round(float(v), 0) for t, v in pnl.items()},
            "days_held_by_ticker": {t: int(v) for t, v in held.items()},
            "turnover_per_year": float(traded / mom_eq.mean() / yrs),
            "n_fills": len(mom_tr),
            "holding_days_median": float(np.median([h[0] for h in hp])) if hp else None,
            "share_lots_under_1y": float(np.mean([h[0] < 365 for h in hp])) if hp else None,
            "share_gain_dollars_short_term": (float(sum(max(h[1], 0) * h[2] for h in hp if h[0] < 365) /
                                               max(1e-9, sum(max(h[1], 0) * h[2] for h in hp)))) if hp else None,
            "evaluation": {m: {x: ev["models"][m][x] for x in ("sharpe", "sortino", "max_dd", "beta", "alpha_ann", "alpha_t",
                                                              "psr_vs_bench", "dsr", "boot_p_sharpe_beats_bench",
                                                              "cvar_95", "up_capture", "down_capture",
                                                              "pct_time_ahead_rolling_12m")}
                           for m in eqdf.columns},
            "grade": ev["verdicts"]["Momentum"]["grade"], "reasons": ev["verdicts"]["Momentum"]["reasons"],
            "win_12m_vs_bench": ev["windows"]["252"]["Momentum"]["beat_pct"],
            "yearly": yearly, "yearly_bench": yearly_b,
            "worst_month_vs_bench": float(roll.min()), "worst_month_date": str(roll.idxmin().date()),
            "worst_month_abs": float(mom_eq.pct_change(21).min()),
        }

    # ---- 2. leave-one-out
    prices, b = data["hindsight10"]
    rf = prices["Close"]["^IRX"] / 100
    loo = {}
    for t in STOCKS:
        loo[f"without {t}"] = stats(R[next(it)][0], rf)
    loo["without NVDA and META"] = stats(R[next(it)][0], rf)
    report["leave_one_out"] = loo

    # ---- 3. random 10-stock subsets of ex-ante universes
    report["random_subsets"] = {}
    for k, subs in subsets.items():
        prices, b = data[k]
        rf = prices["Close"]["^IRX"] / 100
        rows = []
        for sub in subs:
            m_eq, _ = R[next(it)]
            e_eq, _ = R[next(it)]
            bm = bench_eq(b, m_eq.index)
            m, e, v = stats(m_eq, rf), stats(e_eq, rf), stats(bm, rf)
            rows.append({"tickers": sub, "mom_cagr": m["cagr"], "ew_cagr": e["cagr"], "bench_cagr": v["cagr"],
                         "mom_sharpe": m["sharpe"], "ew_sharpe": e["sharpe"], "bench_sharpe": v["sharpe"],
                         "mom_dd": m["max_dd"], "ew_dd": e["max_dd"]})
        df = pd.DataFrame(rows)
        report["random_subsets"][k] = {
            "n": len(df),
            "beats_ew_cagr_pct": float((df.mom_cagr > df.ew_cagr).mean() * 100),
            "beats_ew_sharpe_pct": float((df.mom_sharpe > df.ew_sharpe).mean() * 100),
            "beats_bench_cagr_pct": float((df.mom_cagr > df.bench_cagr).mean() * 100),
            "beats_bench_sharpe_pct": float((df.mom_sharpe > df.bench_sharpe).mean() * 100),
            "median_excess_vs_ew": float((df.mom_cagr - df.ew_cagr).median()),
            "median_excess_vs_bench": float((df.mom_cagr - df.bench_cagr).median()),
            "p10_excess_vs_bench": float((df.mom_cagr - df.bench_cagr).quantile(0.1)),
            "p90_excess_vs_bench": float((df.mom_cagr - df.bench_cagr).quantile(0.9)),
            "median_mom_dd": float(df.mom_dd.median()), "median_ew_dd": float(df.ew_dd.median()),
            "bench_cagr": float(df.bench_cagr.iloc[0]), "bench_sharpe": float(df.bench_sharpe.iloc[0]),
        }

    # ---- 4. parameter neighbourhood on ex-ante universes
    report["param_grid"] = {}
    for k in ("top30_2019", "top30_2009"):
        prices, b = data[k]
        rf = prices["Close"]["^IRX"] / 100
        rows = []
        for p in grid:
            eq, _ = R[next(it)]
            s = stats(eq, rf)
            rows.append({"lookback": p["lookback"], "top_n": p["top_n"], "rebalance_every": p["rebalance_every"], **s})
        df = pd.DataFrame(rows)
        chosen = df[(df.lookback == 126) & (df.top_n == 2) & (df.rebalance_every == 10)].iloc[0]
        bm = stats(bench_eq(b, eq.index), rf)
        report["param_grid"][k] = {
            "rows": rows, "chosen_sharpe": float(chosen.sharpe), "chosen_cagr": float(chosen.cagr),
            "chosen_sharpe_rank": int((df.sharpe > chosen.sharpe).sum() + 1), "n": len(df),
            "share_beating_bench_sharpe": float((df.sharpe > bm["sharpe"]).mean() * 100),
            "median_sharpe": float(df.sharpe.median()), "bench_sharpe": bm["sharpe"], "bench_cagr": bm["cagr"],
        }

    (OUT / "mom_deepdive.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("leave_one_out",)}, indent=1)[:200])
    print("Wrote results/analysis/mom_deepdive.json")


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    main()
