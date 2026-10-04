"""Bias audit: is any model peeking at the future, and is option pricing fair?

1. Lookahead test - rerun every model on data truncated at a cutoff date. If a model
   only uses past data, its account value up to the cutoff must be identical to the
   full-data run. Any difference means it used information from after the cutoff.
2. Pricing calibration - compare the model's option prices with real SPY option
   quotes (yfinance chain, last close).
3. Weekly fly edge - per-trade P&L at a fixed 1 contract, and the implied-vol
   scale at which the edge disappears.

Writes results/audit.json, which run.py embeds in the dashboard.
    .venv/bin/python audit.py
"""
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import yfinance as yf

from papertrader.backtest import run_backtest
from papertrader.data import load_prices
from papertrader.options import (ALL_VARIANTS, IV_SCALE, Leg, load_spy_vix, run_options_backtest,
                                 structure_value)
from papertrader.multi_options import ALL_MULTI, CALIBRATION, load_market, run_multi_backtest
from papertrader.legends import ALL_LEGENDS, LEGEND_TICKERS
from papertrader.strategies import ALL_STRATEGIES, STOCKS


def stock_models():
    return ALL_STRATEGIES() + ALL_LEGENDS()



def lookahead_options(df: pd.DataFrame, start: pd.Timestamp, n_cuts: int = 8) -> list[dict]:
    dates = df.loc[start:].index
    cuts = [dates[int(i)] for i in np.linspace(len(dates) * 0.1, len(dates) - 2, n_cuts)]
    out = []
    for v in ALL_VARIANTS:
        full, _ = run_options_backtest(v, df, 10_000, start)
        worst = 0.0
        for cut in cuts:
            part, _ = run_options_backtest(v, df.loc[:cut], 10_000, start)
            worst = max(worst, float((full.loc[:cut] - part).abs().max()))
        out.append({"model": v.name, "cutoffs": len(cuts), "max_diff": round(worst, 6), "pass": worst < 1e-6})
        print(f"  lookahead {v.name:28s} max diff ${worst:.6f}  {'PASS' if worst < 1e-6 else 'FAIL'}")
    return out


def lookahead_multi(start: pd.Timestamp, n_cuts: int = 6) -> list[dict]:
    data = load_market((start - pd.DateOffset(years=2)).strftime("%Y-%m-%d"))
    dates = data.loc[start:].index
    cuts = [dates[int(i)] for i in np.linspace(len(dates) * 0.1, len(dates) - 2, n_cuts)]
    out = []
    for i, strat in enumerate(ALL_MULTI()):
        full, _ = run_multi_backtest(strat, data, 10_000, start)
        worst = 0.0
        for cut in cuts:
            part, _ = run_multi_backtest(ALL_MULTI()[i], data.loc[:cut], 10_000, start)
            worst = max(worst, float((full.loc[:cut] - part).abs().max()))
        out.append({"model": strat.name, "cutoffs": len(cuts), "max_diff": round(worst, 6), "pass": worst < 1e-6})
        print(f"  lookahead {strat.name:28s} max diff ${worst:.6f}  {'PASS' if worst < 1e-6 else 'FAIL'}")
    return out


def lookahead_stocks(start: pd.Timestamp) -> list[dict]:
    prices = load_prices(STOCKS + LEGEND_TICKERS + ["^IRX"], (start - pd.DateOffset(years=2)).strftime("%Y-%m-%d"), None)
    dates = prices["Close"].loc[start:].index
    cuts = [dates[len(dates) // 3], dates[2 * len(dates) // 3]]
    out = []
    for i, strat in enumerate(stock_models()):
        full, _ = run_backtest(strat, prices, 10_000, start)
        worst = 0.0
        for cut in cuts:
            fresh = stock_models()[i]  # strategies keep state, so start each run fresh
            trunc = {k: v.loc[:cut] for k, v in prices.items()}
            part, _ = run_backtest(fresh, trunc, 10_000, start)
            worst = max(worst, float((full.loc[:cut] - part).abs().max()))
        out.append({"model": strat.name, "cutoffs": len(cuts), "max_diff": round(worst, 6), "pass": worst < 1e-6})
        print(f"  lookahead {strat.name:28s} max diff ${worst:.6f}  {'PASS' if worst < 1e-6 else 'FAIL'}")
    return out


def calibrate(df: pd.DataFrame) -> dict | None:
    """Compare model vs real SPY quotes for the 7-day weekly iron fly."""
    try:
        t = yf.Ticker("SPY")
        last_date, last = df.index[-1], df.iloc[-1]
        S, vols = float(last["spy"]), (float(last["vix9d"]), float(last["vix"]))
        target = last_date + pd.Timedelta(days=7)
        exps = pd.to_datetime(list(t.options))
        expiry = exps[np.argmin(abs(exps - target))]
        chain = t.option_chain(expiry.strftime("%Y-%m-%d"))
        K, w = round(S), round(S * 0.03)
        days = (expiry - last_date).days

        def mid(df_, k):
            r = df_[df_.strike == k].iloc[0]
            return float((r.bid + r.ask) / 2), float(r.ask - r.bid)

        (c, cs), (p, ps) = mid(chain.calls, K), mid(chain.puts, K)
        (cw, cws), (pw, pws) = mid(chain.calls, K + w), mid(chain.puts, K - w)
        real_straddle, real_fly = c + p, c + p - cw - pw
        legs = [Leg("C", K, -1), Leg("P", K, -1), Leg("C", K + w, 1), Leg("P", K - w, 1)]
        model_fly = -structure_value(legs, S, vols, days)
        model_straddle = -structure_value(legs[:2], S, vols, days)

        lo, hi = 0.3, 1.5  # iv scale that reproduces the real straddle
        for _ in range(50):
            m = (lo + hi) / 2
            if -structure_value(legs[:2], S, vols, days, m) > real_straddle:
                hi = m
            else:
                lo = m
        print(f"  calibration {expiry.date()} ({days}d): real fly credit ${real_fly:.2f} vs model ${model_fly:.2f}; "
              f"real straddle ${real_straddle:.2f} vs model ${model_straddle:.2f}; best-fit iv scale {lo:.3f}")
        return {"quote_date": str(last_date.date()), "expiry": str(expiry.date()), "days": days,
                "spot": round(S, 2), "strikes": f"{K - w}P/{K}C/{K}P/{K + w}C",
                "real_fly": round(real_fly, 2), "model_fly": round(model_fly, 2),
                "real_straddle": round(real_straddle, 2), "model_straddle": round(model_straddle, 2),
                "fit_iv_scale": round(lo, 3), "iv_scale_used": IV_SCALE,
                "avg_spread": round(float(np.mean([cs, ps, cws, pws])), 3)}
    except Exception as e:  # network / market data problems shouldn't break the audit
        print(f"  calibration skipped: {e}")
        return None


def weekly_edge(df: pd.DataFrame, start: pd.Timestamp) -> dict:
    one_lot = next(v for v in ALL_VARIANTS if v.name == "Weekly Iron Fly (1 lot)")

    def total_pnl(scale):
        _, acct = run_options_backtest(replace(one_lot, iv_scale=scale), df, 1_000_000, start)
        return [t.pnl for t in acct.trades if t.reason != "still open"]

    pnls = total_pnl(IV_SCALE)
    lo, hi = 0.5, IV_SCALE * 1.3  # bisection: scale where total P&L hits zero
    for _ in range(25):
        m = (lo + hi) / 2
        if sum(total_pnl(m)) > 0:
            hi = m
        else:
            lo = m
    arr = np.array(pnls)
    res = {"trades": len(arr), "avg_pnl": round(float(arr.mean()), 2), "median_pnl": round(float(np.median(arr)), 2),
           "win_rate": round(float((arr > 0).mean() * 100), 1), "worst": round(float(arr.min()), 2),
           "best": round(float(arr.max()), 2), "total": round(float(arr.sum()), 2),
           "breakeven_iv_scale": round(lo, 3), "iv_scale_used": IV_SCALE,
           "margin_pct": round((1 - lo / IV_SCALE) * 100, 1)}
    print(f"  weekly 1-lot: {res}")
    return res


def main():
    os.makedirs("results", exist_ok=True)
    start = pd.Timestamp("2020-01-01")
    df = load_spy_vix("2019-11-01", None)
    print("Lookahead test: options")
    opt = lookahead_options(df, start)
    print("Lookahead test: stock rules and legends (2024 start to keep it quick)")
    stk = lookahead_stocks(pd.Timestamp("2024-01-01"))
    print("Lookahead test: multi-asset options")
    mul = lookahead_multi(start)
    print("Pricing calibration vs real SPY quotes")
    cal = calibrate(df)
    print("Weekly fly edge at 1 contract")
    edge = weekly_edge(df, start)
    audit = {"lookahead": opt + stk + mul, "calibration": cal, "weekly_edge": edge,
             "multi_calibration": CALIBRATION,
             "edge_period": f"{start.date()} to {df.index[-1].date()}"}
    with open("results/audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    print("Saved results/audit.json")


if __name__ == "__main__":
    main()
