"""Fit option-pricing parameters per underlying from real option quotes.

For each underlying with a CBOE volatility index, take the live chain about 35
days out and fit:
  iv_scale  - at-the-money implied vol / vol index level
  skew_put  - how fast IV rises for strikes below spot:  iv = atm * (1 - skew_put * ln(K/S))
  skew_call - same for strikes above spot
  slippage  - median half bid/ask spread of the out-of-the-money options ($/share)

Writes papertrader/calibration.json, used by papertrader/multi_options.py.
    .venv/bin/python calibrate.py
"""
import json
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from papertrader.multi_options import UNDERLYINGS, bs_price

OUT = Path(__file__).resolve().parent / "papertrader" / "calibration.json"


def implied_vol(kind, S, K, T, price):
    lo, hi = 0.01, 3.0
    if price <= max(S - K, 0) if kind == "C" else price <= max(K - S, 0):
        return None
    for _ in range(60):
        m = (lo + hi) / 2
        if bs_price(kind, S, K, T, m) > price:
            hi = m
        else:
            lo = m
    return (lo + hi) / 2


def fit(u: str, vol_index: str) -> dict:
    t = yf.Ticker(u)
    hist = yf.download([u, vol_index], period="5d", auto_adjust=False, progress=False, threads=False)["Close"].dropna()
    asof = hist.index[-1]
    S, V = float(hist[u].iloc[-1]), float(hist[vol_index].iloc[-1]) / 100
    exps = pd.to_datetime(list(t.options))
    expiry = exps[np.argmin(abs((exps - asof).days - 35))]
    T = (expiry - asof).days / 365
    ch = t.option_chain(expiry.strftime("%Y-%m-%d"))

    rows = []
    for kind, df in (("P", ch.puts), ("C", ch.calls)):
        for r in df.itertuples():
            K = float(r.strike)
            otm = (kind == "P" and K <= S) or (kind == "C" and K >= S)
            if not otm or not (0.85 * S <= K <= 1.15 * S) or r.bid <= 0 or r.ask <= 0:
                continue
            mid = (r.bid + r.ask) / 2
            iv = implied_vol(kind, S, K, T, mid)
            if iv:
                rows.append((kind, K, iv, (r.ask - r.bid) / 2))
    df = pd.DataFrame(rows, columns=["kind", "K", "iv", "half_spread"])
    near = df.iloc[(df.K - S).abs().argsort()[:2]]
    atm = float(near.iv.mean())
    x = np.log(df.K / S)
    y = df.iv / atm - 1  # model: y = -skew * x
    put, call = df.kind == "P", df.kind == "C"
    skew_put = float(-(x[put] * y[put]).sum() / (x[put] ** 2).sum())
    skew_call = float(-(x[call] * y[call]).sum() / (x[call] ** 2).sum())
    res = {"asof": str(asof.date()), "expiry": str(expiry.date()), "days": int((expiry - asof).days),
           "spot": round(S, 2), "vol_index": round(V * 100, 2), "atm_iv": round(atm * 100, 2),
           "iv_scale": round(atm / V, 3), "skew_put": round(skew_put, 2), "skew_call": round(skew_call, 2),
           "slippage": round(float(df.half_spread.median()), 3), "quotes_used": len(df)}
    print(f"  {u}: {res}")
    return res


def main():
    out = {}
    for u, cfg in UNDERLYINGS.items():
        try:
            out[u] = fit(u, cfg["vol"])
        except Exception as e:
            print(f"  {u}: calibration failed ({e}); using defaults")
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
