"""Multi-asset options strategies: SPY, QQQ, gold (GLD) and oil (USO).

Pricing is Black-Scholes. Each underlying's implied vol comes from its own CBOE
volatility index (VIX, VXN, GVZ, OVX), scaled and skewed using parameters fitted
to that underlying's real option chain (calibrate.py -> calibration.json).
Fills pay the fitted half bid/ask spread per leg (scaled with the price level) plus
$0.65 per contract per leg. Trades where costs would eat over MAX_COST_SHARE of the
premium are skipped, as a real trader would.

No-lookahead rules: on day t, strategies get `hist` = data up to and including
day t and nothing later. Expiries come from the calendar (entry + dte, rolled back
to Friday). Trades fill at day t's close. audit.py re-runs them on truncated data.
"""
import json
from dataclasses import dataclass, field
from math import erf, exp, log, sqrt
from pathlib import Path

import pandas as pd
import yfinance as yf

from .data import CACHE_DIR

UNDERLYINGS = {
    "SPY": {"vol": "^VIX", "label": "S&P 500"},
    "QQQ": {"vol": "^VXN", "label": "Nasdaq-100"},
    "GLD": {"vol": "^GVZ", "label": "Gold"},
    "USO": {"vol": "^OVX", "label": "Oil"},
}
DEFAULTS = {"iv_scale": 0.9, "skew_put": 3.0, "skew_call": 1.0, "slippage": 0.03}
RISK_FREE = 0.03
COMMISSION = 0.65
MAX_COST_SHARE = 0.30  # skip trades where the bid/ask cost exceeds 30% of the premium
_CAL_FILE = Path(__file__).resolve().parent / "calibration.json"
CALIBRATION = json.loads(_CAL_FILE.read_text()) if _CAL_FILE.exists() else {}


def params(u: str) -> dict:
    return {**DEFAULTS, **{k: v for k, v in CALIBRATION.get(u, {}).items() if k in DEFAULTS}}


COST_MULT = 1.0  # stress tests raise this (e.g. 3.0 = triple bid/ask costs)


def slippage(u: str, S: float) -> float:
    """Half bid/ask per leg, scaled from the calibration-day price to today's price."""
    cal = CALIBRATION.get(u)
    base = params(u)["slippage"] * COST_MULT
    return base * S / cal["spot"] if cal and cal.get("spot") else base


# ---------------------------------------------------------------- pricing
def _ncdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def bs_price(kind: str, S: float, K: float, T: float, vol: float, r: float = RISK_FREE) -> float:
    if T <= 0 or vol <= 0:
        return max(S - K, 0.0) if kind == "C" else max(K - S, 0.0)
    d1 = (log(S / K) + (r + vol * vol / 2) * T) / (vol * sqrt(T))
    d2 = d1 - vol * sqrt(T)
    if kind == "C":
        return S * _ncdf(d1) - K * exp(-r * T) * _ncdf(d2)
    return K * exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def bs_delta(kind: str, S: float, K: float, T: float, vol: float, r: float = RISK_FREE) -> float:
    if T <= 0 or vol <= 0:
        return (1.0 if S > K else 0.0) if kind == "C" else (-1.0 if S < K else 0.0)
    d1 = (log(S / K) + (r + vol * vol / 2) * T) / (vol * sqrt(T))
    return _ncdf(d1) if kind == "C" else _ncdf(d1) - 1


def option_iv(u: str, S: float, K: float, vol_index: float) -> float:
    p = params(u)
    skew = p["skew_put"] if K < S else p["skew_call"]
    return vol_index / 100 * p["iv_scale"] * min(2.5, max(0.5, 1 - skew * log(K / S)))


def option_price(u: str, kind: str, S: float, K: float, days: int, vol_index: float) -> float:
    return bs_price(kind, S, K, max(days, 0) / 365, option_iv(u, S, K, vol_index))


def strike_step(S: float) -> float:
    return 1.0 if S >= 50 else 0.5


def round_strike(K: float, S: float) -> float:
    step = strike_step(S)
    return round(K / step) * step


def strike_for_delta(u: str, kind: str, S: float, days: int, vol_index: float, target: float) -> float:
    """Listed-style strike whose |delta| is closest to `target` (e.g. 0.16)."""
    step, T = strike_step(S), max(days, 1) / 365
    absdelta = lambda K: abs(bs_delta(kind, S, K, T, option_iv(u, S, K, vol_index)))
    K = round_strike(S, S)
    # |delta| falls as calls move up and as puts move down; walk whichever way approaches the target
    away = step if kind == "C" else -step
    move = away if target < absdelta(K) else -away
    best, best_err = K, abs(absdelta(K) - target)
    for _ in range(int(0.6 * S / step)):
        K += move
        if K <= 0:
            break
        err = abs(absdelta(K) - target)
        if err >= best_err:
            break  # moving further only gets worse
        best, best_err = K, err
    return best


# ---------------------------------------------------------------- data
def load_market(start: str, end: str | None = None) -> pd.DataFrame:
    """Columns: <U> (close), <U>_vol (vol index) for every underlying, and rate (T-bill yield)."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"multi_irx_{start}_{end or 'today'}.pkl"
    if cache.exists() and end is not None:
        return pd.read_pickle(cache)
    tickers = list(UNDERLYINGS) + [c["vol"] for c in UNDERLYINGS.values()] + ["^IRX"]
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False, threads=False)
    df = pd.DataFrame({**{u: raw["Close"][u] for u in UNDERLYINGS},
                       **{f"{u}_vol": raw["Close"][c["vol"]] for u, c in UNDERLYINGS.items()},
                       "rate": raw["Close"]["^IRX"] / 100}).dropna()
    if df.empty:
        raise ValueError("No multi-asset data downloaded; retry")
    df.to_pickle(cache)
    return df


# ---------------------------------------------------------------- positions
@dataclass
class Leg:
    kind: str
    strike: float
    qty: int  # +1 long, -1 short (per contract)


@dataclass
class Order:
    u: str
    legs: list[Leg]
    dte: int
    risk_frac: float              # max loss of this trade as a fraction of the account
    tag: str
    take_profit: float | None = None  # close when profit >= this x basis (credit or debit paid)
    stop_loss: float | None = None    # close when loss >= this x basis


@dataclass
class Position:
    u: str
    legs: list[Leg]
    entry_date: pd.Timestamp
    expiry: pd.Timestamp
    contracts: int
    fill: float        # structure value per share paid at entry (negative = credit received)
    mid: float         # structure mid value at entry; stops/targets are measured from here
    max_loss: float    # per share
    tag: str
    take_profit: float | None
    stop_loss: float | None

    def value(self, S: float, vol: float, date: pd.Timestamp) -> float:
        days = (self.expiry - date).days
        return sum(l.qty * option_price(self.u, l.kind, S, l.strike, days, vol) for l in self.legs)

    @property
    def basis(self) -> float:
        return abs(self.mid)


def expiry_for(date: pd.Timestamp, dte: int) -> pd.Timestamp:
    e = date + pd.Timedelta(days=dte)
    return e - pd.Timedelta(days=e.weekday() - 4) if e.weekday() >= 5 else e


def structure_max_loss(legs: list[Leg], fill: float) -> float:
    """Worst case per share at expiry for a defined-risk structure."""
    strikes = sorted({l.strike for l in legs})
    test_prices = [0.0] + strikes + [strikes[-1] * 3]
    payoff = lambda S: sum(l.qty * (max(S - l.strike, 0) if l.kind == "C" else max(l.strike - S, 0)) for l in legs)
    return max(fill - min(payoff(S) for S in test_prices), 0.01)


# ---------------------------------------------------------------- strategies
class OptStrategy:
    name = "base"
    family = "Options"
    description = ""
    rules: list[str] = []
    max_total_risk = 1.0  # cap on the sum of open max losses, as a fraction of the account

    def decide(self, date, today, hist, open_positions) -> list[Order]:
        return []

    def should_exit(self, pos: Position, date, today, hist) -> str | None:
        return None


def sma(hist: pd.DataFrame, u: str, n: int) -> float:
    return float(hist[u].iloc[-n:].mean()) if len(hist) >= n else float("nan")


class TrendCalls(OptStrategy):
    """Leveraged trend following with deep-ish calls on QQQ."""

    def __init__(self, alloc=0.40, tag="calls"):
        self.alloc, self.tag = alloc, tag
        self.name = f"QQQ Trend Calls ({alloc:.0%})"
        self.description = ("A leveraged bet on the Nasdaq: buys QQQ call options while it's trending up, "
                            "so gains and losses are several times QQQ's own. Gets out when the trend breaks.")
        self.rules = ["Only when QQQ is above its 50-day average and the 50-day is above the 200-day.",
                      "Buy a 70-delta call 90 days out (in the money, so it tracks QQQ closely).",
                      f"Spend {alloc:.0%} of the account on premium; the rest stays in cash.",
                      "Sell when QQQ closes below its 50-day average; roll to a new call when 30 days are left."]

    def _uptrend(self, today, hist):
        s50, s200 = sma(hist, "QQQ", 50), sma(hist, "QQQ", 200)
        return today["QQQ"] > s50 > s200

    def decide(self, date, today, hist, open_positions):
        if any(p.tag == self.tag for p in open_positions) or not self._uptrend(today, hist):
            return []
        S, vol = today["QQQ"], today["QQQ_vol"]
        K = strike_for_delta("QQQ", "C", S, 90, vol, 0.70)
        return [Order("QQQ", [Leg("C", K, 1)], 90, self.alloc, self.tag)]

    def should_exit(self, pos, date, today, hist):
        if pos.tag != self.tag:
            return None
        if today["QQQ"] < sma(hist, "QQQ", 50):
            return "trend broke"
        if (pos.expiry - date).days <= 30:
            return "roll"
        return None


def ALL_MULTI() -> list[OptStrategy]:
    # Removed after testing (trailed VOO on both return and Sharpe from most start dates):
    # bull put spreads, 4-asset iron condors, high-IV condors, trend calls + put spreads.
    return [TrendCalls(0.40), TrendCalls(0.60)]


# ---------------------------------------------------------------- engine
@dataclass
class MultiTrade:
    underlying: str
    entry_date: str
    exit_date: str
    strikes: str
    contracts: int
    entry: float   # per share: + debit paid, - credit received
    pnl: float
    reason: str


@dataclass
class MultiAccount:
    cash: float
    positions: list[Position] = field(default_factory=list)
    trades: list[MultiTrade] = field(default_factory=list)


def _describe(legs: list[Leg]) -> str:
    return "/".join(f"{'-' if l.qty < 0 else '+'}{l.strike:g}{l.kind}" for l in sorted(legs, key=lambda l: l.strike))


def run_multi_backtest(strat: OptStrategy, data: pd.DataFrame, start_cash: float, trade_start: pd.Timestamp):
    acct = MultiAccount(cash=start_cash)
    equity = {}
    dates = data.index
    first = dates.searchsorted(trade_start)

    for i in range(first, len(dates)):
        date = dates[i]
        today = data.iloc[i]
        hist = data.iloc[: i + 1]
        if i > first and acct.cash > 0:  # idle cash earns the T-bill rate
            acct.cash *= 1 + data["rate"].iloc[i - 1] / 252

        def close(pos: Position, reason: str, settle: bool):
            S, vol = today[pos.u], today[f"{pos.u}_vol"]
            slip = 0.0 if settle else slippage(pos.u, S) * len(pos.legs)
            value = pos.value(S, vol, pos.expiry if settle else date) - slip
            fees = COMMISSION * len(pos.legs) * pos.contracts * (1 if settle else 2)  # entry (+ exit) commissions
            acct.cash += value * 100 * pos.contracts - (0 if settle else COMMISSION * len(pos.legs) * pos.contracts)
            pnl = (value - pos.fill) * 100 * pos.contracts - fees
            acct.trades.append(MultiTrade(pos.u, str(pos.entry_date.date()), str(date.date()), _describe(pos.legs),
                                          pos.contracts, round(float(pos.fill), 2), round(float(pnl), 2), reason))
            acct.positions.remove(pos)

        # 1) exits
        for pos in list(acct.positions):
            if date >= pos.expiry:
                close(pos, "expired", settle=True)
                continue
            pnl = pos.value(today[pos.u], today[f"{pos.u}_vol"], date) - pos.mid
            if pos.take_profit is not None and pnl >= pos.take_profit * pos.basis:
                close(pos, "take profit", settle=False)
            elif pos.stop_loss is not None and -pnl >= pos.stop_loss * pos.basis:
                close(pos, "stop loss", settle=False)
            else:
                reason = strat.should_exit(pos, date, today, hist)
                if reason:
                    close(pos, reason, settle=False)

        # 2) entries
        equity_now = acct.cash + sum(p.value(today[p.u], today[f"{p.u}_vol"], date) * 100 * p.contracts
                                     for p in acct.positions)
        for order in strat.decide(date, today, hist, acct.positions):
            S, vol = today[order.u], today[f"{order.u}_vol"]
            if any(l.strike is None or l.strike <= 0 for l in order.legs):
                continue
            expiry = expiry_for(date, order.dte)
            days = (expiry - date).days
            mid = sum(l.qty * option_price(order.u, l.kind, S, l.strike, days, vol) for l in order.legs)
            cost = slippage(order.u, S) * len(order.legs)
            if cost > MAX_COST_SHARE * abs(mid):
                continue  # bid/ask would eat too much of the premium
            fill = mid + cost  # pay the spread on every leg
            if all(l.qty > 0 for l in order.legs):
                max_loss = fill  # long options: can lose what was paid
            elif fill < 0:
                max_loss = structure_max_loss(order.legs, fill)
            else:
                continue  # a credit trade with no credit left after costs
            reserved = sum(p.max_loss * 100 * p.contracts for p in acct.positions)
            budget = min(equity_now * order.risk_frac, equity_now * strat.max_total_risk - reserved)
            n = int(budget // (max_loss * 100)) if max_loss > 0 else 0
            fees = COMMISSION * len(order.legs) * n
            if n > 0 and fill > 0 and fill * 100 * n + fees > acct.cash:
                n = int((acct.cash - fees) // (fill * 100))
            if n <= 0:
                continue
            acct.cash -= fill * 100 * n + COMMISSION * len(order.legs) * n
            acct.positions.append(Position(order.u, order.legs, date, expiry, n, fill, mid, max_loss, order.tag,
                                           order.take_profit, order.stop_loss))

        # 3) mark to market
        equity[date] = acct.cash + sum(p.value(today[p.u], today[f"{p.u}_vol"], date) * 100 * p.contracts
                                       for p in acct.positions)

    last = data.iloc[-1]
    for p in acct.positions:
        unreal = (p.value(last[p.u], last[f"{p.u}_vol"], data.index[-1]) - p.fill) * 100 * p.contracts
        acct.trades.append(MultiTrade(p.u, str(p.entry_date.date()), "open", _describe(p.legs), p.contracts,
                                      round(float(p.fill), 2), round(float(unreal), 2), "still open"))
    return pd.Series(equity, name=strat.name), acct
