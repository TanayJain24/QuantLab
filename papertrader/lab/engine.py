"""Lab backtest engine for ETF / stock strategies.

Same rules as papertrader.backtest (decide on the close, fill at a later open, slippage, T-bill interest,
optional margin) plus:
  - point-in-time universe: on each date a strategy only sees tickers with ELIGIBLE_AFTER days of history
    (and, if `member_mask` is given, that were index members that day)
  - `delay`: extra days between decision and fill (robustness gate)
  - `exclude`: drop tickers (leave-one-out gate)
  - per-asset profit attribution (concentration gate)
  - a held ticker whose data ends is sold at its last price
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..broker import PaperBroker
from .config import CASH, ELIGIBLE_AFTER, RATE, SLIPPAGE_BPS
from .data import eligible_mask


@dataclass
class Result:
    equity: pd.Series
    trades: list = field(default_factory=list)
    pnl_by_asset: dict = field(default_factory=dict)

    @property
    def n_fills(self) -> int:
        return len(self.trades)


def _eligibility(snap) -> pd.DataFrame:
    if "_elig" not in snap:
        snap["_elig"] = eligible_mask(snap["prices"], ELIGIBLE_AFTER)
    return snap["_elig"]


def run(strategy, snap, start, end=None, cash=CASH, slippage_bps=SLIPPAGE_BPS, delay=0, exclude=(),
        member_mask: pd.DataFrame | None = None) -> Result:
    prices = snap["prices"]
    close, opn = prices["Close"], prices["Open"]
    if end is not None:
        close, opn = close.loc[:end], opn.loc[:end]
    elig = _eligibility(snap).reindex(close.index)
    universe = [t for t in strategy.universe if t in close.columns and t not in set(exclude)]
    elig_u = elig[universe].to_numpy()
    if member_mask is not None:
        elig_u &= member_mask.reindex(index=close.index, columns=universe).fillna(False).to_numpy(bool)
    view = close[universe + [RATE]]
    rates = close[RATE] / 100
    last_close = close[universe].ffill()
    dates = close.index
    first = max(int(dates.searchsorted(pd.Timestamp(start))), getattr(strategy, "warmup", 1))
    broker = PaperBroker(cash=cash, slippage_bps=slippage_bps)
    queue: list[tuple[int, dict]] = []
    equity, pnl = {}, {}
    prev_px = None
    for i in range(first, len(dates)):
        date = dates[i]
        px_close = last_close.iloc[i]
        # a holding whose data stopped (delisted / merged): sell at the last price
        gone = [t for t in broker.positions if np.isnan(close.at[date, t])]
        if gone:
            keep = {t: sh * float(px_close[t]) for t, sh in broker.positions.items() if t not in gone}
            total = broker.cash + sum(keep.values()) + sum(broker.positions[t] * float(px_close[t]) for t in gone)
            broker.rebalance(date, {t: v / total for t, v in keep.items()},
                             {t: float(px_close[t]) for t in broker.positions}, max_gross=strategy.max_gross)
        while queue and queue[0][0] <= i:
            _, w = queue.pop(0)
            ok = {t: v for t, v in w.items() if t in universe and not np.isnan(opn.at[date, t])}
            fill_px = {t: float(opn.at[date, t]) if not np.isnan(opn.at[date, t]) else float(px_close[t])
                       for t in set(ok) | set(broker.positions)}
            broker.rebalance(date, ok, fill_px, max_gross=strategy.max_gross)
        if i > first:
            broker.accrue_interest(float(rates.iloc[i - 1]) if not np.isnan(rates.iloc[i - 1]) else 0.0)
            for t, sh in broker.positions.items():
                pnl[t] = pnl.get(t, 0.0) + sh * (float(px_close[t]) - float(prev_px[t]))
        equity[date] = broker.cash + sum(sh * float(px_close[t]) for t, sh in broker.positions.items())
        prev_px = px_close
        cols = [universe[k] for k in np.flatnonzero(elig_u[i])]
        w = strategy.decide(view.iloc[: i + 1][cols + [RATE]])
        if w is not None:
            queue.append((i + 1 + delay, dict(w)))
    eq = pd.Series(equity, name=getattr(strategy, "name", "model"))
    return Result(eq, [(t.date, t.ticker, t.shares, t.price) for t in broker.trades], pnl)
