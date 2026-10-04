"""Run a strategy day by day over historical data with a paper broker."""
import numpy as np
import pandas as pd

from .broker import PaperBroker
from .strategies import Strategy

RATE_COL = "^IRX"  # 13-week T-bill yield in percent; cash earns it


def run_backtest(strategy: Strategy, prices: dict[str, pd.DataFrame], start_cash: float,
                 trade_start: pd.Timestamp, slippage_bps: float = 5.0):
    """Decide on day t's close, fill at day t+1's open. Returns (equity Series, broker).

    The strategy sees only its own tickers (plus the T-bill rate) up to and including day t.
    """
    opens, closes = prices["Open"], prices["Close"]
    cols = [c for c in strategy.universe + [RATE_COL] if c in closes.columns]
    view = closes[cols]
    rates = closes[RATE_COL] / 100 if RATE_COL in closes.columns else None
    dates = closes.index
    broker = PaperBroker(cash=start_cash, slippage_bps=slippage_bps)
    first = max(dates.searchsorted(trade_start), strategy.warmup)

    equity = {}
    pending = None  # weights decided yesterday, executed at today's open
    for i in range(first, len(dates)):
        date = dates[i]
        if pending is not None:  # None = model wants to hold
            broker.rebalance(date, pending, opens.iloc[i].to_dict(), max_gross=strategy.max_gross)
        if rates is not None and i > first:
            broker.accrue_interest(rates.iloc[i - 1])
        equity[date] = broker.equity(closes.iloc[i].to_dict())
        pending = strategy.decide(view.iloc[: i + 1])
    if not equity:
        raise ValueError(f"No trading days for {strategy.name}: need more history before --start")
    return pd.Series(equity, name=strategy.name), broker


def metrics(equity: pd.Series, broker, rf: pd.Series | None = None) -> dict:
    """Summary stats. Sharpe uses returns above the T-bill rate (`rf`, annual decimal) when given,
    so a model sitting in cash scores 0 instead of dividing by near-zero volatility."""
    daily = equity.pct_change().dropna()
    excess = daily - (rf.reindex(daily.index).ffill().fillna(0) / 252 if rf is not None else 0)
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    drawdown = equity / equity.cummax() - 1
    # Under 0.5% annual volatility is effectively cash: Sharpe 0
    sharpe = excess.mean() / daily.std() * np.sqrt(252) if daily.std() * np.sqrt(252) > 0.005 else 0.0
    return {
        "Model": equity.name,
        "Final $": equity.iloc[-1],
        "Total %": (equity.iloc[-1] / equity.iloc[0] - 1) * 100,
        "CAGR %": ((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) * 100 if years > 0 else 0.0,
        "Sharpe": sharpe,
        "Max DD %": drawdown.min() * 100,
        "Trades": len(broker.trades),
    }
