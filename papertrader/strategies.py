"""Trading models. Each one sees closing prices of its own tickers up to and including
today and returns target portfolio weights {ticker: fraction_of_equity}, or None to keep
current holdings untouched. Weights are executed at the NEXT day's open, so a model
cannot peek at the future.

To add a model: subclass Strategy, implement decide(), register it in ALL_STRATEGIES
(or in legends.ALL_LEGENDS).
"""
import pandas as pd

STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "JNJ", "WMT"]


class Strategy:
    name = "base"
    family = "Stock rules"
    warmup = 1              # trading days of history needed before the first decision
    universe: list[str] = []  # tickers this model may trade (it sees only these)
    max_gross = 1.0         # total position size allowed, as a multiple of the account (>1 = margin)
    description = ""        # one plain-English sentence for the dashboard
    rules: list[str] = []   # the concrete rules it follows

    def decide(self, closes: pd.DataFrame) -> dict[str, float] | None:
        raise NotImplementedError


class PickSetStrategy(Strategy):
    """Helper for models that pick a set of tickers: only trades when the set changes."""

    def __init__(self):
        self.last_picks = None

    def hold_if_unchanged(self, picks, weights: dict[str, float]) -> dict[str, float] | None:
        picks = frozenset(picks)
        if picks == self.last_picks:
            return None
        self.last_picks = picks
        return weights


def equal_weight(tickers) -> dict[str, float]:
    tickers = list(tickers)
    return {t: 1 / len(tickers) for t in tickers} if tickers else {}


def sma(closes: pd.DataFrame | pd.Series, n: int):
    return closes.iloc[-n:].mean()


class BuyAndHold(Strategy):
    """Split money evenly across every stock on day one and never touch it."""
    name = "Equal-Weight Hold"
    description = "Splits the money evenly across the 10 stocks on day one and never trades again."
    rules = ["Day one: buy an equal dollar amount of every stock.", "Never sells or rebalances."]

    def __init__(self, tickers=STOCKS):
        self.universe = list(tickers)
        self.bought = False

    def decide(self, closes):
        if self.bought:
            return None
        self.bought = True
        return equal_weight(self.universe)


class SMACrossover(PickSetStrategy):
    """Hold a stock while its fast moving average is above its slow one."""

    def __init__(self, fast: int = 50, slow: int = 200, tickers=STOCKS):
        super().__init__()
        self.universe = list(tickers)
        self.fast, self.slow = fast, slow
        self.name = f"SMA {fast}/{slow}"
        self.warmup = slow
        self.description = (f"Trend follower: owns a stock only while its {fast}-day average price "
                            f"is above its {slow}-day average, meaning it's in an uptrend.")
        self.rules = [f"Each day, compare each stock's {fast}-day and {slow}-day average closing price.",
                      "Own every stock whose short average is above its long average, split evenly.",
                      "Sell a stock when its short average drops below the long one."]

    def decide(self, closes):
        c = closes[self.universe]
        fast, slow = sma(c, self.fast), sma(c, self.slow)
        picks = c.columns[fast > slow]
        return self.hold_if_unchanged(picks, equal_weight(picks))


class Momentum(Strategy):
    """Every ~month, hold the top-N stocks by trailing return (if positive)."""

    def __init__(self, lookback: int = 126, top_n: int = 3, rebalance_every: int = 21, tickers=STOCKS):
        self.universe = list(tickers)
        self.lookback, self.top_n, self.every = lookback, top_n, rebalance_every
        self.name = f"Momentum top{top_n}"
        self.warmup = lookback + 1
        self.day = 0
        self.description = (f"Rides winners: every month, owns the {top_n} stocks that went up the "
                            f"most over the past ~6 months.")
        self.rules = [f"Every {rebalance_every} trading days, rank stocks by their {lookback}-day return.",
                      f"Hold the top {top_n} in equal amounts (only ones that are up).",
                      "Swap out anything that fell out of the top group."]

    def decide(self, closes):
        self.day += 1
        if (self.day - 1) % self.every:
            return None
        c = closes[self.universe]
        ret = c.iloc[-1] / c.iloc[-self.lookback - 1] - 1
        return equal_weight(ret[ret > 0].nlargest(self.top_n).index)


def ALL_STRATEGIES(tickers=STOCKS) -> list[Strategy]:
    """Fresh instances of the stock models (strategies keep state)."""
    return [BuyAndHold(tickers), SMACrossover(50, 200, tickers), Momentum(tickers=tickers)]
