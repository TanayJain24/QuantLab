"""Momentum variant family: evolves strategies.Momentum (lookback 126, top 3, monthly rebalance).

Pre-registered search space (fixed before any results were looked at). Ranges come from the
cross-sectional / time-series momentum literature (Jegadeesh-Titman 1993, Asness-Moskowitz-
Pedersen 2013, Antonacci dual momentum, Faber 200-day filter), not from backtest results.
"""
import numpy as np

from ..strategies import STOCKS, Strategy, equal_weight

FAMILY = "Momentum"
PARENT = "Momentum top3"
ENGINE = "stock"

SPACE = {
    "lookback": [63, 126, 189, 252],
    "skip": [0, 5, 21],
    "top_n": [1, 2, 3, 4, 5],
    "rebalance_every": [5, 10, 21, 42, 63],
    "weighting": ["equal", "inv_vol"],
    "filter": ["positive", "tbill", "tbill_regime"],
}

SEED = {"lookback": 126, "skip": 0, "top_n": 3, "rebalance_every": 21,
        "weighting": "equal", "filter": "positive"}

RATIONALE = {
    "lookback": "3-12 month formation windows are the standard range where price momentum is documented; "
                "shorter windows hit 1-month reversal, longer ones fade into long-term reversal.",
    "skip": "Skipping the latest week or month (12-1 style) avoids the well-known short-term reversal effect.",
    "top_n": "With a 10-stock universe, 1-5 names spans concentrated to half-the-universe diversification.",
    "rebalance_every": "Weekly to quarterly (5-63 trading days) trades off signal freshness against turnover costs.",
    "weighting": "Inverse-volatility weights are the common simple risk-parity alternative to equal weights.",
    "filter": "Absolute momentum: hold only if the return beats 0 (parent) or T-bills; optional SPY>200-day "
              "regime filter moves to cash in bear markets (Faber/Antonacci-style trend filters).",
}

VOL_WINDOW = 63      # ~3 months of daily returns for inverse-volatility weights
REGIME_SMA = 200     # SPY 200-day moving average
RATE = "^IRX"


def name_for(p: dict) -> str:
    lb = f"{p['lookback']}-{p['skip']}" if p["skip"] else f"{p['lookback']}"
    w = "EW" if p["weighting"] == "equal" else "IV"
    f = {"positive": "", "tbill": " >Tbill", "tbill_regime": " >Tbill+SPY200"}[p["filter"]]
    return f"Mom {lb}d top{p['top_n']} r{p['rebalance_every']} {w}{f}"


class EvolvedMomentum(Strategy):
    """Generalised Momentum top-N with skip window, weighting and absolute/regime filters."""

    def __init__(self, lookback, skip, top_n, rebalance_every, weighting, filter):
        self.tickers = list(STOCKS)
        self.regime = filter == "tbill_regime"
        self.universe = self.tickers + (["SPY"] if self.regime else [])
        self.lookback, self.skip, self.top_n, self.every = lookback, skip, top_n, rebalance_every
        self.weighting, self.filter = weighting, filter
        self.family = "Evolved"
        need = lookback + skip + 1
        if weighting == "inv_vol":
            need = max(need, VOL_WINDOW + 1)
        if self.regime:
            need = max(need, REGIME_SMA)
        self.warmup = need
        self.day = 0
        self.name = name_for(dict(lookback=lookback, skip=skip, top_n=top_n, rebalance_every=rebalance_every,
                                  weighting=weighting, filter=filter))
        skip_txt = f", ignoring the most recent {skip} days," if skip else ""
        self.description = (f"Rides winners: every {rebalance_every} trading days it owns the {top_n} stocks "
                            f"that rose the most over the past {lookback} days{skip_txt} if they clear its filter.")
        hurdle = "went up" if filter == "positive" else "beat the T-bill return over the same period"
        self.rules = [
            f"Every {rebalance_every} trading days, rank the 10 stocks by their {lookback}-day return"
            + (f" measured up to {skip} days ago." if skip else "."),
            f"Keep the top {top_n}, but only the ones that {hurdle}.",
            ("Split money evenly between them." if weighting == "equal" else
             f"Size each one inversely to its {VOL_WINDOW}-day volatility, so calmer stocks get more money."),
        ]
        if self.regime:
            self.rules.append("If SPY is below its 200-day average, sit in cash instead.")
        self.rules.append("Swap out anything that fell out of the top group; cash earns the T-bill rate.")

    def decide(self, closes):
        self.day += 1
        if (self.day - 1) % self.every:
            return None
        c = closes[self.tickers]
        end = len(c) - 1 - self.skip
        ret = c.iloc[end] / c.iloc[end - self.lookback] - 1
        if self.filter == "positive":
            hurdle = 0.0
        else:
            rate = closes[RATE].ffill().iloc[-1] / 100 if RATE in closes.columns else 0.0
            hurdle = (0.0 if np.isnan(rate) else rate) * self.lookback / 252
        picks = ret[ret > hurdle].nlargest(self.top_n).index
        if self.regime:
            spy = closes["SPY"]
            if not spy.iloc[-1] > spy.iloc[-REGIME_SMA:].mean():
                picks = picks[:0]
        if self.weighting == "equal" or len(picks) == 0:
            weights = equal_weight(picks)
        else:
            vol = c[list(picks)].iloc[-VOL_WINDOW - 1:].pct_change().std()
            inv = (1 / vol.replace(0, np.nan)).dropna()
            weights = {t: float(v / inv.sum()) for t, v in inv.items()} if len(inv) else equal_weight(picks)
        return weights


def build(params: dict) -> Strategy:
    return EvolvedMomentum(**params)
