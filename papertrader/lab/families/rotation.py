"""Momentum rotation across ETFs (relative strength).

Literature (all before 2014): Jegadeesh & Titman (1993) 3-12 month momentum; Moskowitz & Grinblatt (1999)
industry momentum; Faber (2010) "Relative Strength Strategies for Investing" sector rotation; the standard
12-1 momentum skips the latest month (short-term reversal). SEED = 12-1 sector momentum, top 3, monthly.
"""
from .base import BASKETS, LabStrategy, equal, momentum

KEY, NAME, ENGINE = "rotation", "ETF Momentum Rotation", "etf"
CROSS_SECTIONAL = True
HYPOTHESIS = ("ETFs that rose most over the past 3-12 months keep outperforming for the next months "
              "(cross-sectional momentum), net of costs, versus holding VOO.")
UNIVERSE_NOTE = "sector SPDRs or a 23-ETF multi-asset list; point-in-time (a fund is tradable after 260 days)"
SPACE = {
    "basket": ["sectors", "all"],
    "lookback": [63, 126, 189, 252],
    "skip": [0, 21],
    "top_n": [1, 2, 3, 4, 5],
    "rebalance": [10, 21, 63],
    "filter": ["none", "tbill", "tbill_regime"],
}
SEED = {"basket": "sectors", "lookback": 252, "skip": 21, "top_n": 3, "rebalance": 21, "filter": "none"}
RATIONALE = {
    "basket": "Sector rotation (Moskowitz-Grinblatt) or a broad multi-asset list (Faber).",
    "lookback": "3-12 month formation windows are where momentum is documented.",
    "skip": "Skipping the latest month avoids short-term reversal (12-1 convention).",
    "top_n": "1-5 holdings: concentrated to diversified.",
    "rebalance": "Biweekly, monthly or quarterly.",
    "filter": "Absolute momentum: only hold if it beat T-bills; optional SPY 200-day regime filter.",
}


def name_for(p):
    f = {"none": "", "tbill": " >Tbill", "tbill_regime": " >Tbill+200d"}[p["filter"]]
    sk = f"-{p['skip']}" if p["skip"] else ""
    return f"Rotation {p['basket']} {p['lookback']}{sk}d top{p['top_n']} r{p['rebalance']}{f}"


class Rotation(LabStrategy):
    def __init__(self, basket, lookback, skip, top_n, rebalance, filter):
        self.p = dict(basket=basket, lookback=lookback, skip=skip, top_n=top_n, rebalance=rebalance, filter=filter)
        self.universe = list(BASKETS[basket]) + (["SPY"] if filter == "tbill_regime" and "SPY" not in BASKETS[basket] else [])
        self.picks_from = BASKETS[basket]
        self.warmup = lookback + skip + 2
        self.day = 0
        self.name = name_for(self.p)
        self.description = (f"Holds the {top_n} strongest {'sector funds' if basket == 'sectors' else 'funds'} by "
                            f"{lookback}-day return{' (skipping the last month)' if skip else ''}, rechecked every "
                            f"{rebalance} trading days.")
        self.rules = [f"Every {rebalance} trading days, rank the funds by return over {lookback} days"
                      + (f" ending {skip} days ago." if skip else "."),
                      f"Hold the top {top_n} in equal amounts."]
        if filter != "none":
            self.rules.append("Only hold a fund whose return beat T-bills over the same period; the rest sits in cash.")
        if filter == "tbill_regime":
            self.rules.append("Go fully to cash when SPY is below its 200-day average.")

    def decide(self, closes):
        self.day += 1
        if (self.day - 1) % self.p["rebalance"]:
            return None
        cols = self.tradable(closes, self.picks_from)
        if not cols:
            return {}
        mom = momentum(closes[cols], self.p["lookback"], self.p["skip"])
        if self.p["filter"] != "none":
            mom = mom[mom > self.tbill(closes) * self.p["lookback"] / 252]
        picks = mom.nlargest(self.p["top_n"]).index
        if self.p["filter"] == "tbill_regime" and "SPY" in closes.columns:
            spy = closes["SPY"]
            if not spy.iloc[-1] > spy.iloc[-200:].mean():
                picks = picks[:0]
        return equal(picks)


def build(p):
    return Rotation(**p)
