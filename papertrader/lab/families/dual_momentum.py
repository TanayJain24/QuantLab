"""Antonacci's Global Equities Momentum (dual momentum), published 2012-2014.

SEED = GEM: if US stocks' 12-month return beats T-bills, hold the stronger of US / international stocks;
otherwise hold bonds. Monthly.
"""
from .base import LabStrategy, momentum

KEY, NAME, ENGINE = "dual_momentum", "Dual Momentum", "etf"
CROSS_SECTIONAL = False
HYPOTHESIS = "Switching between US stocks, international stocks and bonds by 12-month momentum beats VOO risk-adjusted."
UNIVERSE_NOTE = "SPY, EFA, and a safe asset (AGG, IEF or SHY)"
SPACE = {"lookback": [126, 189, 252], "safe": ["AGG", "IEF", "SHY"], "rebalance": [10, 21]}
SEED = {"lookback": 252, "safe": "AGG", "rebalance": 21}
RATIONALE = {"lookback": "6, 9 or 12 months (Antonacci uses 12).", "safe": "The 'risk-off' asset: aggregate, "
             "intermediate or short bonds.", "rebalance": "Biweekly or monthly."}


def name_for(p):
    return f"Dual Mom {p['lookback']}d safe {p['safe']} r{p['rebalance']}"


class DualMomentum(LabStrategy):
    def __init__(self, lookback, safe, rebalance):
        self.p = dict(lookback=lookback, safe=safe, rebalance=rebalance)
        self.universe = ["SPY", "EFA", safe]
        self.warmup = lookback + 2
        self.day, self.last = 0, None
        self.name = name_for(self.p)
        self.description = (f"Holds whichever of US or international stocks is stronger over {lookback} days, but "
                            f"only if US stocks beat T-bills; otherwise holds {safe} bonds.")
        self.rules = [f"Every {rebalance} trading days, compare {lookback}-day returns of SPY and EFA with T-bills.",
                      "If SPY beat T-bills: hold the better of SPY and EFA (100%).", f"Otherwise hold {safe} (100%)."]

    def decide(self, closes):
        self.day += 1
        if (self.day - 1) % self.p["rebalance"]:
            return None
        cols = self.tradable(closes)
        mom = momentum(closes[cols], self.p["lookback"])
        hurdle = self.tbill(closes) * self.p["lookback"] / 252
        if "SPY" in mom and mom["SPY"] > hurdle:
            pick = "EFA" if "EFA" in mom and mom["EFA"] > mom["SPY"] else "SPY"
        else:
            pick = self.p["safe"] if self.p["safe"] in cols else None
        if pick == self.last:
            return None
        self.last = pick
        return {pick: 1.0} if pick else {}


def build(p):
    return DualMomentum(**p)
