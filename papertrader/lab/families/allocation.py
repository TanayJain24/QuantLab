"""Fixed-weight allocations, rebalanced on a schedule.

Classic mixes published long before 2014: 60/40 stocks/bonds; Harry Browne's Permanent Portfolio (1981);
Ray Dalio's All Weather (as described publicly ~2012-2014); an equal-weight multi-asset mix.
"""
from .base import LabStrategy

KEY, NAME, ENGINE = "allocation", "Fixed Allocation", "etf"
CROSS_SECTIONAL = False
HYPOTHESIS = "A diversified, periodically rebalanced mix beats VOO on a risk-adjusted basis."
UNIVERSE_NOTE = "SPY, TLT, IEF, SHY, GLD, DBC, EFA, VNQ (point-in-time; a missing fund's slice waits in cash)"
MIXES = {
    "60_40": {"SPY": 0.60, "IEF": 0.40},
    "all_weather": {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075},
    "permanent": {"SPY": 0.25, "TLT": 0.25, "GLD": 0.25, "SHY": 0.25},
    "equal_assets": {"SPY": 0.2, "EFA": 0.2, "IEF": 0.2, "DBC": 0.2, "VNQ": 0.2},
}
SPACE = {"mix": list(MIXES), "rebalance": [21, 63, 252]}
SEED = {"mix": "60_40", "rebalance": 63}
RATIONALE = {"mix": "Four widely published allocation recipes.", "rebalance": "Monthly, quarterly or yearly."}


def name_for(p):
    return f"Mix {p['mix'].replace('_', '/') if p['mix'] == '60_40' else p['mix'].replace('_', ' ')} r{p['rebalance']}"


class Allocation(LabStrategy):
    def __init__(self, mix, rebalance):
        self.p = dict(mix=mix, rebalance=rebalance)
        self.weights = MIXES[mix]
        self.universe = list(self.weights)
        self.warmup = 2
        self.day = 0
        self.name = name_for(self.p)
        parts = ", ".join(f"{w:.0%} {t}" for t, w in self.weights.items())
        self.description = f"Holds a fixed mix ({parts}) and rebalances back to it every {rebalance} trading days."
        self.rules = [f"Target mix: {parts}.", f"Rebalance every {rebalance} trading days.",
                      "A fund that didn't exist yet keeps its slice in cash."]
        self.last_cols = None

    def decide(self, closes):
        self.day += 1
        cols = tuple(self.tradable(closes))
        if (self.day - 1) % self.p["rebalance"] and cols == self.last_cols:
            return None
        self.last_cols = cols
        return {t: w for t, w in self.weights.items() if t in cols}


def build(p):
    return Allocation(**p)
