"""Trend following per asset (time-series momentum / moving-average timing).

Literature: Faber (2007) "A Quantitative Approach to Tactical Asset Allocation" (price vs 10-month SMA,
5 asset classes); Paul Tudor Jones's 200-day rule; Moskowitz, Ooi & Pedersen (2012) time-series momentum.
SEED = Faber GTAA: 5 asset classes, hold each above its 10-month (~210-day) average, monthly.
"""
from .base import BASKETS, LabStrategy, equal, inv_vol_weights

KEY, NAME, ENGINE = "trend", "Trend Timing", "etf"
CROSS_SECTIONAL = False
HYPOTHESIS = "Holding assets only while they trade above a long moving average reduces drawdowns enough to beat VOO risk-adjusted."
UNIVERSE_NOTE = "SPY alone, Faber's 5 asset classes, 8 macro ETFs or the 9 sector funds"
SPACE = {
    "basket": ["spy", "gtaa5", "multi8", "sectors"],
    "fast": [1, 20, 50],
    "slow": [100, 150, 210, 250],
    "buffer": [0.0, 0.01, 0.02],
    "weighting": ["equal", "inv_vol"],
    "rebalance": [5, 21],
}
SEED = {"basket": "gtaa5", "fast": 1, "slow": 210, "buffer": 0.0, "weighting": "equal", "rebalance": 21}
RATIONALE = {
    "basket": "One market (Tudor Jones), Faber's 5 asset classes, a wider macro set, or sectors.",
    "fast": "1 = today's price vs the average (Faber); 20/50 = crossover of two averages.",
    "slow": "100-250 days spans the common 5- to 12-month trend filters.",
    "buffer": "Require price 0-2% beyond the average to cut whipsaw trades.",
    "weighting": "Fixed slices vs inverse-volatility slices.",
    "rebalance": "Weekly or monthly checks.",
}


def name_for(p):
    sig = f"{p['slow']}d" if p["fast"] == 1 else f"{p['fast']}/{p['slow']}"
    b = f" b{p['buffer']:.0%}" if p["buffer"] else ""
    return f"Trend {p['basket']} {sig}{b} {'EW' if p['weighting'] == 'equal' else 'IV'} r{p['rebalance']}"


class Trend(LabStrategy):
    def __init__(self, basket, fast, slow, buffer, weighting, rebalance):
        self.p = dict(basket=basket, fast=fast, slow=slow, buffer=buffer, weighting=weighting, rebalance=rebalance)
        self.universe = list(BASKETS[basket])
        self.warmup = slow + 2
        self.day = 0
        self.held: set[str] = set()
        self.name = name_for(self.p)
        sig = f"its {slow}-day average" if fast == 1 else f"its {fast}-day average is above its {slow}-day average"
        self.description = f"Owns each fund in its basket only while it is in an uptrend ({sig}); otherwise holds cash."
        self.rules = [f"Basket: {', '.join(self.universe)}.",
                      f"Every {rebalance} trading days, hold a fund if {('its price is above ' + sig) if fast == 1 else sig}"
                      + (f" by more than {buffer:.0%}; sell when it falls {buffer:.0%} below." if buffer else "."),
                      "Each fund has a fixed slice of the account" if weighting == "equal" else
                      "Slices are sized inversely to each fund's volatility",
                      "Cash earns the T-bill rate."]

    def decide(self, closes):
        self.day += 1
        if (self.day - 1) % self.p["rebalance"]:
            return None
        cols = self.tradable(closes)
        fast = closes[cols].iloc[-self.p["fast"]:].mean()
        slow = closes[cols].iloc[-self.p["slow"]:].mean()
        b = self.p["buffer"]
        for t in cols:
            if fast[t] > slow[t] * (1 + b):
                self.held.add(t)
            elif fast[t] < slow[t] * (1 - b):
                self.held.discard(t)
        self.held &= set(cols)
        n = len(self.universe)
        if self.p["weighting"] == "equal":
            return {t: 1 / n for t in self.held}
        w = inv_vol_weights(closes, self.held) if self.held else {}
        return {t: v * len(self.held) / n for t, v in w.items()}


def build(p):
    return Trend(**p)
