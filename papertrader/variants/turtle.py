"""Turtle family: evolves from "Turtle Breakout" (Donchian channel breakout across ETFs).

Search dimensions (all pre-registered, chosen from the published Turtle rules and common
trend-following practice, not from results): entry and exit channel lengths, risk per unit
of N (average daily move), cap per market, total leverage, and which set of markets to trade.
"""
from ..strategies import Strategy

FAMILY = "Turtle"
PARENT = "Turtle Breakout"
ENGINE = "stock"

UNIVERSES = {
    "macro5": ["SPY", "TLT", "GLD", "DBC", "UUP"],
    "core8": ["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP", "EEM", "EFA"],
    "wide10": ["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP", "EEM", "EFA", "IEF", "VNQ"],
}

SPACE = {
    "entry": [20, 40, 55, 80, 100, 150],
    "exit": [10, 15, 20, 30, 50],
    "risk": [0.005, 0.0075, 0.01, 0.015, 0.02],
    "max_weight": [0.2, 0.25, 0.35, 0.5],
    "max_gross": [1.0, 1.25, 1.5, 2.0],
    "universe": ["macro5", "core8", "wide10"],
}

SEED = {"entry": 55, "exit": 20, "risk": 0.01, "max_weight": 0.35, "max_gross": 1.5, "universe": "core8"}

RATIONALE = {
    "entry": "20 and 55 days are the original Turtle System 1 and System 2 breakouts; 40-150 days "
             "covers the slower Donchian channels used by later CTAs to cut false breakouts.",
    "exit": "10 and 20 days are the original Turtle exits (half to ~1/3 of the entry); 15-50 days "
            "spans faster vs. slower trailing exits that let longer-entry systems ride trends.",
    "risk": "0.5%-2% of equity per N is the standard Turtle/CTA unit size range; the Turtles used 1%, "
            "and more than ~2% per market makes drawdowns on correlated breakouts severe.",
    "max_weight": "20%-50% caps a single low-volatility market (e.g. bonds, dollar) from dominating "
                  "when 1/N sizing would ask for a huge position; 35% is the parent.",
    "max_gross": "1.0x (no margin) to 2.0x, the hard project limit; diversified trend followers "
                 "typically run 1-2x notional on ETFs.",
    "universe": "macro5 = one market per major asset class; core8 = parent; wide10 adds intermediate "
                "Treasuries and REITs for more diversification, all within ALLOWED_TICKERS.",
}

N_LEN = 20  # days in the average daily move ("N"), as in the parent


def name_for(p: dict) -> str:
    name = f"Turtle {p['entry']}/{p['exit']} r{p['risk'] * 100:g}% c{p['max_weight'] * 100:g}% g{p['max_gross']:g}"
    if p["universe"] != "core8":
        name += f" {p['universe']}"
    return name


class TurtleVariant(Strategy):
    family = "Evolved"

    def __init__(self, entry=55, exit=20, risk=0.01, max_weight=0.35, max_gross=1.5, universe="core8"):
        self.entry, self.exit, self.risk = entry, exit, risk
        self.max_weight, self.max_gross = max_weight, max_gross
        self.universe = list(UNIVERSES[universe])
        self.warmup = max(entry, exit, N_LEN) + 5
        self.held: dict[str, float] = {}
        self.name = name_for(dict(entry=entry, exit=exit, risk=risk, max_weight=max_weight,
                                  max_gross=max_gross, universe=universe))
        n_mk = len(self.universe)
        self.description = (f"Turtle-style trend follower: buys any of {n_mk} markets that breaks out to a new "
                            f"{entry}-day high, sells on a {exit}-day low, and sizes each position by how much "
                            f"it typically moves.")
        self.rules = [
            f"Buy when a market closes above its highest close of the previous {entry} days.",
            f"Sell when it closes below its lowest close of the previous {exit} days.",
            f"Size each position so a typical day's move ({N_LEN}-day average) costs {risk * 100:g}% of the "
            f"account; max {max_weight * 100:g}% per market.",
            f"Up to {max_gross:g}x leverage across {n_mk} markets: {', '.join(self.universe)}.",
            "Long only (the original Turtles also shorted).",
        ]

    def decide(self, closes):
        c = closes[self.universe]
        last = c.iloc[-1]
        hi = c.iloc[-(self.entry + 1):-1].max()
        lo = c.iloc[-(self.exit + 1):-1].min()
        n = c.diff().abs().iloc[-N_LEN:].mean()
        changed = False
        for t in self.universe:
            if t in self.held and last[t] < lo[t]:
                del self.held[t]
                changed = True
            elif t not in self.held and last[t] > hi[t] and n[t] > 0:
                self.held[t] = min(self.max_weight, self.risk * last[t] / n[t])
                changed = True
        return dict(self.held) if changed else None


def build(params: dict):
    p = {**SEED, **params}
    return TurtleVariant(entry=p["entry"], exit=p["exit"], risk=p["risk"], max_weight=p["max_weight"],
                         max_gross=p["max_gross"], universe=p["universe"])
