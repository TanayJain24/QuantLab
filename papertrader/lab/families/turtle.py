"""Turtle-style breakout trend following (Dennis & Eckhardt, 1983; rules public since Faith 2007).

SEED = Turtle System 2: enter on a 55-day high, exit on a 20-day low, 1% risk per daily move unit.
"""
from .base import BASKETS, LabStrategy

KEY, NAME, ENGINE = "turtle", "Breakout (Turtle)", "etf"
CROSS_SECTIONAL = True
HYPOTHESIS = "Buying breakouts to new highs and exiting on breakdowns across many markets beats VOO risk-adjusted."
UNIVERSE_NOTE = "8 macro ETFs or the 9 sector funds (point-in-time)"
SPACE = {
    "basket": ["multi8", "sectors"],
    "entry": [20, 55, 100],
    "exit": [10, 20, 50],
    "risk": [0.005, 0.01, 0.015],
    "cap": [0.2, 0.35, 0.5],
    "gross": [1.0, 1.5, 2.0],
}
SEED = {"basket": "multi8", "entry": 55, "exit": 20, "risk": 0.01, "cap": 0.35, "gross": 1.5}
RATIONALE = {
    "basket": "Diversified macro markets (closest to the original futures) or sectors.",
    "entry": "System 1 (20), System 2 (55) or a slower 100-day breakout.",
    "exit": "Exit on a 10/20/50-day low.",
    "risk": "Share of the account risked per average daily move (0.5-1.5%).",
    "cap": "Maximum slice per market.",
    "gross": "Total exposure cap (the Turtles used leverage).",
}


def name_for(p):
    return f"Breakout {p['basket']} {p['entry']}/{p['exit']} r{p['risk']:.1%} c{p['cap']:.0%} g{p['gross']}"


class Turtle(LabStrategy):
    def __init__(self, basket, entry, exit, risk, cap, gross):
        self.p = dict(basket=basket, entry=entry, exit=exit, risk=risk, cap=cap, gross=gross)
        self.universe = list(BASKETS[basket])
        self.max_gross = gross
        self.warmup = max(entry, exit) + 22
        self.held: dict[str, float] = {}
        self.name = name_for(self.p)
        self.description = (f"Buys any fund breaking out to a new {entry}-day high and sells it on a {exit}-day low, "
                            f"sizing each so a typical day's move costs {risk:.1%} of the account.")
        self.rules = [f"Buy when a fund closes above its highest close of the previous {entry} days.",
                      f"Sell when it closes below its lowest close of the previous {exit} days.",
                      f"Size: {risk:.1%} of the account per average daily move, at most {cap:.0%} per fund, "
                      f"{gross}x total.", "Long only; cash earns the T-bill rate."]

    def decide(self, closes):
        cols = self.tradable(closes)
        c = closes[cols]
        if len(c) < self.p["entry"] + 2:
            return None
        last = c.iloc[-1]
        hi, lo = c.iloc[-self.p["entry"] - 1:-1].max(), c.iloc[-self.p["exit"] - 1:-1].min()
        n = c.diff().abs().iloc[-20:].mean()
        changed = False
        for t in list(self.held):
            if t not in cols or last[t] < lo[t]:
                del self.held[t]
                changed = True
        for t in cols:
            if t not in self.held and last[t] > hi[t] and n[t] > 0:
                self.held[t] = min(self.p["cap"], self.p["risk"] * last[t] / n[t])
                changed = True
        return dict(self.held) if changed else None


def build(p):
    return Turtle(**p)
