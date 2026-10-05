"""Druckenmiller-style macro: follow liquidity, concentrate in the strongest trends, cut losers.

Based on Druckenmiller's public talks (liquidity drives markets, concentrate when right, cut losses
fast). SEED = the hand-built legend's settings, whose ingredients (200-day filter, 3/6-month momentum,
10% stop, 1.5x gross) are textbook values, not fitted.
"""
import numpy as np

from .base import BASKETS, LabStrategy
from ..config import RATE

KEY, NAME, ENGINE = "macro", "Macro Concentrated", "etf"
CROSS_SECTIONAL = True
HYPOTHESIS = ("Concentrating in the 1-3 strongest macro trends, with leverage only when the Fed is easing and a "
              "trailing stop, beats VOO risk-adjusted.")
UNIVERSE_NOTE = "SPY, QQQ, TLT, GLD, UUP, DBC, EEM (point-in-time)"
SPACE = {
    "top_k": [1, 2, 3],
    "max_gross": [1.0, 1.25, 1.5],
    "stop": [0.06, 0.08, 0.10, 0.15],
    "mom": ["21/63", "63/126", "126/252"],
    "tight": [0.25, 0.5, 1.0],
    "rebalance": [5, 10, 21],
}
SEED = {"top_k": 2, "max_gross": 1.5, "stop": 0.10, "mom": "63/126", "tight": 0.5, "rebalance": 5}
RATIONALE = {
    "top_k": "Concentration: 1-3 positions.",
    "max_gross": "Leverage when money is easy: none to 1.5x.",
    "stop": "Trailing stop from the best close: 6-15%.",
    "mom": "Momentum blend: 1/3, 3/6 or 6/12 months.",
    "tight": "Rise in the 3-month T-bill rate over 6 months that counts as Fed tightening (0.25-1 point).",
    "rebalance": "Weekly to monthly.",
}


def name_for(p):
    return f"Macro top{p['top_k']} {p['max_gross']}x stop{p['stop']:.0%} m{p['mom']} t{p['tight']} r{p['rebalance']}"


class Macro(LabStrategy):
    def __init__(self, top_k, max_gross, stop, mom, tight, rebalance):
        self.p = dict(top_k=top_k, max_gross=max_gross, stop=stop, mom=mom, tight=tight, rebalance=rebalance)
        self.universe = list(BASKETS["macro7"])
        self.max_gross = max_gross
        self.m1, self.m2 = (int(x) for x in mom.split("/"))
        self.warmup = max(self.m2, 200) + 2
        self.day, self.peaks, self.target, self.blocked = 0, {}, {}, set()
        self.name = name_for(self.p)
        self.description = (f"Follows the Fed and concentrates: holds the {top_k} strongest macro trend(s), up to "
                            f"{max_gross}x leverage when money is easy, and sells anything {stop:.0%} off its high.")
        self.rules = [f"Fed tightening = 3-month T-bill rate up more than {tight} points in 6 months; then skip long "
                      f"bonds and the Nasdaq and use no leverage.",
                      f"Every {rebalance} trading days, rank funds above their 200-day average by {self.m1}/{self.m2}-day "
                      f"momentum and hold the top {top_k}.",
                      f"Sell a holding that falls {stop:.0%} from its best close since buying."]

    def decide(self, closes):
        cols = self.tradable(closes)
        last = closes[cols].iloc[-1]
        stopped = []
        for t in list(self.peaks):
            if t not in last.index:
                stopped.append(t)
                continue
            self.peaks[t] = max(self.peaks[t], last[t])
            if last[t] < self.peaks[t] * (1 - self.p["stop"]):
                stopped.append(t)
        due = self.day % self.p["rebalance"] == 0
        self.day += 1
        if not stopped and not due:
            return None
        if due:
            self.blocked = set()
        self.blocked |= set(stopped)
        if due:
            c = closes[cols]
            irx = closes[RATE].ffill()
            tightening = len(irx) > 127 and irx.iloc[-1] - irx.iloc[-127] > self.p["tight"]
            mom = 0.5 * (last / c.iloc[-self.m1 - 1] - 1) + 0.5 * (last / c.iloc[-self.m2 - 1] - 1)
            above = last > c.iloc[-200:].mean()
            ok = [t for t in cols if above[t] and mom[t] > 0 and t not in self.blocked
                  and not (tightening and t in ("TLT", "QQQ")) and not np.isnan(mom[t])]
            top = list(mom[ok].nlargest(self.p["top_k"]).index)
            spy_up = "SPY" in cols and last["SPY"] > c["SPY"].iloc[-200:].mean()
            gross = self.p["max_gross"] if (not tightening and spy_up) else 1.0
            new = {t: gross / len(top) for t in top}
        else:
            new = {t: w for t, w in self.target.items() if t not in stopped}
        for t in new:
            self.peaks.setdefault(t, last[t])
        for t in list(self.peaks):
            if t not in new:
                del self.peaks[t]
        if set(new) == set(self.target) and not stopped:
            return None
        self.target = new
        return new


def build(p):
    return Macro(**p)
