"""Rules-based versions of famous investors' publicly described methods.

These are approximations of how each investor has described their approach in
interviews, books and papers. None of them is the investor's actual trading book.
All trade ETFs through the same paper broker (decide on the close, fill at the next
open), and idle cash earns the T-bill rate.

Removed after testing (trailed VOO on both return and Sharpe from most start dates):
Dalio All Weather, Antonacci Dual Momentum, Faber GTAA, Minervini Trend Template.
"""
from .strategies import STOCKS, PickSetStrategy, Strategy, sma

RATE = "^IRX"


class Legend(Strategy):
    family = "Legends"


class DruckenmillerMacro(Legend):
    name = "Druckenmiller-Style Macro"
    universe = ["SPY", "QQQ", "TLT", "GLD", "UUP", "DBC", "EEM"]
    max_gross = 1.5
    warmup = 253
    description = ("Follows the Fed and concentrates: puts big money behind the one or two strongest "
                   "macro trends (stocks, bonds, gold, dollar, commodities), uses leverage when money is "
                   "easy, and cuts losers fast.")
    rules = ["Liquidity check: if the 3-month T-bill rate rose more than 0.5 points in 6 months, the Fed is tightening.",
             "While tightening, avoid long bonds (TLT) and the Nasdaq (QQQ), and use no leverage.",
             "Every week, rank assets above their 200-day average by 3- and 6-month momentum; hold the top 2 (60/40).",
             "Up to 1.5x leverage when money is easy and SPY is above its 200-day average.",
             "Sell any position that falls 10% from its best close since buying."]

    def __init__(self):
        self.day = 0
        self.peaks: dict[str, float] = {}
        self.blocked: set[str] = set()
        self.target: dict[str, float] = {}

    def decide(self, closes):
        c, last = closes[self.universe], closes[self.universe].iloc[-1]
        stopped = []
        for t in list(self.peaks):
            self.peaks[t] = max(self.peaks[t], last[t])
            if last[t] < self.peaks[t] * 0.90:
                stopped.append(t)
        weekly = self.day % 5 == 0
        self.day += 1
        if not stopped and not weekly:
            return None
        if weekly:
            self.blocked = set()
        self.blocked |= set(stopped)

        if weekly:
            irx = closes[RATE]
            tightening = irx.iloc[-1] - irx.iloc[-127] > 0.5
            mom = 0.5 * (last / c.iloc[-64] - 1) + 0.5 * (last / c.iloc[-127] - 1)
            above = last > sma(c, 200)
            eligible = [t for t in self.universe if above[t] and mom[t] > 0 and t not in self.blocked
                        and not (tightening and t in ("TLT", "QQQ"))]
            top = list(mom[eligible].nlargest(2).index)
            gross = 1.5 if not tightening and last["SPY"] > sma(c["SPY"], 200) else 1.0
            splits = [0.6, 0.4] if len(top) == 2 else [1.0]
            new = {t: s * gross for t, s in zip(top, splits)}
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


class TudorJones200(PickSetStrategy, Legend):
    name = "Tudor Jones 200-Day Rule"
    universe = ["SPY"]
    warmup = 200
    description = ("Paul Tudor Jones's best-known rule: \"my metric for everything is the 200-day moving "
                   "average.\" Own the market above it, sit in T-bills below it.")
    rules = ["Every day, compare SPY's close with its 200-day average.",
             "Above it: 100% in SPY. Below it: 100% in cash earning the T-bill rate."]

    def __init__(self):
        PickSetStrategy.__init__(self)

    def decide(self, closes):
        s = closes["SPY"]
        picks = ["SPY"] if s.iloc[-1] > sma(s, 200) else []
        return self.hold_if_unchanged(picks, {"SPY": 1.0} if picks else {})


class TurtleBreakout(Legend):
    name = "Turtle Breakout"
    universe = ["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP", "EEM", "EFA"]
    max_gross = 1.5
    warmup = 60
    description = ("Richard Dennis's Turtle traders: buy any market that breaks out to a new 55-day high, "
                   "sell when it breaks a 20-day low, and size every position by how much it moves.")
    rules = ["Buy when a market closes above its highest close of the previous 55 days.",
             "Sell when it closes below its lowest close of the previous 20 days.",
             "Size each position so a typical day's move (20-day average) costs 1% of the account; max 35% per market.",
             "Up to 1.5x leverage across 8 markets: stocks, Nasdaq, bonds, gold, commodities, dollar, emerging, international.",
             "Long only (the original Turtles also shorted)."]

    def __init__(self):
        self.held: dict[str, float] = {}

    def decide(self, closes):
        c, last = closes[self.universe], closes[self.universe].iloc[-1]
        hi55, lo20 = c.iloc[-56:-1].max(), c.iloc[-21:-1].min()
        n = c.diff().abs().iloc[-20:].mean()
        changed = False
        for t in self.universe:
            if t in self.held and last[t] < lo20[t]:
                del self.held[t]
                changed = True
            elif t not in self.held and last[t] > hi55[t] and n[t] > 0:
                self.held[t] = min(0.35, 0.01 * last[t] / n[t])
                changed = True
        return dict(self.held) if changed else None


def ALL_LEGENDS() -> list[Strategy]:
    return [DruckenmillerMacro(), TudorJones200(), TurtleBreakout()]


LEGEND_TICKERS = sorted({t for s in ALL_LEGENDS() for t in s.universe} - set(STOCKS))
