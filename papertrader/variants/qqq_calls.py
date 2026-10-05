"""QQQ trend-calls variant family: evolves multi_options.TrendCalls(alloc=0.60).

Pre-registered search space (fixed before any results were looked at). Ranges follow common
practice for using long calls as a leveraged trend position: in-the-money deltas so the option
tracks the index, 1.5-6 month expiries to limit time decay, and standard trend filters.
"""
from ..multi_options import Leg, OptStrategy, Order, sma, strike_for_delta

FAMILY = "QQQ Calls"
PARENT = "QQQ Trend Calls (60%)"
ENGINE = "multi"

SPACE = {
    "alloc": [0.2, 0.3, 0.4, 0.5, 0.6],
    "delta": [0.5, 0.6, 0.7, 0.8],
    "dte": [45, 60, 90, 120, 180],
    "roll_dte": [15, 30, 45],
    "trend": ["20/100", "50/150", "50/200", "100/200"],
    "underlying": ["QQQ", "SPY"],
}

SEED = {"alloc": 0.6, "delta": 0.7, "dte": 90, "roll_dte": 30, "trend": "50/200", "underlying": "QQQ"}

RATIONALE = {
    "alloc": "Share of the account in option premium: 20-60% spans mild to aggressive leverage; above 60% "
             "a single bad trend break can erase most of the account.",
    "delta": "0.5 is at the money (most leverage, most decay); 0.8 is deep in the money (tracks the index, "
             "least decay). The classic 'stock replacement' range.",
    "dte": "45-180 days: shorter expiries decay fastest; longer ones cost more but need fewer rolls.",
    "roll_dte": "Roll before the last weeks, when time decay accelerates (15-45 days left).",
    "trend": "Standard fast/slow moving-average pairs used for trend filters (20/100 to 100/200).",
    "underlying": "Nasdaq-100 (QQQ) or the broader S&P 500 (SPY), the two most liquid index options.",
}


def name_for(p: dict) -> str:
    return f"{p['underlying']} Calls {p['alloc']:.0%} d{p['delta']:.1f} {p['dte']}d r{p['roll_dte']} {p['trend']}"


class EvolvedTrendCalls(OptStrategy):
    """Long calls while the index is in an uptrend; same logic as TrendCalls, every knob exposed."""

    def __init__(self, alloc, delta, dte, roll_dte, trend, underlying, tag="calls"):
        self.alloc, self.delta, self.dte, self.u, self.tag = alloc, delta, dte, underlying, tag
        self.roll_dte = min(roll_dte, dte // 2)  # can't roll later than half-way to expiry
        self.fast, self.slow = (int(x) for x in trend.split("/"))
        self.family = "Evolved"
        self.name = name_for(dict(alloc=alloc, delta=delta, dte=dte, roll_dte=roll_dte, trend=trend,
                                  underlying=underlying))
        self.description = (f"A leveraged trend bet on {underlying}: holds a {delta:.0%}-delta call while the index "
                            f"is trending up and goes to cash when the trend breaks.")
        self.rules = [
            f"Only when {underlying} is above its {self.fast}-day average and the {self.fast}-day is above the "
            f"{self.slow}-day.",
            f"Buy a {delta:.0%}-delta call {dte} days out.",
            f"Spend {alloc:.0%} of the account on premium; the rest stays in cash earning the T-bill rate.",
            f"Sell when {underlying} closes below its {self.fast}-day average; roll to a new call with "
            f"{self.roll_dte} days left.",
        ]

    def _uptrend(self, today, hist):
        f, s = sma(hist, self.u, self.fast), sma(hist, self.u, self.slow)
        return today[self.u] > f > s

    def decide(self, date, today, hist, open_positions):
        if any(p.tag == self.tag for p in open_positions) or not self._uptrend(today, hist):
            return []
        S, vol = today[self.u], today[f"{self.u}_vol"]
        K = strike_for_delta(self.u, "C", S, self.dte, vol, self.delta)
        return [Order(self.u, [Leg("C", K, 1)], self.dte, self.alloc, self.tag)]

    def should_exit(self, pos, date, today, hist):
        if pos.tag != self.tag:
            return None
        if today[pos.u] < sma(hist, pos.u, self.fast):
            return "trend broke"
        if (pos.expiry - date).days <= self.roll_dte:
            return "roll"
        return None


def build(params: dict) -> OptStrategy:
    return EvolvedTrendCalls(**params)
