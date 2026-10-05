"""Macro family: evolves from legends.DruckenmillerMacro.

Same skeleton as the parent (weekly cross-asset momentum ranking, 200-day trend filter,
Fed-tightening regime switch that removes duration/growth and leverage, trailing stops),
with a small pre-registered grid over the knobs a macro trader would actually argue about.
SEED reproduces the parent exactly.
"""
from ..legends import RATE
from ..strategies import Strategy, sma

FAMILY = "Macro"
PARENT = "Druckenmiller-Style Macro"
ENGINE = "stock"

CORE = ["SPY", "QQQ", "TLT", "GLD", "UUP", "DBC", "EEM"]
EXTRA = ["IEF", "EFA", "VNQ"]
UNIVERSES = {"core7": CORE, "plus3": CORE + EXTRA}
# Assets avoided while the Fed is tightening: long duration and rate-sensitive growth/real estate.
RATE_SENSITIVE = {"TLT", "QQQ", "IEF", "VNQ"}
SPLITS = {1: [1.0], 2: [0.6, 0.4], 3: [0.5, 0.3, 0.2]}

SPACE = {
    "top_k": [1, 2, 3],
    "max_gross": [1.0, 1.25, 1.5, 1.75, 2.0],
    "trail_stop": [0.06, 0.08, 0.10, 0.12, 0.15, 0.20],
    "mom": ["21/63", "63/126", "63/252", "126/252"],
    "tighten": [0.25, 0.5, 0.75, 1.0, 1.5],
    "universe": ["core7", "plus3"],
}

SEED = {"top_k": 2, "max_gross": 1.5, "trail_stop": 0.10, "mom": "63/126",
        "tighten": 0.5, "universe": "core7"}

RATIONALE = {
    "top_k": "Druckenmiller concentrates in 1-2 big ideas; 3 tests whether a little diversification helps.",
    "max_gross": "Leverage in easy-money regimes from none (1.0x) up to a 2.0x cap typical of Reg-T margin.",
    "trail_stop": "Trailing stops of 6-20% span roughly 1-3 monthly volatilities of the ETFs traded.",
    "mom": "Standard 1-12 month time-series/cross-asset momentum horizons from the academic literature.",
    "tighten": "A 25bp-150bp 6-month rise in T-bill yield spans one quarter-point hike up to a full hiking cycle.",
    "universe": "Optionally add intermediate Treasuries, developed ex-US equity and REITs as extra macro sleeves.",
}


def _lookbacks(mom: str):
    a, b = mom.split("/")
    return int(a), int(b)


def name_for(params: dict) -> str:
    p = params
    u = "" if p["universe"] == "core7" else " +3"
    return (f"Macro k{p['top_k']} g{p['max_gross']:g} s{p['trail_stop'] * 100:g}% "
            f"m{p['mom']} t{p['tighten']:g}{u}")


class MacroVariant(Strategy):
    family = "Evolved"

    def __init__(self, params: dict):
        self.params = dict(params)
        self.top_k = int(params["top_k"])
        self.gross_easy = float(params["max_gross"])
        self.stop = float(params["trail_stop"])
        self.short_lb, self.long_lb = _lookbacks(params["mom"])
        self.tighten = float(params["tighten"])
        self.universe = list(UNIVERSES[params["universe"]])
        self.max_gross = max(1.0, self.gross_easy)
        self.warmup = max(253, self.long_lb + 1, 201)
        self.name = name_for(params)
        u = ("stocks, Nasdaq, bonds, gold, dollar, commodities, emerging markets" if params["universe"] == "core7"
             else "stocks, Nasdaq, long and medium bonds, gold, dollar, commodities, emerging and developed ex-US markets, real estate")
        self.description = (f"A Druckenmiller-style macro variant that backs the {self.top_k} strongest trending "
                            f"markets among {len(self.universe)} ETFs, uses up to {self.gross_easy:g}x leverage when "
                            f"money is easy, and cuts any position that drops {self.stop * 100:g}% from its peak.")
        split = SPLITS[self.top_k]
        split_txt = "/".join(f"{s * 100:g}" for s in split)
        self.rules = [
            f"Liquidity check: if the 3-month T-bill rate rose more than {self.tighten:g} points in 6 months, the Fed is tightening.",
            "While tightening, avoid rate-sensitive assets (" + ", ".join(t for t in self.universe if t in RATE_SENSITIVE)
            + ") and use no leverage.",
            f"Every week, rank {u} above their 200-day average by the average of {self.short_lb}- and "
            f"{self.long_lb}-day momentum; hold the top {self.top_k} ({split_txt}).",
            f"Up to {self.gross_easy:g}x exposure when money is easy and SPY is above its 200-day average.",
            f"Sell any position that falls {self.stop * 100:g}% from its best close since buying.",
        ]
        self.day = 0
        self.peaks: dict[str, float] = {}
        self.blocked: set[str] = set()
        self.target: dict[str, float] = {}

    def decide(self, closes):
        c, last = closes[self.universe], closes[self.universe].iloc[-1]
        stopped = []
        for t in list(self.peaks):
            self.peaks[t] = max(self.peaks[t], last[t])
            if last[t] < self.peaks[t] * (1 - self.stop):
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
            tightening = irx.iloc[-1] - irx.iloc[-127] > self.tighten
            mom = (0.5 * (last / c.iloc[-(self.short_lb + 1)] - 1)
                   + 0.5 * (last / c.iloc[-(self.long_lb + 1)] - 1))
            above = last > sma(c, 200)
            eligible = [t for t in self.universe if above[t] and mom[t] > 0 and t not in self.blocked
                        and not (tightening and t in RATE_SENSITIVE)]
            top = list(mom[eligible].nlargest(self.top_k).index)
            gross = self.gross_easy if not tightening and last["SPY"] > sma(c["SPY"], 200) else 1.0
            splits = SPLITS.get(len(top), [])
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


def build(params: dict):
    for k, v in params.items():
        if k not in SPACE or v not in SPACE[k]:
            raise ValueError(f"{k}={v!r} not in the pre-registered SPACE")
    return MacroVariant(params)
