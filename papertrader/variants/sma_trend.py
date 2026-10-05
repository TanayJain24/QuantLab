"""SMA trend family: evolves from the "SMA 50/200" crossover on the 10 stocks.

Search dimensions (all pre-registered, chosen from common practice, not from results):
fast/slow average lengths (fast=1 means "price vs its slow average"), a hysteresis band
to cut whipsaw, equal vs inverse-volatility weights, a SPY 200-day market regime filter,
and a cap on the number of holdings (strongest trends first).
"""
import numpy as np

from ..strategies import STOCKS, PickSetStrategy, equal_weight, sma

FAMILY = "SMA trend"
PARENT = "SMA 50/200"
ENGINE = "stock"

SPACE = {
    "fast": [1, 10, 20, 50, 100],
    "slow": [150, 200, 250, 300],
    "band": [0.0, 0.01, 0.02, 0.03, 0.05],
    "weighting": ["equal", "inverse_vol"],
    "regime": ["none", "spy200"],
    "max_hold": [3, 5, 7, 10],
}

SEED = {"fast": 50, "slow": 200, "band": 0.0, "weighting": "equal", "regime": "none", "max_hold": 10}

RATIONALE = {
    "fast": "1 (price itself) to 100 days spans the classic price-vs-SMA rule through the 10/20/50 "
            "fast averages used by practitioners; always shorter than the slow average.",
    "slow": "150-300 trading days (~7-15 months) brackets the standard 200-day trend definition "
            "and the 10-12 month lookbacks of time-series momentum research.",
    "band": "0-5% hysteresis (enter above slow*(1+b), exit below slow*(1-b)) is the usual remedy "
            "for crossover whipsaw; beyond ~5% the signal lags too much.",
    "weighting": "Equal weight is the parent; inverse 63-day volatility is the standard simple "
                 "risk-parity alternative so volatile names (e.g. NVDA) don't dominate risk.",
    "regime": "Optional market filter: hold nothing while SPY is below its 200-day average "
              "(Faber-style), since single-stock trends tend to fail in broad bear markets.",
    "max_hold": "3-10 names: 10 = no cap (whole universe); smaller caps concentrate in the "
                "strongest trends, measured as fast/slow ratio.",
}

VOL_LOOKBACK = 63
REGIME_TICKER = "SPY"
REGIME_LEN = 200


def name_for(p: dict) -> str:
    fast = "P" if p["fast"] == 1 else str(p["fast"])
    name = f"Trend {fast}/{p['slow']}"
    if p["band"]:
        name += f" b{p['band'] * 100:g}%"
    if p["weighting"] == "inverse_vol":
        name += " iv"
    if p["regime"] == "spy200":
        name += " mkt"
    if p["max_hold"] < len(STOCKS):
        name += f" top{p['max_hold']}"
    return name


class SMATrend(PickSetStrategy):
    family = "Evolved"

    def __init__(self, fast=50, slow=200, band=0.0, weighting="equal", regime="none",
                 max_hold=10, tickers=STOCKS):
        super().__init__()
        self.stocks = list(tickers)
        self.fast, self.slow, self.band = fast, slow, band
        self.weighting, self.regime, self.max_hold = weighting, regime, max_hold
        self.universe = self.stocks + ([REGIME_TICKER] if regime == "spy200" else [])
        need = [slow]
        if weighting == "inverse_vol":
            need.append(VOL_LOOKBACK + 1)
        if regime == "spy200":
            need.append(REGIME_LEN)
        self.warmup = max(need)
        self.held: set[str] = set()
        self.name = name_for(dict(fast=fast, slow=slow, band=band, weighting=weighting,
                                  regime=regime, max_hold=max_hold))

        sig = "price" if fast == 1 else f"{fast}-day average"
        self.description = (f"Trend follower: owns a stock while its {sig} is above its {slow}-day "
                            f"average" + (f", with a {band * 100:g}% buffer to avoid flip-flopping" if band else "")
                            + (", and only while the overall market (SPY) is above its 200-day average"
                               if regime == "spy200" else "") + ".")
        rules = [f"Each day, compare each stock's {sig} with its {slow}-day average closing price."]
        if band:
            rules.append(f"Buy when it is more than {band * 100:g}% above the long average; "
                         f"sell only when it falls more than {band * 100:g}% below it.")
        else:
            rules.append("Own a stock while it is above the long average; sell when it drops below.")
        if max_hold < len(self.stocks):
            rules.append(f"If more than {max_hold} qualify, keep the {max_hold} with the strongest trend.")
        rules.append("Split money " + ("in proportion to 1/volatility (calmer stocks get more)."
                                       if weighting == "inverse_vol" else "evenly across holdings."))
        if regime == "spy200":
            rules.append("Go fully to cash whenever SPY closes below its 200-day average.")
        self.rules = rules

    def decide(self, closes):
        c = closes[self.stocks]
        fast, slow = sma(c, self.fast), sma(c, self.slow)
        ratio = fast / slow
        enter = ratio > 1 + self.band
        stay = ratio > 1 - self.band
        held = c.columns.isin(list(self.held))
        mask = enter | (held & stay)
        picks = list(c.columns[mask])

        if self.regime == "spy200":
            spy = closes[REGIME_TICKER]
            if spy.iloc[-1] <= sma(spy, REGIME_LEN):
                picks = []

        self.held = set(picks)  # hysteresis tracks the signal, before the holdings cap
        if len(picks) > self.max_hold:
            top = ratio[picks].sort_values(ascending=False).index[: self.max_hold]
            picks = [t for t in picks if t in set(top)]

        if self.weighting == "inverse_vol" and picks:
            vol = c[picks].iloc[-(VOL_LOOKBACK + 1):].pct_change().std()
            inv = 1 / vol.replace(0, np.nan)
            if inv.notna().all():
                inv = inv / inv.sum()
                weights = {t: float(inv[t]) for t in picks}
            else:
                weights = equal_weight(picks)
        else:
            weights = equal_weight(picks)
        return self.hold_if_unchanged(picks, weights)


def build(params: dict):
    p = {**SEED, **params}
    return SMATrend(fast=p["fast"], slow=p["slow"], band=p["band"], weighting=p["weighting"],
                    regime=p["regime"], max_hold=p["max_hold"])
