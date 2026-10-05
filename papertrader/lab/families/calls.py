"""Long index calls while the index is in an uptrend (leveraged trend following with options).

SEED uses SPY (not QQQ, whose 2010s-2020s run is known in hindsight), 40% of the account in premium,
a 70-delta call 90 days out, and the classic 50/200-day trend filter. Pricing: Black-Scholes from VIX
(SPY) or VXN (QQQ), calibrated to one day of real quotes in 2026, an assumption applied to all years.
"""
from ...variants import qqq_calls as _impl
from ... import multi_options as _pricer

KEY, NAME, ENGINE = "calls", "Trend Calls", "calls"
DEPENDS = [_impl, _pricer]
CROSS_SECTIONAL = False
HYPOTHESIS = "Holding in-the-money index calls only during uptrends beats VOO risk-adjusted after option costs."
UNIVERSE_NOTE = "SPY or QQQ options (modeled prices)"
SPACE = {
    "alloc": [0.2, 0.3, 0.4, 0.5, 0.6],
    "delta": [0.5, 0.6, 0.7, 0.8],
    "dte": [45, 60, 90, 120, 180],
    "roll_dte": [15, 30, 45],
    "trend": ["20/100", "50/150", "50/200", "100/200"],
    "underlying": ["SPY", "QQQ"],
}
SEED = {"alloc": 0.4, "delta": 0.7, "dte": 90, "roll_dte": 30, "trend": "50/200", "underlying": "SPY"}
RATIONALE = _impl.RATIONALE
name_for = _impl.name_for


def build(p):
    s = _impl.build(dict(p))
    s.family = "Lab"
    return s
