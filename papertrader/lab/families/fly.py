"""Short iron butterfly / condor on SPY (selling index volatility).

SEED = a plain 30-day at-the-money iron fly with 5% wings, held to expiry, risking 10% per trade.
Pricing: Black-Scholes from VIX9D/VIX (VIX9D before 2011 is VIX x a ratio measured on train data),
calibrated to one day of real 2026 quotes, an assumption applied to all years.
"""
from dataclasses import replace

from ... import options as _impl

KEY, NAME, ENGINE = "fly", "Iron Fly", "fly"
DEPENDS = [_impl]
CROSS_SECTIONAL = False
HYPOTHESIS = "Selling SPY iron flies collects a volatility risk premium that beats VOO risk-adjusted after costs."
UNIVERSE_NOTE = "SPY options (modeled prices)"
SPACE = {
    "dte": [7, 14, 30],
    "wing": [0.02, 0.03, 0.05],
    "take_profit": ["none", "25%", "50%"],
    "stop_loss": ["none", "1x", "2x"],
    "risk": [0.05, 0.1, 0.2],
    "calm_only": [False, True],
}
SEED = {"dte": 30, "wing": 0.05, "take_profit": "none", "stop_loss": "none", "risk": 0.1, "calm_only": False}
RATIONALE = {
    "dte": "Weekly, biweekly or monthly expiries.",
    "wing": "Insurance wings 2-5% from the short strikes.",
    "take_profit": "Hold to expiry or bank 25% / 50% of the premium early.",
    "stop_loss": "No stop, or close at a loss of 1x / 2x the premium.",
    "risk": "Worst-case loss per trade as a share of the account.",
    "calm_only": "Only open when short-term fear is below 30-day fear (VIX9D < VIX).",
}
_TP = {"none": None, "25%": 0.25, "50%": 0.5}
_SL = {"none": None, "1x": 1.0, "2x": 2.0}


def name_for(p):
    extra = "".join([f" tp{p['take_profit']}" if p["take_profit"] != "none" else "",
                     f" sl{p['stop_loss']}" if p["stop_loss"] != "none" else "", " calm" if p["calm_only"] else ""])
    return f"Fly {p['dte']}d w{p['wing']:.0%} risk{p['risk']:.0%}{extra}"


def build(p):
    v = _impl.OptionsVariant(
        name_for(p), dte=p["dte"], call_wing=p["wing"], put_wing=p["wing"], take_profit=_TP[p["take_profit"]],
        stop_loss=_SL[p["stop_loss"]], risk_frac=p["risk"], require_contango=p["calm_only"],
        description=(f"Sells a {p['dte']}-day at-the-money SPY iron fly with {p['wing']:.0%} wings, risking up to "
                     f"{p['risk']:.0%} of the account per trade."),
        rules=["Sell the at-the-money call and put; buy a call and a put further out as insurance.",
               f"Expiry {p['dte']} days out; wings {p['wing']:.0%} away.",
               ("Hold to expiry." if p["take_profit"] == "none" and p["stop_loss"] == "none" else
                f"Close early at {p['take_profit']} of the premium earned / a loss of {p['stop_loss']} the premium."),
               "Only opens when VIX9D < VIX." if p["calm_only"] else "Opens a new one whenever flat."])
    return v


def with_cost(v, mult):
    return replace(v, slippage=v.slippage * mult)
