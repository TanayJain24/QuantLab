"""Pre-registered strategy families for the lab.

Each module defines KEY, NAME, ENGINE ("etf" | "fly" | "calls"), SPACE, SEED, RATIONALE, HYPOTHESIS,
CROSS_SECTIONAL (picks among many assets?), name_for(params) and build(params).

SEEDs come from rules published before the TRAIN period ends (2014) or from textbook defaults, never
from later results. Spaces are small and economically motivated; every point tried is logged.
"""
import importlib

FAMILIES = ["rotation", "trend", "macro", "turtle", "allocation", "dual_momentum", "calls", "fly"]


def load(key: str):
    return importlib.import_module(f"{__name__}.{key}")


def all_families(keys=None):
    out = []
    for k in keys or FAMILIES:
        try:
            out.append(load(k))
        except ModuleNotFoundError:
            pass
    return out
