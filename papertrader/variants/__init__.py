"""Variant families for the evolution engine (evolve.py).

Each family lives in its own module in this package and evolves from one existing model.
A family is a PRE-REGISTERED search space: its parameters and allowed values are fixed
before any results are seen, so the number of variants the engine can try is bounded and
counted (needed for the Deflated Sharpe Ratio and overfitting checks).

Every family module must define:

    FAMILY: str          short name, e.g. "Momentum"
    PARENT: str          exact name of the model it evolves from, e.g. "Momentum top3"
    ENGINE: str          "stock" -> papertrader.backtest.run_backtest with a strategies.Strategy
                         "multi" -> papertrader.multi_options.run_multi_backtest with an OptStrategy
    SPACE: dict          {param: [allowed values]}; at most 6 params, at most 6 values each,
                         JSON-serializable values (numbers, strings, bools), ordered so that
                         neighbouring values are "close" (the engine mutates by +/- one step)
    SEED: dict           the parent's own settings (every value must be in SPACE)
    RATIONALE: dict      {param: one line on why this range is economically sensible}
    def name_for(params: dict) -> str     short, unique, readable name (<= 40 chars)
    def build(params: dict)               fresh strategy instance with .name = name_for(params),
                                          .family = "Evolved", .description and .rules filled in
                                          (plain English, like the existing models)

Rules for stock-engine strategies: trade only tickers in train_data.ALLOWED_TICKERS, list them
in .universe, use only the `closes` passed to decide() (they end at today), and return weights
or None exactly like the existing models. Multi-engine strategies follow multi_options.OptStrategy.
"""
import importlib

FAMILIES = ["momentum", "sma_trend", "qqq_calls", "macro", "turtle"]


def load(name: str):
    return importlib.import_module(f"{__name__}.{name}")


def all_families():
    return [load(n) for n in FAMILIES]
