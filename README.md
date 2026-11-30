# QuantLab

A backtesting and research setup for stock and options trading strategies, built mostly around one
question: **is this strategy actually good, or did I just find a lucky backtest?**

![Research lab dashboard](docs/lab-dashboard.png)

**Short version:** I've counted 775 strategy variants so far, and none of them has made it through my own rules.
Two got far enough for a validation look, and both lost to just holding VOO. Honestly, I think that's the most
useful result in here.

## Why

It's really easy to make a backtest look amazing. You try 50 variations, keep the best one, and
congratulations, you've found the strategy that happened to fit 2020–2023. I wanted to build something that makes it hard to fool myself, and then actually go
looking for strategies with it.

## Version 1: the arena

The first version (`run.py`, `evolve.py`) races about a dozen strategies against VOO with fake money. There are
stock rules (SMA crossovers, momentum), options strategies (QQQ calls with a trend filter, weekly iron flies),
and "legends" (Turtle breakout, a Tudor Jones 200-day rule, Druckenmiller-style macro rotation).
Then a GA evolves variants of the best families.

Rules I stuck to:
- Variants evolve on **2020–2023 only**. 2024 onward is loaded only *after* selection is frozen.
- Every trade decides on the close and fills at the next open, with costs.
- `audit.py` re-runs every model with the future chopped off at several cutoffs and checks nothing changes
  (no lookahead). Option prices are calibrated against real quotes (`calibrate.py`).
- Every (starting cash, start date) is its own simulation. $10k and $100k really do behave differently, because you can't buy 0.3 of an option contract.
- `PYTHONHASHSEED` is pinned so every run is reproducible.

![Evolved finalists vs VOO](docs/finalists-vs-voo.png)

The chart looks great: the momentum finalist turned $50k into ~$590k vs ~$130k for VOO. **But
I don't trust it,** and that's why version 2 exists. Every finalist has a held-out return that's
lower than its training return (momentum went from 5.2× in training to 2.3× held out), the grades in
the arena still come out mostly "Inconclusive", and 2020–2026 was an unusually good stretch for
tech momentum. Seven years of one market regime isn't enough to tell skill from luck.

## Version 2: the research lab

`lab.py` is much stricter and is the only way a strategy gets "promoted" now. It uses way more history:

| Split | Years | What it's for |
|---|---|---|
| Train | 2003–2014 | search and tune |
| Validation | 2015–2019 | **one** look per finalist |
| Test | 2020–2026 | sealed, only frozen models, every look is logged |
| Forward | after the freeze | live paper trading on data that didn't exist yet |

Before any validation look, a finalist has to pass robustness gates on the training data:
- still beats VOO's Sharpe with **3× trading costs** and with **every order filled a day late**
- **leave-one-out**: dropping any single asset keeps ≥ 80% of its Sharpe, and no asset is more than 40% of the profit
- beats VOO on **random 70% subsets** of its universe (for rotation strategies)
- sits on a **plateau**: neighbouring parameter values do almost as well (a lone spike is usually noise)
- beats VOO in at least half the training years

Then at validation: bootstrap P(beats VOO) ≥ 70%, drawdown no worse than 1.25× VOO's, and a **Deflated
Sharpe Ratio ≥ 0.9** computed with the *global* trial count. That last one matters: if you test 775 things,
the best one looks good by luck alone, and the DSR corrects for that.

Everything is written to an append-only ledger (`lab_state/ledger.jsonl`), which counts every trial and every look, including the failures.
Universes are ETFs that existed the whole time and only become tradable after a year of history, so there's no
hindsight about which assets to hold. The gates are fixed in `papertrader/lab/config.py` and the rule is you
change them *before* looking at results, never after.

### What happened

8 strategy families were pre-registered: momentum rotation, trend timing, macro, Turtle breakout, dual momentum,
allocation, calls and iron flies.

- Most finalists failed at least one robustness gate. Trend timing and macro both failed leave-one-out, meaning
  their edge leaned too hard on a single asset.
- **Turtle breakout** passed every training gate (train Sharpe 0.94 vs 0.48) and then scored **0.33 vs VOO's 0.81** in validation.
- **Dual momentum** also made it to validation: **0.53 vs 0.81**.
- So nothing has been frozen and the sealed 2020+ test set has never been touched.

My notes on the methods (and the papers they come from) are in `research/`:
[anti_overfitting.md](research/anti_overfitting.md) (PBO / CSCV, Deflated Sharpe, minimum backtest length)
and [evaluation_methods.md](research/evaluation_methods.md) (every metric and how it's computed).

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.12+

# version 1: the arena
.venv/bin/python audit.py           # lookahead + pricing checks
.venv/bin/python evolve.py          # evolve variants (train data only)
.venv/bin/python run.py             # race everything vs VOO, writes results/dashboard.html
.venv/bin/python run.py --starts 2023-01-01 2025-06-01 --cash 25000 75000

# version 2: the lab
.venv/bin/python lab.py research    # search + gates + one validation look
.venv/bin/python lab.py status      # trial count, looks, frozen models
.venv/bin/python lab.py forward     # paper trade frozen models on new data
.venv/bin/python lab.py schedule    # daily macOS job for `forward`

.venv/bin/pip install pytest && .venv/bin/python -m pytest -q tests
```

Prices come from Yahoo Finance through `yfinance` and get cached in `data_cache/` on the first run.
That folder, `results/` and `lab_state/` aren't in the repo. The data isn't mine to redistribute, and the
other two get regenerated when you run it.

## Layout

```
run.py / evolve.py / audit.py / calibrate.py   version 1 entry points
lab.py                                         version 2 entry point
papertrader/
  backtest.py, broker.py      simulation, fills, costs
  strategies.py, legends.py   hand-built models
  options.py, multi_options.py  options pricing + strategies
  evolution.py, variants/     GA over strategy families
  evaluate.py                 scoring vs VOO (Sharpe, Sortino, alpha t-stat, PBO, DSR, ...)
  lab/                        splits, gates, ledger, pipeline, strategy families
research/                     notes on overfitting and evaluation
tests/
```

Not financial advice, obviously. It's all fake money.

## License

MIT
