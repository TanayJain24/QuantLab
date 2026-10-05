"""The research lab's fixed rules. Changing anything here is itself an experiment decision:
do it BEFORE looking at validation or test numbers, never after.

Data splits (no overlap, in time order):
    TRAIN       2003-01-01 .. 2014-12-31   generate and tune variants, run robustness gates
    VALIDATION  2015-01-01 .. 2019-12-31   one look per finalist, decides promotion
    TEST        2020-01-01 .. FREEZE_DATE  sealed: only frozen models, every look is logged
    FORWARD     after FREEZE_DATE          live paper trading on data that did not exist yet
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "lab_state"            # ledger, registry, frozen models, forward state (local only)
CACHE = ROOT / "data_cache"

DATA_START = "2000-01-01"             # warm-up history; tickers become tradable only after ELIGIBLE_AFTER days
TRAIN = ("2003-01-01", "2014-12-31")
VALIDATION = ("2015-01-01", "2019-12-31")
TEST_START = "2020-01-01"
FREEZE_DATE = "2026-10-02"            # last day of data when the current models were frozen

CASH = 100_000                        # research runs use one account size; whole-contract effects are tested separately
SLIPPAGE_BPS = 5.0
ELIGIBLE_AFTER = 260                  # trading days of price history before a ticker may be traded (point-in-time)
RATE = "^IRX"

BENCHMARK = "VOO"                     # VOO total return; before its Sept 2010 launch, SPY total return (same index)

# Exchange-traded funds that existed for most of the period. None has closed, so there is no survivorship gap.
ETF_SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
ETF_EQUITY = ["SPY", "QQQ", "IWM", "MDY", "EFA", "EEM"]
ETF_BONDS = ["TLT", "IEF", "SHY", "LQD", "AGG", "TIP"]
ETF_REAL = ["GLD", "DBC", "VNQ", "UUP"]
ETF_CASH = ["BIL"]
ETFS = ETF_SECTORS + ETF_EQUITY + ETF_BONDS + ETF_REAL + ETF_CASH
VOL_INDEXES = ["^VIX", "^VIX9D", "^VXN"]

# Every model tried in this project before the lab existed (they all used 2020-2026 data, so they count
# against the luck adjustment): 33 hand-built models, 269 evolved variants, 120 deep-dive grid runs.
LEGACY_TRIALS = 422

# ---- promotion rules (pre-registered; applied in pipeline.py run_gates and validate) ----
GATES = {
    "cost_multiplier": 3.0,           # still beats the benchmark's Sharpe with 3x trading costs
    "delay_days": 1,                  # ... and when every order fills one day later
    "max_pnl_share": 0.40,            # no single asset supplies more than 40% of profit (>= 4 asset models)
    "loo_sharpe_frac": 0.80,          # dropping any one asset keeps >= 80% of the model's own Sharpe
    "subset_beat_share": 0.60,        # random 70% universes: >= 60% beat the benchmark Sharpe (rotation models)
    "plateau_frac": 0.70,             # neighbours' fitness >= 70% of its own
    "years_ahead_share": 0.50,        # beats the benchmark in >= half of the train years
    "val_boot_p": 0.70,               # validation: bootstrap P(Sharpe beats benchmark) >= 70%
    "val_max_dd_mult": 1.25,          # validation: worst drop no worse than 1.25x the benchmark's
    "dsr_min": 0.90,                  # Deflated Sharpe on train+validation with the GLOBAL trial count
}
