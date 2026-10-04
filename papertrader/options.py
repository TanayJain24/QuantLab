"""Iron butterfly (and variants) on SPY, simulated with modeled option prices.

Free historical option quotes aren't available, so every option is priced with
Black-Scholes:
  * implied vol comes from that day's CBOE VIX9D (9-day) and VIX (30-day),
    interpolated by days to expiry, x iv_scale, then tilted by a simple put
    skew (OTM puts priced richer, OTM calls cheaper, like the real SPX surface)
  * iv_scale is calibrated against real SPY option quotes (see audit.py)
  * each leg pays `slippage` per share on entry/early exit, plus COMMISSION per contract
  * held positions settle at intrinsic value on expiry (early assignment ignored)

No-lookahead rules: on day t the simulator only reads row t (today's close,
VIX9D, VIX). Expiry dates come from the calendar alone (entry + dte, rolled back
to Friday on weekends), never from the list of future trading days.
audit.py verifies this by re-running on truncated data.
"""
from dataclasses import dataclass, field
from math import erf, exp, log, sqrt

import pandas as pd
import yfinance as yf

from .data import CACHE_DIR

RISK_FREE = 0.03
IV_SCALE = 0.86        # ATM vol / VIX index; 0.86 matched real SPY 7-day quotes (audit.py)
SKEW = 3.0             # iv(K) = atm_iv * (1 - SKEW * ln(K/S))
SLIPPAGE = 0.02        # $ per share, per leg, per fill (SPY weekly spreads are ~$0.01-0.03 wide)
COMMISSION = 0.65      # $ per contract, per leg


def _ncdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def bs_price(kind: str, S: float, K: float, T: float, vol: float, r: float = RISK_FREE) -> float:
    if T <= 0 or vol <= 0:
        return max(S - K, 0.0) if kind == "C" else max(K - S, 0.0)
    d1 = (log(S / K) + (r + vol * vol / 2) * T) / (vol * sqrt(T))
    d2 = d1 - vol * sqrt(T)
    if kind == "C":
        return S * _ncdf(d1) - K * exp(-r * T) * _ncdf(d2)
    return K * exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def term_vol(vix9d: float, vix: float, T: float, iv_scale: float = IV_SCALE) -> float:
    """ATM vol for T years, interpolating total variance between 9 and 30 days."""
    t9, t30 = 9 / 365, 30 / 365
    v9, v30 = vix9d / 100, vix / 100
    if T <= t9:
        atm = v9
    elif T >= t30:
        atm = v30
    else:
        w = (T - t9) / (t30 - t9)
        atm = sqrt(((1 - w) * v9 * v9 * t9 + w * v30 * v30 * t30) / T)
    return atm * iv_scale


def implied_vol(S: float, K: float, atm: float) -> float:
    return atm * max(0.6, 1 - SKEW * log(K / S))


@dataclass
class Leg:
    kind: str    # "C" or "P"
    strike: float
    qty: int     # -1 short, +1 long (per contract)


def structure_value(legs: list[Leg], S: float, vols: tuple[float, float], days: int,
                    iv_scale: float = IV_SCALE) -> float:
    """Mid value per share of a set of legs (negative = we owe money to close)."""
    T = max(days, 0) / 365
    atm = term_vol(*vols, T, iv_scale)
    return sum(l.qty * bs_price(l.kind, S, l.strike, T, implied_vol(S, l.strike, atm))
               for l in legs)


@dataclass
class Position:
    legs: list[Leg]
    entry_date: pd.Timestamp
    expiry: pd.Timestamp
    contracts: int
    credit: float          # net credit per share actually received (after slippage)
    max_loss: float        # per share
    iv_scale: float

    def value(self, S: float, vols: tuple[float, float], today: pd.Timestamp) -> float:
        return structure_value(self.legs, S, vols, (self.expiry - today).days, self.iv_scale)


@dataclass
class OptionsVariant:
    """One flavor of iron butterfly / condor and how it's managed."""
    name: str
    dte: int = 30                    # calendar days to expiry at entry
    call_wing: float = 0.05          # long call distance above the short call (fraction of spot)
    put_wing: float = 0.05           # long put distance below the short put
    short_offset: float = 0.0        # 0 = butterfly (shorts at the money); >0 = condor
    take_profit: float | None = None  # close at this fraction of the credit captured
    stop_loss: float | None = None    # close when the loss reaches this multiple of the credit
    vix_min: float = 0.0             # only open new trades when VIX is in [vix_min, vix_max]
    vix_max: float = 999.0
    require_contango: bool = False   # only open when VIX9D < VIX (calm short-term vol)
    risk_frac: float = 0.20          # max loss of a new trade as a fraction of the account
    fixed_contracts: int | None = None  # trade exactly this many contracts instead
    iv_scale: float = IV_SCALE
    slippage: float = SLIPPAGE
    description: str = ""
    rules: list[str] = field(default_factory=list)

    def build_legs(self, S: float) -> list[Leg]:
        sc = round(S * (1 + self.short_offset))
        sp = round(S * (1 - self.short_offset))
        lc = sc + max(1, round(S * self.call_wing))
        lp = sp - max(1, round(S * self.put_wing))
        return [Leg("C", sc, -1), Leg("P", sp, -1), Leg("C", lc, +1), Leg("P", lp, +1)]

    def expiry_for(self, date: pd.Timestamp) -> pd.Timestamp:
        """Calendar-only: entry + dte, rolled back to Friday if it lands on a weekend."""
        exp_ = date + pd.Timedelta(days=self.dte)
        if exp_.weekday() >= 5:
            exp_ -= pd.Timedelta(days=exp_.weekday() - 4)
        return exp_


@dataclass
class OptionsTrade:
    entry_date: str
    exit_date: str
    strikes: str
    contracts: int
    credit: float
    pnl: float
    reason: str


@dataclass
class OptionsAccount:
    cash: float
    position: Position | None = None
    trades: list[OptionsTrade] = field(default_factory=list)


def load_spy_vix(start: str, end: str | None) -> pd.DataFrame:
    """Columns: spy (raw close, used for strikes), spy_tr (total-return close), vix9d, vix, rate."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"spy_vix9d_vix_irx_{start}_{end or 'today'}.pkl"
    if cache.exists() and end is not None:
        return pd.read_pickle(cache)
    raw = yf.download(["SPY", "^VIX9D", "^VIX", "^IRX"], start=start, end=end, auto_adjust=False,
                      progress=False, threads=False)
    df = pd.DataFrame({
        "spy": raw["Close"]["SPY"],
        "spy_tr": raw["Adj Close"]["SPY"],
        "vix9d": raw["Close"]["^VIX9D"],
        "vix": raw["Close"]["^VIX"],
        "rate": raw["Close"]["^IRX"] / 100,  # T-bill yield; idle cash earns it
    }).dropna()
    if df.empty:
        raise ValueError("No SPY/VIX data downloaded; retry")
    df.to_pickle(cache)
    return df


def _strikes(pos: Position) -> str:
    return "/".join(f"{l.strike:g}{l.kind}" for l in sorted(pos.legs, key=lambda l: l.strike))


def _close(v: OptionsVariant, acct: OptionsAccount, pos: Position, date, S, vols,
           reason: str, settle: bool) -> None:
    if settle:  # expiry: intrinsic value, no spread to cross
        per_share = structure_value(pos.legs, S, vols, 0)
        cost = 0.0
    else:
        per_share = pos.value(S, vols, date)
        cost = (v.slippage * 100 + COMMISSION) * len(pos.legs) * pos.contracts
    # Closing pays -per_share (buy back the shorts, sell the longs)
    acct.cash += per_share * 100 * pos.contracts - cost
    pnl = (pos.credit + per_share) * 100 * pos.contracts - cost \
        - COMMISSION * len(pos.legs) * pos.contracts  # include entry commission
    acct.trades.append(OptionsTrade(
        str(pos.entry_date.date()), str(date.date()), _strikes(pos), pos.contracts,
        round(float(pos.credit), 2), round(float(pnl), 2), reason))
    acct.position = None


def run_options_backtest(v: OptionsVariant, df: pd.DataFrame, start_cash: float,
                         trade_start: pd.Timestamp):
    df = df.loc[trade_start:]
    acct = OptionsAccount(cash=start_cash)
    equity = {}

    prev_rate = None
    for date, row in zip(df.index, df.itertuples()):
        S, vols = row.spy, (row.vix9d, row.vix)
        pos = acct.position
        if prev_rate is not None and acct.cash > 0:
            acct.cash *= 1 + prev_rate / 252
        prev_rate = row.rate

        # 1) Manage the open position
        if pos is not None:
            if date >= pos.expiry:
                _close(v, acct, pos, date, S, vols, "expired", settle=True)
            else:
                pnl_per_share = pos.credit + pos.value(S, vols, date)
                if v.take_profit is not None and pnl_per_share >= v.take_profit * pos.credit:
                    _close(v, acct, pos, date, S, vols, "take profit", settle=False)
                elif v.stop_loss is not None and -pnl_per_share >= v.stop_loss * pos.credit:
                    _close(v, acct, pos, date, S, vols, "stop loss", settle=False)

        # 2) Open a new one when flat and today's filters allow it
        allowed = v.vix_min <= row.vix <= v.vix_max and (not v.require_contango or row.vix9d < row.vix)
        if acct.position is None and allowed:
            expiry = v.expiry_for(date)
            legs = v.build_legs(S)
            mid = -structure_value(legs, S, vols, (expiry - date).days, v.iv_scale)
            credit = mid - v.slippage * len(legs)
            widest = max(abs(a.strike - b.strike) for a in legs for b in legs if a.kind == b.kind)
            max_loss = widest - credit
            if v.fixed_contracts is not None:
                # Still need enough cash to cover the worst case
                contracts = v.fixed_contracts if acct.cash >= max_loss * 100 * v.fixed_contracts else 0
            else:
                contracts = int(acct.cash * v.risk_frac // (max_loss * 100)) if max_loss > 0 else 0
            if credit > 0 and contracts > 0:
                acct.cash += credit * 100 * contracts - COMMISSION * len(legs) * contracts
                acct.position = Position(legs, date, expiry, contracts, credit, max_loss, v.iv_scale)

        # 3) Mark to market at the close
        pos = acct.position
        marked = pos.value(S, vols, date) * 100 * pos.contracts if pos else 0.0
        equity[date] = acct.cash + marked

    if acct.position is not None:  # still open at the end: report it as marked
        pos, last = acct.position, df.iloc[-1]
        unreal = (pos.credit + pos.value(last["spy"], (last["vix9d"], last["vix"]), df.index[-1])) \
            * 100 * pos.contracts
        acct.trades.append(OptionsTrade(str(pos.entry_date.date()), "open", _strikes(pos),
                                        pos.contracts, round(float(pos.credit), 2),
                                        round(float(unreal), 2), "still open"))
    return pd.Series(equity, name=v.name), acct


def spy_buy_and_hold(df: pd.DataFrame, start_cash: float, trade_start: pd.Timestamp) -> pd.Series:
    tr = df.loc[trade_start:, "spy_tr"]
    return (tr / tr.iloc[0] * start_cash).rename("SPY Buy & Hold")


def options_metrics(equity: pd.Series, acct: OptionsAccount) -> dict:
    closed = [t for t in acct.trades if t.reason != "still open"]
    wins = sum(t.pnl > 0 for t in closed)
    return {"Win %": wins / len(closed) * 100 if closed else 0.0}


_FLY = "Sell 1 at-the-money call and 1 at-the-money put, buy 1 call and 1 put further out as insurance."

# Removed after testing (trailed VOO on both return and Sharpe from most start dates): every
# 30-day iron fly / condor variant and the other weekly variants (20%/10% risk, managed,
# wide wings, calm-only, harsh pricing).
ALL_VARIANTS = [
    OptionsVariant(
        "Weekly Iron Fly (1 lot)", dte=7, call_wing=0.03, put_wing=0.03, fixed_contracts=1,
        description="Bets SPY ends each week near where it started, always with exactly 1 contract. "
                    "Collects premium up front; loses when SPY makes a big weekly move.",
        rules=[_FLY, "Wings 3% away; expiry 7 days out; re-opened every week and held to expiry.",
               "Always trades 1 contract (skips a week if cash can't cover the worst case).",
               "Option prices are modeled from VIX9D and VIX, calibrated to real SPY quotes."]),
]
