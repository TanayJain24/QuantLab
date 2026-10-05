"""Point-in-time S&P 500 membership + prices for every ever-member since 2003.

Membership is reconstructed from Wikipedia:
  * current constituents table ("List of S&P 500 companies"), and
  * the dated add/remove change table. Wikipedia moved that table from the
    "Selected changes" section of the list page to the separate article
    "Historical components of the S&P 500"; both locations are tried.

Starting from today's list we walk the change table backwards in time:
undoing an addition ends nothing but marks the *start* of a spell, undoing a
removal re-inserts the removed ticker (the *end* of a spell). A ticker can
therefore have several spells.

Spell convention: a ticker is a member on date d iff  start <= d < end
(end is NaT while still a member). Spells that began before the change table
has any record get start = 1957-03-04 (index inception) as a "since before
records" floor, except current members, whose open spell gets the
"Date added" from the constituents table when no add event was recorded.

Known limitation (measured, not hidden): the Wikipedia change table is
incomplete, especially before ~2008. Missing (add X, remove Y) pairs mean Y is
never re-inserted when walking back, so the reconstructed member count drifts
below 500 in older years. See membership_sanity().

Prices come from Yahoo via yfinance; Yahoo has no history for many delisted
companies and some old tickers have been reused by other companies. The
remaining survivorship gap is quantified by coverage_report().
"""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data_cache"
MEMBERSHIP_CSV = CACHE_DIR / "sp500_membership.csv"
PRICES_PKL = CACHE_DIR / "sp500_prices.pkl"
COVERAGE_JSON = CACHE_DIR / "sp500_coverage.json"

LIST_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HIST_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
HEADERS = {"User-Agent": "Mozilla/5.0 (papertrader research script; point-in-time S&P 500)"}

INCEPTION = pd.Timestamp("1957-03-04")   # floor for "member since before records"
UNIVERSE_START = pd.Timestamp("2003-01-01")
PRICE_START = "2002-01-01"

# Ticker renames the change table does not record: an "added" ticker that is not
# in the (later) member set is looked up here and the spell is tracked under the
# later ticker (which is also the symbol Yahoo files the history under).
RENAMES = {
    "FB": "META", "KORS": "CPRI", "DLPH": "APTV", "JOYG": "JOY", "IR": "TT",
    "PCLN": "BKNG", "HRS": "LHX", "COG": "CTRA", "JEC": "J", "TSO": "ANDV",
    "LUK": "JEF", "FLT": "CPAY", "RE": "EG", "UA": "UAA", "SATS": "ECHO",
}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _norm_ticker(x) -> str | None:
    """Normalise a Wikipedia ticker to Yahoo format (BRK.B -> BRK-B)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).upper().strip()
    s = re.sub(r"\[.*?\]", "", s)            # footnote markers
    s = re.sub(r"[^A-Z0-9.\-]", "", s)       # stray '|', spaces, etc.
    s = s.replace(".", "-")
    return s or None


def _get(url: str) -> str:
    last = None
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.text
        except Exception as e:  # network hiccup -> retry
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(c) for c in col).strip() for col in df.columns]
    return df


def _fetch_current() -> pd.DataFrame:
    html = _get(LIST_URL)
    tables = pd.read_html(io.StringIO(html))
    cur = None
    for t in tables:
        t = _flatten_cols(t)
        if any("Symbol" in c for c in t.columns) and len(t) > 400:
            cur = t
            break
    if cur is None:
        raise RuntimeError("current constituents table not found")
    sym = next(c for c in cur.columns if "Symbol" in c)
    dcol = next((c for c in cur.columns if "Date added" in c), None)
    out = pd.DataFrame({
        "ticker": cur[sym].map(_norm_ticker),
        "date_added": pd.to_datetime(cur[dcol].astype(str).str[:10], errors="coerce")
        if dcol else pd.NaT,
    }).dropna(subset=["ticker"])
    return out.drop_duplicates("ticker"), html


def _parse_changes(table: pd.DataFrame) -> pd.DataFrame | None:
    t = _flatten_cols(table.copy())
    cols = list(t.columns)
    date_c = next((c for c in cols if "Date" in c), None)
    add_c = next((c for c in cols if c.startswith("Added") and "Ticker" in c), None)
    rem_c = next((c for c in cols if c.startswith("Removed") and "Ticker" in c), None)
    if not (date_c and add_c and rem_c):
        return None
    out = pd.DataFrame({
        "date": pd.to_datetime(t[date_c].astype(str).str.replace(r"\[.*?\]", "", regex=True),
                               errors="coerce", format="mixed"),
        "added": t[add_c].map(_norm_ticker),
        "removed": t[rem_c].map(_norm_ticker),
    })
    return out.dropna(subset=["date"])


def _fetch_changes(list_html: str) -> pd.DataFrame:
    frames = []
    for html in (list_html, None):
        if html is None:
            html = _get(HIST_URL)
        for t in pd.read_html(io.StringIO(html)):
            p = _parse_changes(t)
            if p is not None and len(p) > 50:
                frames.append(p)
        if frames:
            break
    if not frames:
        raise RuntimeError("S&P 500 change table not found on Wikipedia")
    ch = pd.concat(frames).drop_duplicates().reset_index(drop=True)
    return ch.sort_values("date", ascending=False, kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------
# membership
# ----------------------------------------------------------------------------
_MEMBERSHIP: pd.DataFrame | None = None
_BUILD_LOG: dict = {}


def build_membership(force: bool = False) -> pd.DataFrame:
    """Return DataFrame [ticker, start, end] of membership spells (end NaT = current)."""
    global _MEMBERSHIP
    if _MEMBERSHIP is not None and not force:
        return _MEMBERSHIP
    if MEMBERSHIP_CSV.exists() and not force:
        m = pd.read_csv(MEMBERSHIP_CSV, parse_dates=["start", "end"])
        _MEMBERSHIP = m
        return m

    current, list_html = _fetch_current()
    changes = _fetch_changes(list_html)

    open_start: dict[str, pd.Timestamp | None] = {t: None for t in current["ticker"]}
    open_end: dict[str, pd.Timestamp | None] = {t: None for t in current["ticker"]}
    spells: list[tuple[str, pd.Timestamp, pd.Timestamp | None]] = []
    anomalies = {"added_not_present": [], "removed_already_present": []}

    # Walk backwards. Within a date: undo additions first, then re-insert removals.
    for d, grp in changes.groupby("date", sort=False):
        for a in grp["added"].dropna():
            if a not in open_end and RENAMES.get(a) in open_end:
                a = RENAMES[a]
            if a in open_end:
                spells.append((a, d, open_end.pop(a)))
                open_start.pop(a, None)
            else:
                anomalies["added_not_present"].append((str(d.date()), a))
        for r in grp["removed"].dropna():
            if r in open_end:
                anomalies["removed_already_present"].append((str(d.date()), r))
            else:
                open_end[r] = d
    # whatever is still open was a member since before the records
    for t, e in open_end.items():
        spells.append((t, INCEPTION, e))

    m = pd.DataFrame(spells, columns=["ticker", "start", "end"])
    # Current members whose open spell has no recorded add event: use "Date added".
    da = current.set_index("ticker")["date_added"]
    fix = m["end"].isna() & (m["start"] == INCEPTION) & m["ticker"].map(da).notna()
    m.loc[fix, "start"] = m.loc[fix, "ticker"].map(da)
    m["start"] = pd.to_datetime(m["start"])
    m["end"] = pd.to_datetime(m["end"])
    m = m[(m["end"].isna()) | (m["end"] > m["start"])]
    m = m.sort_values(["ticker", "start"]).reset_index(drop=True)

    CACHE_DIR.mkdir(exist_ok=True)
    m.to_csv(MEMBERSHIP_CSV, index=False, date_format="%Y-%m-%d")
    _BUILD_LOG.update({
        "n_current": int(len(current)),
        "n_change_rows": int(len(changes)),
        "change_rows_by_year": changes.groupby(changes["date"].dt.year).size().astype(int).to_dict(),
        "date_added_fixes": int(fix.sum()),
        "anomalies": anomalies,
    })
    _MEMBERSHIP = m
    return m


def _member_mask(m: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean (dates x tickers) frame: member on that date."""
    pos = {t: i for i, t in enumerate(tickers)}
    arr = np.zeros((len(dates), len(tickers)), dtype=bool)
    dv = dates.values
    for t, s, e in m[["ticker", "start", "end"]].itertuples(index=False):
        if t not in pos:
            continue
        lo = np.searchsorted(dv, np.datetime64(s), side="left")
        hi = len(dv) if pd.isna(e) else np.searchsorted(dv, np.datetime64(e), side="left")
        arr[lo:hi, pos[t]] = True
    return pd.DataFrame(arr, index=dates, columns=tickers)


def members_on(date) -> list[str]:
    """Tickers (Yahoo format) that were S&P 500 members on `date` (start <= date < end)."""
    m = build_membership()
    d = pd.Timestamp(date)
    sel = (m["start"] <= d) & (m["end"].isna() | (m["end"] > d))
    return sorted(m.loc[sel, "ticker"].unique().tolist())


def membership_sanity(since: str = "2003-01-01") -> pd.DataFrame:
    """Min / max / mean member count per year over business days since `since`."""
    m = build_membership()
    days = pd.bdate_range(since, pd.Timestamp.today().normalize())
    tick = sorted(m["ticker"].unique())
    cnt = _member_mask(m, days, tick).sum(axis=1)
    g = cnt.groupby(cnt.index.year)
    return pd.DataFrame({"min": g.min(), "max": g.max(), "mean": g.mean().round(1)})


def ever_members(since=UNIVERSE_START) -> list[str]:
    m = build_membership()
    since = pd.Timestamp(since)
    return sorted(m.loc[m["end"].isna() | (m["end"] > since), "ticker"].unique().tolist())


# ----------------------------------------------------------------------------
# prices
# ----------------------------------------------------------------------------
def _download(tickers: list[str], tries: int = 4) -> pd.DataFrame | None:
    for attempt in range(tries):
        try:
            df = yf.download(tickers, start=PRICE_START, auto_adjust=True, threads=False,
                             progress=False, group_by="column", multi_level_index=True)
            return df
        except Exception as e:  # e.g. sqlite "database is locked"
            wait = 3 * (attempt + 1)
            print(f"  download error ({type(e).__name__}: {e}); retry in {wait}s")
            time.sleep(wait)
    return None


def _split(df: pd.DataFrame | None, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for f in ("Open", "Close"):
        if df is None or df.empty or f not in df.columns.get_level_values(0):
            out[f] = pd.DataFrame(index=pd.DatetimeIndex([]), columns=tickers, dtype=float)
        else:
            x = df[f]
            if isinstance(x, pd.Series):
                x = x.to_frame(tickers[0])
            out[f] = x.reindex(columns=tickers)
    return out


def build_prices(force: bool = False, chunk: int = 50, pause: float = 1.5) -> dict:
    """{"Open": df, "Close": df} of auto-adjusted daily prices for every ever-member since 2003."""
    if PRICES_PKL.exists() and not force:
        return pd.read_pickle(PRICES_PKL)
    tickers = ever_members()
    print(f"downloading {len(tickers)} tickers from {PRICE_START} in chunks of {chunk}")
    parts = {"Open": [], "Close": []}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        got = _split(_download(batch), batch)
        missing = [t for t in batch if got["Close"][t].notna().sum() == 0]
        if missing:  # one retry for failures (transient errors / sqlite locks)
            time.sleep(pause * 2)
            retry = _split(_download(missing), missing)
            for f in parts:
                for t in missing:
                    if retry[f][t].notna().any():
                        got[f] = got[f].reindex(got[f].index.union(retry[f].index))
                        got[f][t] = retry[f][t]
        for f in parts:
            parts[f].append(got[f])
        n_ok = sum(got["Close"][t].notna().any() for t in batch)
        print(f"  chunk {i // chunk + 1}: {n_ok}/{len(batch)} with data")
        time.sleep(pause)
    prices = {}
    for f in parts:
        df = pd.concat(parts[f], axis=1)
        df = df.loc[:, ~df.columns.duplicated()].reindex(columns=tickers)
        df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
        df = df.sort_index()
        df = df[df.notna().any(axis=1)]   # drop only dates where nobody traded (not NaN cells)
        prices[f] = df.astype(float)
    CACHE_DIR.mkdir(exist_ok=True)
    pd.to_pickle(prices, PRICES_PKL)
    return prices


# ----------------------------------------------------------------------------
# coverage
# ----------------------------------------------------------------------------
def coverage_report() -> dict:
    m = build_membership()
    close = build_prices()["Close"]
    tickers = ever_members()
    close = close.reindex(columns=tickers)
    days = close.index[close.index >= UNIVERSE_START]
    mask = _member_mask(m, days, tickers)
    has = close.loc[days].notna()

    n_mem = mask.sum(axis=1)
    n_cov = (mask & has).sum(axis=1)
    share = n_cov / n_mem.replace(0, np.nan)

    by_year = {}
    for y, idx in pd.Series(days, index=days).groupby(days.year):
        d0 = idx.iloc[0]
        by_year[int(y)] = {
            "first_trading_day": str(d0.date()),
            "members_jan1": int(n_mem.loc[d0]),
            "covered_jan1": int(n_cov.loc[d0]),
            "share_jan1": round(float(share.loc[d0]), 4),
            "share_daily_avg": round(float(share.loc[idx.values].mean()), 4),
            "members_daily_avg": round(float(n_mem.loc[idx.values].mean()), 1),
        }

    no_data = [t for t in tickers if not close[t].notna().any()]
    # tickers whose Yahoo history only starts after their membership ended: almost
    # certainly a reused ticker (a different company) -> no usable data for the member.
    first = close.apply(lambda s: s.first_valid_index())
    member_days_cov = (mask & has).sum(axis=0)
    member_days = mask.sum(axis=0)
    no_member_overlap = [t for t in tickers if t not in no_data and member_days[t] > 0
                         and member_days_cov[t] == 0]
    partial = {t: round(float(member_days_cov[t] / member_days[t]), 3) for t in tickers
               if member_days[t] > 0 and 0 < member_days_cov[t] < member_days[t] * 0.95}

    total_md = int(mask.values.sum())
    cov_md = int((mask & has).values.sum())
    worst = min(by_year.items(), key=lambda kv: kv[1]["share_daily_avg"])
    sanity = membership_sanity()
    statement = (
        f"{len(tickers)} tickers were S&P 500 members at some point since {UNIVERSE_START.date()} "
        f"(per the Wikipedia reconstruction). Yahoo has no price data at all for {len(no_data)} of them "
        f"and another {len(no_member_overlap)} have data only outside their membership window "
        f"(likely reused tickers). Overall {cov_md / total_md:.1%} of member-days have a price. "
        f"Coverage is worst in {worst[0]} ({worst[1]['share_daily_avg']:.1%} of members priced on an average day) "
        f"and approaches 100% in recent years. The uncovered names are overwhelmingly companies that were "
        f"acquired, went bankrupt or were dropped, so a backtest on covered names still carries survivorship "
        f"bias in older years. Separately, the reconstructed membership itself undercounts in early years "
        f"(min yearly count {int(sanity['min'].min())} vs ~500) because Wikipedia's change table is incomplete "
        f"before ~2008, so some removed companies are missing from the universe entirely."
    )
    report = {
        "generated": str(pd.Timestamp.now().round("s")),
        "n_ever_members_since_2003": len(tickers),
        "n_no_data": len(no_data),
        "no_data_tickers": no_data,
        "n_data_only_outside_membership": len(no_member_overlap),
        "data_only_outside_membership": no_member_overlap,
        "partially_covered_member_spells": partial,
        "member_day_coverage": round(cov_md / total_md, 4),
        "by_year": by_year,
        "membership_count_by_year": {int(k): {c: float(v[c]) for c in v.index}
                                     for k, v in sanity.iterrows()},
        "statement": statement,
    }
    CACHE_DIR.mkdir(exist_ok=True)
    COVERAGE_JSON.write_text(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    m = build_membership(force=force)
    print(f"membership: {len(m)} spells, {m['ticker'].nunique()} tickers")
    if _BUILD_LOG:
        print("change rows by year:", _BUILD_LOG["change_rows_by_year"])
        print("Date-added fixes:", _BUILD_LOG["date_added_fixes"])
        a = _BUILD_LOG["anomalies"]
        print(f"anomalies: {len(a['added_not_present'])} add-events for tickers not in the set, "
              f"{len(a['removed_already_present'])} removals of tickers already in the set")
    print("\nmember count per year (business days):")
    print(membership_sanity().to_string())
    print(f"\nmembers on 2010-06-30: {len(members_on('2010-06-30'))}")
    build_prices(force=force)
    rep = coverage_report()
    print("\ncoverage by year:")
    print(pd.DataFrame(rep["by_year"]).T[["members_jan1", "covered_jan1", "share_jan1",
                                          "share_daily_avg"]].to_string())
    print(f"\nno Yahoo data: {rep['n_no_data']} of {rep['n_ever_members_since_2003']}")
    print("\n" + rep["statement"])
