"""Model evaluation: how good is each model compared with simply holding the benchmark (VOO)?

Pure functions on pandas/numpy data (scipy only for the normal CDF / quantile). Everything works on
DAILY account values; all returns, drawdowns and CI values are decimal fractions (0.12 = 12%),
except the Ulcer index, which is in percent points like the original definition.

Main entry point
----------------
    evaluate_models(equity, benchmark, rf, *, trials=None, seed=0, window_lengths=(21, 63, 126, 252),
                    n_windows=2000, n_boot=2000, block=20, n_trades=None) -> dict (JSON-serializable)

    equity : DataFrame, one column per model (benchmark column included) of daily account values
    rf     : annual T-bill rate as a decimal, indexed by date (train_data.risk_free(prices)). The return from
             day t-1 to day t is measured against rate(t-1) / 252, matching broker.accrue_interest.
    trials : optional {model: {"n_trials": int, "sharpe_var": float}} for the Deflated Sharpe.
             sharpe_var is the cross-sectional variance of the DAILY (non-annualised) Sharpe ratios of
             every variant tried for that model ("sharpe_var_annual" is accepted too and divided by 252).
             If n_trials > 1 and no variance is given, the variance of the daily Sharpes of the models in
             `equity` is used. Without trials, n_trials = 1 and DSR equals PSR(0).
    n_trades : optional {model: number of trades}, used only by the Gate 0 sanity check.

Verdict rules (from research/evaluation_methods.md, section 6; applied to whatever period `equity`
covers, which for selection must be TRAIN only)
-----------------------------------------------------------------------------------------------
Gate 0 (sanity)     at least 2 years of data; if n_trades is given, more than 30 trades.
Gate 1 (all three)  G1a  Sharpe(model) > Sharpe(bench) AND bootstrap P(Sharpe model > bench) >= 0.80
                    G1b  max drawdown <= 1.10 x bench's, OR Ulcer index <= bench's
                    G1c  daily CVaR95 <= 1.25 x bench's
Gate 2 (3 of 4)     G2a  12-month random windows: beats bench in >= 55% AND median excess > 0
                    G2b  rolling 12-month excess > 0 in >= 50% of windows AND worst >= -15 pp
                    G2c  no single calendar year supplies more than 60% of the total excess return
                    G2d  up capture / down capture > 1, OR down capture < 0.85 with up capture > 0.70
Gate 3 (both)       G3a  PSR vs the bench's Sharpe >= 0.90      G3b  DSR >= 0.95
Report only         PBO (CSCV) over all non-benchmark models, see result["pbo"].

Grades (one per model):
    Benchmark     the benchmark column itself.
    Strong        Gates 0, 1, 2 and 3 pass  (research label "GENUINE EDGE", still needs one TEST check).
    Promising     Gates 0, 1, 2 pass but Gate 3 fails (research "PROMISING / NOT PROVEN").
    Inconclusive  Gate 0 fails (too little data); or Sharpe beats the bench but the rest of Gate 1/2
                  fails; or "RISK REDUCER": max drawdown and Ulcer <= 0.7 x bench's with alpha t > 0.
    Weak          everything else (research "NO EDGE": Sharpe not above the bench's).
Score 0-100: G1a/G1b/G1c 15 points each, G2a-G2d 7.5 each, G3a 10, G3b 15; halved if Gate 0 fails.
Ranking (verdicts[*]["rank"]): grade order, then DSR, then bootstrap P, then Calmar. Never raw return.

final_verdicts(train_result, test_result) applies the research's TEST step (GENUINE EDGE / OVERFIT /
NO EDGE) once the TEST period has been evaluated with the same settings.

Helpers: probabilistic_sharpe, deflated_sharpe, expected_max_sharpe, min_track_record, stationary_bootstrap,
stationary_bootstrap_indices, pbo_cscv.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

A = 252                      # trading days per year
EULER_GAMMA = 0.5772156649015329
MIN_VOL = 0.005              # annual vol below this = effectively cash -> Sharpe 0
GRADE_ORDER = {"Strong": 0, "Promising": 1, "Inconclusive": 2, "Weak": 3, "Benchmark": 4}


# ------------------------------------------------------------------ Sharpe significance helpers
def _moments(x: np.ndarray) -> tuple[float, float, float]:
    """(daily Sharpe-like ratio mean/std, skew, RAW kurtosis) of a 1-D array."""
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    if len(x) < 3 or sd == 0 or not np.isfinite(sd):
        return 0.0, 0.0, 3.0
    z = (x - x.mean()) / x.std(ddof=0)
    return float(x.mean() / sd), float((z ** 3).mean()), float((z ** 4).mean())


def probabilistic_sharpe(sr: float, sr_star: float, n_obs: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """PSR = P(true Sharpe > sr_star) (Bailey & Lopez de Prado 2012).

    sr and sr_star are per-period (DAILY, not annualised) Sharpe ratios; kurt is RAW kurtosis (normal = 3)."""
    if n_obs < 2:
        return float("nan")
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    denom = math.sqrt(max(denom, 1e-12))
    return float(norm.cdf((sr - sr_star) * math.sqrt(n_obs - 1) / denom))


def expected_max_sharpe(n_trials: float, var: float) -> float:
    """Expected maximum Sharpe of n_trials unskilled strategies whose Sharpes have variance `var`
    (same scale as the result). 0 when n_trials <= 1."""
    if n_trials is None or n_trials <= 1 or var <= 0:
        return 0.0
    n = float(n_trials)
    return float(math.sqrt(var) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n)
                                   + EULER_GAMMA * norm.ppf(1 - 1 / (n * math.e))))


def deflated_sharpe(sr: float, n_obs: int, n_trials: float, sharpe_var: float,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """DSR = PSR with the hurdle set to the expected max Sharpe of n_trials noise strategies.
    sr and sharpe_var on the DAILY scale (Bailey & Lopez de Prado 2014)."""
    return probabilistic_sharpe(sr, expected_max_sharpe(n_trials, sharpe_var), n_obs, skew, kurt)


def min_track_record(sr: float, sr_star: float, skew: float = 0.0, kurt: float = 3.0, conf: float = 0.95) -> float:
    """Minimum number of daily observations for PSR(sr_star) to reach `conf` (inf if sr <= sr_star)."""
    if sr <= sr_star:
        return float("inf")
    return float(1 + (1 - skew * sr + (kurt - 1) / 4 * sr ** 2) * (norm.ppf(conf) / (sr - sr_star)) ** 2)


# ------------------------------------------------------------------ bootstrap
def stationary_bootstrap_indices(n_obs: int, n_boot: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_obs) row indices for the Politis-Romano stationary bootstrap with mean block `block`
    (blocks wrap around the end of the sample)."""
    p = 1.0 / max(block, 1.0)
    idx = np.empty((n_boot, n_obs), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, n_boot)
    jumps = rng.random((n_boot, n_obs)) < p
    fresh = rng.integers(0, n_obs, (n_boot, n_obs))
    for t in range(1, n_obs):
        idx[:, t] = np.where(jumps[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n_obs)
    return idx


def stationary_bootstrap(data, stat, n_boot: int = 2000, block: float = 20, seed: int = 0) -> np.ndarray:
    """Apply `stat` to n_boot stationary-bootstrap resamples of `data` (array/Series/DataFrame; rows are
    resampled together, so paired series keep their cross-correlation). Returns an array of stat values."""
    arr = np.asarray(data, float)
    idx = stationary_bootstrap_indices(len(arr), n_boot, block, np.random.default_rng(seed))
    return np.array([stat(arr[i]) for i in idx])


# ------------------------------------------------------------------ PBO via CSCV
def pbo_cscv(returns: pd.DataFrame, n_splits: int = 16, min_sd: float = MIN_VOL / math.sqrt(A)) -> dict:
    """Probability of Backtest Overfitting by Combinatorially Symmetric Cross-Validation
    (Bailey, Borwein, Lopez de Prado & Zhu 2017).

    returns: T x N daily returns of N candidate strategies. Rows are cut into n_splits equal contiguous
    blocks (the remainder at the end is dropped). For every way of choosing n_splits/2 blocks as
    in-sample (IS), the rest is out-of-sample (OOS): pick the strategy with the best IS Sharpe, find its
    OOS rank r in 1..N (1 = worst, ties get the average rank), w = r / (N + 1), logit = ln(w / (1 - w)).
    PBO = share of logits <= 0. All C(n_splits, n_splits/2) combinations are used (12870 for 16).
    A strategy whose per-period sd is below `min_sd` (cash-like, e.g. idle cash minus T-bills) gets Sharpe 0,
    otherwise its tiny-noise Sharpe of +/- thousands would always be picked (or always ranked last).
    """
    if n_splits % 2:
        raise ValueError("n_splits must be even")
    x = np.asarray(returns, float)
    x = x[~np.isnan(x).any(axis=1)]
    T, N = x.shape
    if N < 2:
        raise ValueError("need at least two strategies")
    size = T // n_splits
    if size < 2:
        raise ValueError("not enough rows for that many splits")
    blocks = x[: size * n_splits].reshape(n_splits, size, N)
    s1, s2 = blocks.sum(axis=1), (blocks ** 2).sum(axis=1)          # (S, N)
    combos = np.array(list(combinations(range(n_splits), n_splits // 2)))
    mask = np.zeros((len(combos), n_splits))
    mask[np.arange(len(combos))[:, None], combos] = 1.0
    n = size * n_splits // 2

    def sharpe(m):
        tot, sq = m @ s1, m @ s2
        mean = tot / n
        var = np.maximum((sq - n * mean ** 2) / (n - 1), 0)
        sd = np.sqrt(var)
        ok = sd > max(min_sd, 0.0)
        return np.where(ok, mean / np.where(ok, sd, 1), 0.0)

    sr_is, sr_oos = sharpe(mask), sharpe(1.0 - mask)
    best = sr_is.argmax(axis=1)
    oos_best = sr_oos[np.arange(len(combos)), best]
    below = (sr_oos < oos_best[:, None]).sum(axis=1)
    ties = (sr_oos == oos_best[:, None]).sum(axis=1)
    rank = below + (ties + 1) / 2.0                                   # average rank, 1 = worst
    w = rank / (N + 1)
    logits = np.log(w / (1 - w))
    return {"pbo": float((logits <= 0).mean()), "logits": logits.tolist(),
            "n_combinations": int(len(combos)), "n_strategies": int(N)}


# ------------------------------------------------------------------ per-model metrics
def _drawdown_stats(eq: np.ndarray) -> tuple[float, int, float, bool]:
    """(max drawdown as a negative fraction, longest underwater stretch in days, Ulcer index in %, recovered?)."""
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    under = dd < 0
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    ulcer = float(np.sqrt(np.mean((100 * dd) ** 2)))
    return float(dd.min()), int(longest), ulcer, bool(not under[-1])


def _capture(r: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Morningstar geometric up/down capture on monthly returns."""
    rm = (1 + r).resample("ME").prod() - 1
    bm = (1 + b).resample("ME").prod() - 1

    def geo(x):
        return float(np.prod(1 + x) ** (1 / len(x)) - 1) if len(x) else float("nan")

    up, down = bm > 0, bm < 0
    upcap = geo(rm[up]) / geo(bm[up]) if up.any() else float("nan")
    downcap = geo(rm[down]) / geo(bm[down]) if down.any() else float("nan")
    return upcap, downcap


def _capture_gate(up: float, down: float) -> bool:
    """Gate 2d (research rule 7): UpCap / DownCap > 1, or DownCap < 85% with UpCap > 70%.
    DownCap <= 0 (gains in the benchmark's down months) passes only if UpCap > 0 too."""
    if up is None or down is None or not (np.isfinite(up) and np.isfinite(down)):
        return False
    if down <= 0:
        return bool(up > 0)
    return bool(up / down > 1 or (down < 0.85 and up > 0.70))


def _ols_alpha_beta(y: np.ndarray, x: np.ndarray, lags: int = 5) -> tuple[float, float, float]:
    """OLS y = a + b x; returns (a, b, Newey-West t-stat of a)."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    if np.var(x) == 0:
        return float(y.mean()), 0.0, float("nan")
    u = y - X @ coef
    n = len(y)
    if np.abs(u).max() < 1e-12:      # perfect fit (e.g. the benchmark against itself)
        a = float(coef[0])
        t = 0.0 if abs(a) < 1e-12 else math.copysign(float("inf"), a)   # inf -> None in the JSON output
        return a, float(coef[1]), t
    xu = X * u[:, None]
    S = xu.T @ xu
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = xu[L:].T @ xu[:-L]
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    cov = XtX_inv @ S @ XtX_inv * n / (n - 2)
    se = math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else float("nan")
    return float(coef[0]), float(coef[1]), float(coef[0] / se) if se and se > 0 else float("nan")


def _clean(x):
    """Make values JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


# ------------------------------------------------------------------ main entry point
def evaluate_models(equity: pd.DataFrame, benchmark: str, rf: pd.Series, *, trials: dict | None = None,
                    seed: int = 0, window_lengths=(21, 63, 126, 252), n_windows: int = 2000,
                    n_boot: int = 2000, block: float = 20, n_trades: dict | None = None) -> dict:
    """Score every model in `equity` against the `benchmark` column. See the module docstring."""
    if benchmark not in equity.columns:
        raise ValueError(f"benchmark column {benchmark!r} missing")
    eq = equity.sort_index().ffill().dropna(how="any").astype(float)
    if len(eq) < 30:
        raise ValueError("need at least 30 aligned days")
    names = list(eq.columns)
    rets = eq.pct_change().iloc[1:]
    dates = rets.index
    # rf is an annual rate quoted on (possibly different) dates. Put it on the equity dates via the union of
    # both indexes (so no quote is lost), forward-fill, and use the rate known at the START of each day's
    # return (t-1 -> t), exactly as broker.accrue_interest does. Idle cash then has ~0 excess return.
    rf = pd.Series(rf, dtype=float).sort_index()
    rf = rf[~rf.index.duplicated(keep="last")]
    rf_on_eq = rf.reindex(rf.index.union(eq.index)).ffill().bfill().reindex(eq.index).fillna(0.0)
    rf_d = rf_on_eq.to_numpy()[:-1] / A
    R = rets.to_numpy()                                   # (T, M)
    T, M = R.shape
    E = R - rf_d[:, None]                                 # excess over cash
    bi = names.index(benchmark)
    b = R[:, bi]
    years = T / A
    rng = np.random.default_rng(seed)

    # ---- point metrics
    daily_sr, skews, kurts, models = {}, {}, {}, {}
    for j, name in enumerate(names):
        r, e = R[:, j], E[:, j]
        vol = r.std(ddof=1) * math.sqrt(A)
        sr_d, g3, g4 = _moments(e)
        if vol < MIN_VOL:
            sr_d = 0.0
        daily_sr[name], skews[name], kurts[name] = sr_d, g3, g4
        growth = eq[name].iloc[-1] / eq[name].iloc[0]
        cagr = growth ** (1 / years) - 1 if growth > 0 else -1.0
        mdd, dd_days, ulcer, recovered = _drawdown_stats(eq[name].to_numpy())
        downside = math.sqrt(np.mean(np.minimum(r - rf_d, 0) ** 2))
        q05 = np.quantile(r, 0.05)
        active = r - b
        te = active.std(ddof=1) * math.sqrt(A)
        alpha_d, beta, alpha_t = _ols_alpha_beta(e, b - rf_d)
        upcap, downcap = _capture(rets[name], rets[benchmark])
        models[name] = {
            "cagr": cagr, "vol": vol, "sharpe": sr_d * math.sqrt(A),
            "sortino": e.mean() / downside * math.sqrt(A) if downside > 0 and vol >= MIN_VOL else 0.0,
            "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
            "max_dd": mdd, "max_dd_days": dd_days, "dd_recovered": recovered, "ulcer": ulcer,
            "martin": (cagr - float(np.mean(rf_d)) * A) / (ulcer / 100) if ulcer > 0 else float("nan"),
            "cvar_95": float(-r[r <= q05].mean()),
            "beta": beta, "alpha_ann": alpha_d * A, "alpha_t": alpha_t,
            "info_ratio": active.mean() * A / te if te > 1e-12 else 0.0, "tracking_error": te,
            "up_capture": upcap, "down_capture": downcap,
            "skew": g3, "kurtosis": g4, "years": years, "n_days": T,
        }

    # ---- PSR / DSR
    sr_b = daily_sr[benchmark]
    pool_var = float(np.var([daily_sr[n] for n in names if n != benchmark], ddof=1)) if M > 2 else 0.0
    for name in names:
        sr_d, g3, g4 = daily_sr[name], skews[name], kurts[name]
        t = (trials or {}).get(name, {}) or {}
        n_tr = int(t.get("n_trials", 1) or 1)
        var = t.get("sharpe_var")
        if var is None and t.get("sharpe_var_annual") is not None:
            var = t["sharpe_var_annual"] / A
        if var is None:
            var = pool_var
        m = models[name]
        m["psr"] = probabilistic_sharpe(sr_d, 0.0, T, g3, g4)
        m["psr_vs_bench"] = probabilistic_sharpe(sr_d, sr_b, T, g3, g4)
        m["dsr"] = deflated_sharpe(sr_d, T, n_tr, var, g3, g4)
        m["dsr_n_trials"] = n_tr
        m["dsr_hurdle_sharpe"] = expected_max_sharpe(n_tr, var) * math.sqrt(A)
        m["min_track_record_years"] = min_track_record(sr_d, sr_b, g3, g4) / A

    # ---- paired stationary bootstrap (same resampled days for every model)
    idx = stationary_bootstrap_indices(T, n_boot, block, rng)
    Eb_res = E[:, bi][idx]
    sd_b = Eb_res.std(axis=1, ddof=1)
    sr_b_boot = np.where(sd_b > 0, Eb_res.mean(axis=1) / np.where(sd_b > 0, sd_b, 1), 0.0)
    g_b = np.log1p(b)[idx].sum(axis=1)
    for j, name in enumerate(names):
        er = E[:, j][idx]
        sd = er.std(axis=1, ddof=1)
        sr_s = np.where(sd > 0, er.mean(axis=1) / np.where(sd > 0, sd, 1), 0.0)
        if models[name]["vol"] < MIN_VOL:
            sr_s = np.zeros(n_boot)
        diff = (sr_s - sr_b_boot) * math.sqrt(A)
        g_s = np.log1p(R[:, j])[idx].sum(axis=1)
        ex_cagr = np.exp(g_s / years) - np.exp(g_b / years)
        m = models[name]
        m["boot_p_sharpe_beats_bench"] = float((diff > 0).mean()) if name != benchmark else 0.5
        m["boot_sharpe_diff_ci"] = [float(v) for v in np.percentile(diff, [5, 50, 95])]
        m["boot_excess_cagr_ci"] = [float(v) for v in np.percentile(ex_cagr, [5, 50, 95])]

    # ---- random windows and rolling 12 months (from cumulative log growth)
    logeq = np.log(eq.to_numpy())                          # (T+1, M)
    windows = {}
    lengths = sorted(set(int(L) for L in window_lengths) | {252})
    w252 = {}
    for L in lengths:
        if L >= len(logeq):
            continue
        starts = rng.integers(0, len(logeq) - L, n_windows)
        wr = np.exp(logeq[starts + L] - logeq[starts]) - 1          # (n_windows, M)
        ex = wr - wr[:, [bi]]
        block_out = {}
        for j, name in enumerate(names):
            block_out[name] = {
                "beat_pct": float((ex[:, j] > 0).mean() + 0.5 * (ex[:, j] == 0).mean()) * 100,
                "pos_pct": float((wr[:, j] > 0).mean()) * 100,
                "median_excess": float(np.median(ex[:, j])), "p10_excess": float(np.percentile(ex[:, j], 10)),
                "worst": float(wr[:, j].min()), "best": float(wr[:, j].max()), "median": float(np.median(wr[:, j])),
            }
        if L == 252:
            w252 = block_out
        if L in window_lengths:
            windows[str(L)] = block_out

    roll = {}
    if len(logeq) > 252:
        rr = np.exp(logeq[252:] - logeq[:-252]) - 1
        rex = rr - rr[:, [bi]]
        for j, name in enumerate(names):
            roll[name] = (float((rex[:, j] > 0).mean() + 0.5 * (rex[:, j] == 0).mean()), float(rex[:, j].min()))
    for name in names:
        models[name]["pct_time_ahead_rolling_12m"] = roll[name][0] * 100 if name in roll else float("nan")
        models[name]["worst_rolling_12m_excess"] = roll[name][1] if name in roll else float("nan")

    # ---- calendar years
    calendar = {}
    for name in names:
        s = eq[name]
        yr = s.groupby(s.index.year)
        prev_close = yr.last().shift(1)
        first_val = yr.first()
        base = prev_close.fillna(first_val)
        calendar[name] = {str(y): float(v) for y, v in (yr.last() / base - 1).items()}

    # ---- verdicts
    bm = models[benchmark]
    verdicts = {}
    for name in names:
        m = models[name]
        if name == benchmark:
            verdicts[name] = {"grade": "Benchmark", "label": "Benchmark", "score": 50, "gates": {},
                              "reasons": ["This is the yardstick every other model is compared with."]}
            continue
        g, why = {}, []
        g["g0"] = years >= 2 and (n_trades is None or name not in n_trades or n_trades[name] > 30)
        if years < 2:
            why.append(f"Only {years:.1f} years of data; at least 2 are needed to judge.")
        if n_trades and name in n_trades and n_trades[name] <= 30:
            why.append(f"Only {n_trades[name]} trades; too few to judge.")
        dsr_ = m["sharpe"] - bm["sharpe"]
        g["g1a"] = dsr_ > 0 and m["boot_p_sharpe_beats_bench"] >= 0.80
        why.append(f"Risk-adjusted return (Sharpe) {m['sharpe']:.2f} vs {bm['sharpe']:.2f} for the benchmark; "
                   f"{m['boot_p_sharpe_beats_bench']:.0%} chance it is truly higher (need 80%).")
        g["g1b"] = abs(m["max_dd"]) <= 1.10 * abs(bm["max_dd"]) or m["ulcer"] <= bm["ulcer"]
        why.append(f"Worst drop {m['max_dd']:.0%} vs {bm['max_dd']:.0%}"
                   + (" - acceptable." if g["g1b"] else " - deeper and more painful than the benchmark."))
        g["g1c"] = m["cvar_95"] <= 1.25 * bm["cvar_95"]
        if not g["g1c"]:
            why.append(f"Bad days are much worse: average worst-5% day {-m['cvar_95']:.1%} vs {-bm['cvar_95']:.1%}.")
        w = w252.get(name)
        g["g2a"] = bool(w) and w["beat_pct"] >= 55 and w["median_excess"] > 0
        if w:
            why.append(f"Beat the benchmark in {w['beat_pct']:.0f}% of random 12-month periods (need 55%).")
        ahead, worst = m["pct_time_ahead_rolling_12m"], m["worst_rolling_12m_excess"]
        g["g2b"] = bool(np.isfinite(ahead)) and ahead >= 50 and worst >= -0.15
        cal_ex = [calendar[name][y] - calendar[benchmark][y] for y in calendar[name]]
        tot = sum(cal_ex)
        g["g2c"] = len(cal_ex) >= 2 and tot > 0 and max(cal_ex) <= 0.60 * tot
        if tot > 0 and not g["g2c"] and len(cal_ex) >= 2:
            why.append("Most of the edge came from a single year.")
        up, down = m["up_capture"], m["down_capture"]
        g["g2d"] = _capture_gate(up, down)
        g["g3a"] = m["psr_vs_bench"] >= 0.90
        g["g3b"] = m["dsr"] >= 0.95
        why.append(f"Deflated Sharpe confidence {m['dsr']:.0%} after {m['dsr_n_trials']} variant(s) tried (need 95%).")
        gate1 = g["g1a"] and g["g1b"] and g["g1c"]
        gate2 = sum(g[k] for k in ("g2a", "g2b", "g2c", "g2d")) >= 3
        gate3 = g["g3a"] and g["g3b"]
        risk_reducer = (abs(m["max_dd"]) <= 0.7 * abs(bm["max_dd"]) and m["ulcer"] <= 0.7 * bm["ulcer"]
                        and (m["alpha_t"] or 0) > 0)
        if not g["g0"]:
            grade, label = "Inconclusive", "Insufficient data"
        elif gate1 and gate2 and gate3:
            grade, label = "Strong", "Genuine edge (confirm once on TEST)"
        elif gate1 and gate2:
            grade, label = "Promising", "Promising / not proven"
            why.append("Looks good, but not enough evidence yet to rule out luck.")
        elif risk_reducer:
            grade, label = "Inconclusive", "Risk reducer"
            why.append("Much smaller drawdowns than the benchmark: a defensive option, not an outperformer.")
        elif dsr_ > 0:
            grade, label = "Inconclusive", "Mixed evidence"
        else:
            grade, label = "Weak", "No edge"
            why.append("Did not beat simply holding the benchmark on a risk-adjusted basis.")
        score = (15 * (g["g1a"] + g["g1b"] + g["g1c"]) + 7.5 * (g["g2a"] + g["g2b"] + g["g2c"] + g["g2d"])
                 + 10 * g["g3a"] + 15 * g["g3b"])
        if not g["g0"]:
            score /= 2
        verdicts[name] = {"grade": grade, "label": label, "score": int(round(score)),
                          "gates": {k: bool(v) for k, v in g.items()}, "reasons": why}

    order = sorted(names, key=lambda n: (GRADE_ORDER[verdicts[n]["grade"]], -models[n]["dsr"],
                                         -models[n]["boot_p_sharpe_beats_bench"],
                                         -(models[n]["calmar"] if np.isfinite(models[n]["calmar"]) else -1e9)))
    for i, n in enumerate(order, 1):
        verdicts[n]["rank"] = i

    # ---- report-only PBO over the candidate set
    pbo = None
    cand = [n for n in names if n != benchmark]
    if len(cand) >= 2 and T >= 16 * 4:
        res = pbo_cscv(rets[cand] - rf_d[:, None], 16)
        pbo = {"pbo": res["pbo"], "n_strategies": res["n_strategies"], "n_combinations": res["n_combinations"],
               "logit_median": float(np.median(res["logits"]))}

    return _clean({
        "benchmark": benchmark, "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()),
        "n_days": T, "models": models, "windows": windows, "calendar": calendar, "verdicts": verdicts,
        "pbo": pbo, "methods": METHODS,
        "settings": {"seed": seed, "n_windows": n_windows, "n_boot": n_boot, "block": block,
                     "window_lengths": list(window_lengths)},
    })


def final_verdicts(train: dict, test: dict, pbo: float | None = None) -> dict:
    """Research step 2: given evaluate_models() on TRAIN (selection) and on TEST (run once, same settings),
    return {model: label} with GENUINE EDGE / PROMISING / RISK REDUCER / NO EDGE / OVERFIT / BENCHMARK."""
    out = {}
    for name, v in train["verdicts"].items():
        tm = test["models"].get(name)
        if v["grade"] == "Benchmark":
            out[name] = "BENCHMARK"
            continue
        if tm is None:
            out[name] = "NO TEST DATA"
            continue
        bench = test["models"][test["benchmark"]]
        lo = tm["boot_sharpe_diff_ci"][0]
        passed_train = v["grade"] in ("Strong", "Promising")
        if (pbo is not None and pbo > 0.5 and passed_train) or (
                passed_train and tm["sharpe"] < bench["sharpe"] and tm["boot_p_sharpe_beats_bench"] < 0.3):
            out[name] = "OVERFIT"
        elif v["grade"] == "Strong" and tm["sharpe"] > bench["sharpe"] and lo > -0.25 and \
                abs(tm["max_dd"]) <= 1.10 * abs(bench["max_dd"]):
            out[name] = "GENUINE EDGE"
        elif v["grade"] in ("Strong", "Promising"):
            out[name] = "PROMISING / NOT PROVEN"
        elif v["label"] == "Risk reducer":
            out[name] = "RISK REDUCER"
        else:
            out[name] = "NO EDGE"
    return out


METHODS = [
    {"key": "cagr", "label": "CAGR", "explain": "Average yearly growth rate of the account, compounded."},
    {"key": "vol", "label": "Volatility", "explain": "How much daily returns swing, scaled to a year (standard deviation x sqrt 252)."},
    {"key": "sharpe", "label": "Sharpe ratio", "explain": "Return above T-bills per unit of volatility, per year. Higher is better; 0 for a model sitting in cash."},
    {"key": "sortino", "label": "Sortino ratio", "explain": "Like Sharpe but only penalises downside moves below the T-bill rate."},
    {"key": "calmar", "label": "Calmar ratio", "explain": "CAGR divided by the worst peak-to-trough drop. Rewards growth without deep crashes."},
    {"key": "max_dd", "label": "Max drawdown", "explain": "Largest fall from a previous high to a later low (negative fraction)."},
    {"key": "max_dd_days", "label": "Longest drawdown", "explain": "Most trading days spent below a previous high before recovering (or until the end)."},
    {"key": "ulcer", "label": "Ulcer index", "explain": "Average depth and length of drawdowns (root-mean-square % below the high). Lower is calmer."},
    {"key": "martin", "label": "Martin ratio", "explain": "Return above T-bills divided by the Ulcer index."},
    {"key": "cvar_95", "label": "CVaR 95% (daily)", "explain": "Average loss on the worst 5% of days. Lower is safer."},
    {"key": "beta", "label": "Beta", "explain": "How much the model moves with the benchmark: 1 = same as the market, 0 = unrelated."},
    {"key": "alpha_ann", "label": "Alpha (yearly)", "explain": "Return not explained by market exposure (CAPM regression), per year."},
    {"key": "alpha_t", "label": "Alpha t-stat", "explain": "How many standard errors alpha is from zero (Newey-West). Above ~2 is meaningful."},
    {"key": "info_ratio", "label": "Information ratio", "explain": "Average yearly return above the benchmark divided by tracking error. 0.5 good, 1.0 exceptional."},
    {"key": "tracking_error", "label": "Tracking error", "explain": "Yearly volatility of the difference between the model and the benchmark."},
    {"key": "up_capture", "label": "Up capture", "explain": "Share of the benchmark's gains captured in its up months (monthly, geometric). Above 1 = gains more."},
    {"key": "down_capture", "label": "Down capture", "explain": "Share of the benchmark's losses suffered in its down months. Below 1 = loses less."},
    {"key": "psr", "label": "PSR", "explain": "Probability that the true Sharpe is above 0, given the track length, skew and fat tails."},
    {"key": "psr_vs_bench", "label": "PSR vs benchmark", "explain": "Probability that the true Sharpe is above the benchmark's Sharpe."},
    {"key": "dsr", "label": "Deflated Sharpe", "explain": "PSR after accounting for how many variants were tried; the best of many random tries looks good by luck. 95% = convincing."},
    {"key": "boot_p_sharpe_beats_bench", "label": "Bootstrap P(beats)", "explain": "Share of 'reshuffled history' simulations (block bootstrap) where the model's Sharpe beats the benchmark's."},
    {"key": "boot_excess_cagr_ci", "label": "Excess CAGR range", "explain": "5th / 50th / 95th percentile of yearly growth above the benchmark across bootstrap simulations."},
    {"key": "pct_time_ahead_rolling_12m", "label": "% of years ahead", "explain": "Share of all rolling 12-month periods in which the model beat the benchmark."},
    {"key": "windows.beat_pct", "label": "Win rate (random windows)", "explain": "Share of randomly chosen start dates where the model beat the benchmark over that holding period."},
    {"key": "windows.median_excess", "label": "Median excess", "explain": "Typical return above the benchmark over that holding period."},
    {"key": "calendar", "label": "Calendar returns", "explain": "Return in each calendar year (partial years included)."},
    {"key": "pbo", "label": "PBO", "explain": "Probability of backtest overfitting: how often the best model on one half of the history ranks below median on the other half. Above 0.5 = selection is mostly luck."},
    {"key": "verdict", "label": "Verdict", "explain": "Strong / Promising / Inconclusive / Weak from gates on risk-adjusted return, drawdowns, consistency and luck-adjusted significance."},
]
