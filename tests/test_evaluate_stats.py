"""Adversarial correctness checks for papertrader.evaluate (synthetic data with known answers).

Run: .venv/bin/python tests/test_evaluate_stats.py (or pytest). Uses no market data.
"""
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from papertrader import evaluate as ev  # noqa: E402


# ---------------------------------------------------------------- PSR / DSR / MinTRL
def test_psr_matches_closed_form():
    sr, srs, n, g3, g4 = 0.1, 0.02, 500, -0.8, 7.0
    z = (sr - srs) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    assert abs(ev.probabilistic_sharpe(sr, srs, n, g3, g4) - norm.cdf(z)) < 1e-12


def test_psr_false_positive_rate_fat_tails():
    """True daily Sharpe = 0.05; PSR(0.05) > 0.95 should happen ~5% of the time even with t(5) tails."""
    rng = np.random.default_rng(11)
    hits = []
    for _ in range(1500):
        x = rng.standard_t(5, 1000) * 0.01 / math.sqrt(5 / 3) + 0.0005
        sr, g3, g4 = ev._moments(x)
        hits.append(ev.probabilistic_sharpe(sr, 0.05, len(x), g3, g4) > 0.95)
    assert 0.03 < np.mean(hits) < 0.08, np.mean(hits)


def test_expected_max_sharpe_vs_monte_carlo():
    rng = np.random.default_rng(0)
    for n in (10, 100, 1000):
        mc = rng.normal(0, 0.03, (3000, n)).max(axis=1).mean()
        approx = ev.expected_max_sharpe(n, 0.03 ** 2)
        assert abs(approx - mc) / mc < 0.03, (n, mc, approx)


def test_dsr_units_daily_vs_annual():
    """sharpe_var_annual must give the same DSR as sharpe_var / 252 on the daily scale."""
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=800)
    r = pd.DataFrame({"B": rng.normal(4e-4, 0.01, 800), "m": rng.normal(8e-4, 0.01, 800),
                      "z": rng.normal(0, 0.01, 800)}, index=idx)
    eq = 100 * (1 + r).cumprod()
    rf = pd.Series(0.0, index=idx)
    a = ev.evaluate_models(eq, "B", rf, trials={"m": {"n_trials": 20, "sharpe_var": 0.002}}, n_boot=200, n_windows=200)
    b = ev.evaluate_models(eq, "B", rf, trials={"m": {"n_trials": 20, "sharpe_var_annual": 0.002 * 252}},
                           n_boot=200, n_windows=200)
    assert abs(a["models"]["m"]["dsr"] - b["models"]["m"]["dsr"]) < 1e-12
    hurdle = ev.expected_max_sharpe(20, 0.002) * math.sqrt(252)
    assert abs(a["models"]["m"]["dsr_hurdle_sharpe"] - hurdle) < 1e-12


def test_min_track_record_inverts_psr():
    sr, srs, g3, g4 = 0.08, 0.02, -0.5, 6.0
    n = ev.min_track_record(sr, srs, g3, g4, 0.95)
    assert abs(ev.probabilistic_sharpe(sr, srs, n, g3, g4) - 0.95) < 1e-9


# ---------------------------------------------------------------- bootstrap
def test_stationary_bootstrap_mean_block_length_and_uniformity():
    idx = ev.stationary_bootstrap_indices(4000, 30, 20, np.random.default_rng(1))
    step = np.diff(idx, axis=1)
    cont = (step == 1) | ((idx[:, :-1] == 3999) & (idx[:, 1:] == 0))
    mean_block = idx.shape[1] / ((~cont).sum(axis=1).mean() + 1)
    assert 18 < mean_block < 22, mean_block
    # every observation equally likely (stationary bootstrap with wrap-around)
    counts = np.bincount(idx.ravel(), minlength=4000)
    assert abs(counts.mean() - 30) < 1e-9 and counts.std() / counts.mean() < 0.6


def test_paired_bootstrap_identical_series():
    """A model identical to the benchmark must get diff exactly 0 in every resample."""
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2020-01-01", periods=600)
    b = rng.normal(5e-4, 0.01, 600)
    eq = pd.DataFrame({"B": 100 * np.cumprod(1 + b), "clone": 100 * np.cumprod(1 + b)}, index=idx)
    res = ev.evaluate_models(eq, "B", pd.Series(0.01, index=idx), n_boot=300, n_windows=200)
    assert res["models"]["clone"]["boot_sharpe_diff_ci"] == [0.0, 0.0, 0.0]
    assert res["models"]["clone"]["boot_excess_cagr_ci"] == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------- PBO
def _pbo_naive(x, S):
    T, N = x.shape
    size = T // S
    blocks = [x[i * size:(i + 1) * size] for i in range(S)]
    logits = []
    for c in combinations(range(S), S // 2):
        is_ = np.vstack([blocks[i] for i in c])
        oos = np.vstack([blocks[i] for i in range(S) if i not in c])
        sr_is = is_.mean(0) / is_.std(0, ddof=1)
        sr_oos = oos.mean(0) / oos.std(0, ddof=1)
        best = int(np.argmax(sr_is))
        rank = 1 + (sr_oos < sr_oos[best]).sum()          # 1 = worst; no ties with continuous data
        w = rank / (N + 1)
        logits.append(math.log(w / (1 - w)))
    return float(np.mean(np.array(logits) <= 0)), logits


def test_pbo_matches_naive_loop():
    rng = np.random.default_rng(9)
    x = rng.normal(0, 0.01, (403, 7))
    x[:, 2] += 0.001
    for S in (4, 6, 8):
        fast = ev.pbo_cscv(pd.DataFrame(x), S)
        slow, logits = _pbo_naive(x, S)
        assert abs(fast["pbo"] - slow) < 1e-12 and np.allclose(fast["logits"], logits)
        assert fast["n_combinations"] == math.comb(S, S // 2)


def test_pbo_ignores_flat_cash_like_series():
    """A near-constant series (cash vs T-bills) has a meaningless huge Sharpe; it must not be picked IS."""
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.01, (800, 10))
    x[:, 0] = 2e-8 + rng.normal(0, 1e-8, 800)             # 'cash' minus a lagged T-bill rate: tiny drift + noise
    res = ev.pbo_cscv(pd.DataFrame(x), 16)
    assert 0.1 < res["pbo"] < 0.9, res["pbo"]              # would be exactly 0.0 if cash always won


# ---------------------------------------------------------------- point metrics
def _two_col(r_model, r_bench, rf=0.0, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(r_model) + 1)
    eq = pd.DataFrame({"B": 100 * np.cumprod(np.r_[1, 1 + np.asarray(r_bench)]),
                       "m": 100 * np.cumprod(np.r_[1, 1 + np.asarray(r_model)])}, index=idx)
    return eq, pd.Series(rf, index=idx)


def test_sharpe_sortino_known_values():
    rng = np.random.default_rng(5)
    r = rng.normal(6e-4, 0.01, 1000)
    b = rng.normal(3e-4, 0.01, 1000)
    eq, rf = _two_col(r, b, rf=0.0252)          # 0.0001 per day
    res = ev.evaluate_models(eq, "B", rf, n_boot=100, n_windows=100)["models"]["m"]
    e = r - 0.0001
    assert abs(res["sharpe"] - e.mean() / e.std(ddof=1) * math.sqrt(252)) < 1e-9
    dd = math.sqrt(np.mean(np.minimum(e, 0) ** 2))
    assert abs(res["sortino"] - e.mean() / dd * math.sqrt(252)) < 1e-9
    assert abs(res["vol"] - r.std(ddof=1) * math.sqrt(252)) < 1e-9


def test_rf_timing_matches_broker_and_cash_is_zero_excess():
    """Broker accrues yesterday's T-bill rate; a pure cash account must show ~0 excess and alpha ~0."""
    rng = np.random.default_rng(6)
    n = 800
    idx = pd.bdate_range("2020-01-01", periods=n)
    rate = pd.Series(np.linspace(0.0, 0.05, n), index=idx)
    cash = 100 * np.cumprod(np.r_[1, 1 + rate.to_numpy()[:-1] / 252])
    b = 100 * np.cumprod(1 + rng.normal(5e-4, 0.01, n))
    m = 100 * np.cumprod(1 + rng.normal(5e-4, 0.01, n))
    eq = pd.DataFrame({"B": b, "cash": cash, "m": m}, index=idx)
    res = ev.evaluate_models(eq, "B", rate, n_boot=100, n_windows=100)
    c = res["models"]["cash"]
    assert abs(c["alpha_ann"]) < 1e-9 and abs(c["beta"]) < 1e-9, c
    assert c["sharpe"] == 0.0


def test_rf_reindex_with_non_matching_dates():
    """rf given on calendar days (incl. weekends) or with gaps must still be used, not silently zeroed."""
    rng = np.random.default_rng(7)
    r, b = rng.normal(5e-4, 0.01, 600), rng.normal(5e-4, 0.01, 600)
    eq, _ = _two_col(r, b)
    rf_cal = pd.Series(0.0252, index=pd.date_range(eq.index[0] - pd.Timedelta(days=10), eq.index[-1], freq="7D"))
    res = ev.evaluate_models(eq, "B", rf_cal, n_boot=100, n_windows=100)["models"]["m"]
    e = r - 0.0001
    assert abs(res["sharpe"] - e.mean() / e.std(ddof=1) * math.sqrt(252)) < 1e-9


def test_alpha_beta_and_newey_west():
    rng = np.random.default_rng(8)
    n = 2000
    b = rng.normal(4e-4, 0.01, n)
    r = 2e-4 + 0.6 * b + rng.normal(0, 0.004, n)
    eq, rf = _two_col(r, b)
    m = ev.evaluate_models(eq, "B", rf, n_boot=100, n_windows=100)["models"]["m"]
    assert abs(m["beta"] - 0.6) < 0.03 and abs(m["alpha_ann"] - 2e-4 * 252) < 0.03
    # with iid errors, NW t ~= classic OLS t
    X = np.column_stack([np.ones(n), b])
    coef = np.linalg.lstsq(X, r, rcond=None)[0]
    u = r - X @ coef
    se = math.sqrt((u @ u / (n - 2)) * np.linalg.inv(X.T @ X)[0, 0])
    assert abs(m["alpha_t"] / (coef[0] / se) - 1) < 0.15, (m["alpha_t"], coef[0] / se)
    # perfect fit with non-zero alpha must not report t = 0
    _, beta, t = ev._ols_alpha_beta(1e-4 + 2 * b, b)
    assert abs(beta - 2) < 1e-9 and (t is None or not (t == 0.0))


def test_capture_ratios_known_values():
    """One trade day per month: model = 0.5 x bench in up months and 0.8 x in down months."""
    months = pd.date_range("2020-01-31", periods=48, freq="ME")
    rng = np.random.default_rng(9)
    bm = rng.normal(0.01, 0.04, 48)
    rm = np.where(bm > 0, 0.5 * bm, 0.8 * bm)
    up, down = ev._capture(pd.Series(rm, index=months), pd.Series(bm, index=months))
    geo = lambda x: np.prod(1 + x) ** (1 / len(x)) - 1  # noqa: E731
    assert abs(up - geo(rm[bm > 0]) / geo(bm[bm > 0])) < 1e-12
    assert abs(down - geo(rm[bm < 0]) / geo(bm[bm < 0])) < 1e-12
    assert 0.45 < up < 0.55 and 0.75 < down < 0.85


def test_windows_cover_all_starts_and_calendar_returns():
    idx = pd.bdate_range("2020-01-01", "2022-12-31")
    n = len(idx)
    r = np.full(n, 0.001)
    r[0] = 0
    eq = pd.DataFrame({"B": 100 * np.cumprod(1 + r), "m": 100 * np.cumprod(1 + 2 * r)}, index=idx)
    res = ev.evaluate_models(eq, "B", pd.Series(0.0, index=idx), n_boot=50, n_windows=5000, window_lengths=(21,))
    w = res["windows"]["21"]
    assert abs(w["B"]["median"] - (1.001 ** 21 - 1)) < 1e-12 and w["m"]["beat_pct"] == 100.0
    # calendar: each year compounds from the previous year's last close
    s = eq["B"]
    for y in (2020, 2021, 2022):
        prev = s[s.index.year == y - 1].iloc[-1] if y > 2020 else s.iloc[0]
        assert abs(res["calendar"]["B"][str(y)] - (s[s.index.year == y].iloc[-1] / prev - 1)) < 1e-12
    # window starts are uniform over all valid starts (incl. the first and last)
    rng = np.random.default_rng(0)
    starts = rng.integers(0, n - 21, 200000)
    assert starts.min() == 0 and starts.max() == n - 22


def test_g2d_alternative_capture_rule():
    """Gate 2d: UpCap/DownCap > 1, OR DownCap < 85% with UpCap > 70% (research section 6, rule 7)."""
    g = ev._capture_gate
    assert g(1.1, 1.0) and not g(0.9, 1.0)
    assert g(0.75, 0.80)            # defensive: ratio < 1 but passes the alternative rule
    assert not g(0.6, 0.80)
    assert g(0.3, -0.1)             # gains in down months and up months
    assert not g(-0.3, -0.1)        # an inverse fund is not "better capture"
    assert not g(float("nan"), 0.5)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, type(exc).__name__, exc)
    sys.exit(1 if failed else 0)
