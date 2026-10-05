"""Sanity checks for papertrader.evaluate. Run: .venv/bin/python tests/test_evaluate.py (or pytest)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from papertrader import evaluate as ev  # noqa: E402


def _synthetic(n_days=1000, n_noise=5, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    bench = rng.normal(0.0005, 0.012, n_days)
    cols = {"BENCH": bench}
    for k in range(n_noise):
        cols[f"noise{k}"] = rng.normal(0.0, 0.01, n_days)
    cols["levered"] = 2 * bench
    rets = pd.DataFrame(cols, index=idx)
    equity = 10_000 * (1 + rets).cumprod()
    rf = pd.Series(0.0, index=idx)
    return equity, rf


def test_psr_noise_about_half():
    rng = np.random.default_rng(3)
    vals = []
    for _ in range(200):
        x = rng.normal(0, 0.01, 1000)
        sr, g3, g4 = ev._moments(x)
        vals.append(ev.probabilistic_sharpe(sr, 0.0, len(x), g3, g4))
    assert abs(np.mean(vals) - 0.5) < 0.06, np.mean(vals)


def test_dsr_drops_with_trials():
    sr = 0.08  # daily, ~1.27 annual
    dsrs = [ev.deflated_sharpe(sr, 1000, n, 0.03 ** 2) for n in (1, 10, 100, 1000)]
    assert all(a > b for a, b in zip(dsrs, dsrs[1:])), dsrs
    assert ev.expected_max_sharpe(1, 0.01) == 0.0


def test_pbo_noise_about_half():
    rng = np.random.default_rng(5)
    vals = [ev.pbo_cscv(pd.DataFrame(rng.normal(0, 0.01, (800, 30))), 16)["pbo"] for _ in range(6)]
    assert 0.3 < np.mean(vals) < 0.7, vals
    # one genuinely better strategy -> low PBO
    x = rng.normal(0, 0.01, (800, 30))
    x[:, 0] += 0.004
    assert ev.pbo_cscv(pd.DataFrame(x), 16)["pbo"] < 0.1


def test_bootstrap_shapes():
    rng = np.random.default_rng(0)
    idx = ev.stationary_bootstrap_indices(100, 50, 10, rng)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100
    out = ev.stationary_bootstrap(np.arange(100.0), np.mean, n_boot=300, block=5)
    assert abs(out.mean() - 49.5) < 3


def test_evaluate_synthetic():
    equity, rf = _synthetic()
    t0 = time.time()
    res = ev.evaluate_models(equity, "BENCH", rf, trials={"noise0": {"n_trials": 50, "sharpe_var": 0.001}})
    json.dumps(res)  # JSON-serializable
    b = res["models"]["BENCH"]
    assert abs(b["beta"] - 1) < 1e-9 and abs(b["alpha_ann"]) < 1e-9
    assert abs(res["models"]["levered"]["beta"] - 2) < 1e-6
    assert res["verdicts"]["BENCH"]["grade"] == "Benchmark"
    assert res["windows"]["252"]["BENCH"]["beat_pct"] == 50.0
    assert res["models"]["noise0"]["dsr"] <= res["models"]["noise0"]["psr"] + 1e-12
    for v in res["verdicts"].values():
        assert v["grade"] in ev.GRADE_ORDER and 0 <= v["score"] <= 100 and v["reasons"]
    assert {m["key"] for m in res["methods"]} >= {"sharpe", "dsr", "pbo"}
    print(f"synthetic evaluate_models: {time.time() - t0:.1f}s")


def real_run(end=None, n_models_target=20):
    """Run existing models on snapshotted data and evaluate them with VOO (timing check)."""
    from papertrader import train_data as td
    from papertrader.backtest import run_backtest
    from papertrader.legends import ALL_LEGENDS
    from papertrader.multi_options import ALL_MULTI, run_multi_backtest
    from papertrader.strategies import ALL_STRATEGIES, Momentum, SMACrossover

    prices, market, bench = td.load_all(end)
    start, cash = pd.Timestamp(td.TRAIN_START), 10_000
    curves, trades = {}, {}
    strats = ALL_STRATEGIES() + ALL_LEGENDS() + [SMACrossover(20, 100), Momentum(63, 2), Momentum(252, 5)]
    for s in strats:
        eqs, broker = run_backtest(s, prices, cash, start)
        curves[s.name], trades[s.name] = eqs, len(broker.trades)
    for s in ALL_MULTI():
        eqs, acct = run_multi_backtest(s, market, cash, start)
        curves[s.name] = eqs
    df = pd.DataFrame(curves)
    voo = bench.reindex(df.index, method="ffill")
    df["VOO"] = cash * voo / voo.iloc[0]
    # pad to ~20 columns with lightly perturbed copies to time a 20-model run
    rng = np.random.default_rng(0)
    base = list(df.columns[:-1])
    while df.shape[1] < n_models_target:
        src = base[df.shape[1] % len(base)]
        r = df[src].pct_change().fillna(0) + rng.normal(0, 0.001, len(df))
        df[f"{src} (jitter {df.shape[1]})"] = cash * (1 + r).cumprod()
    t0 = time.time()
    res = ev.evaluate_models(df, "VOO", td.risk_free(prices), n_trades=trades)
    return res, time.time() - t0, df.shape


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    res, secs, shape = real_run(end="2023-12-31")
    print(f"real TRAIN run: {shape[1]} models x {shape[0]} days in {secs:.1f}s; pbo={res['pbo']}")
    for n, v in sorted(res["verdicts"].items(), key=lambda kv: kv[1]["rank"])[:8]:
        print(f"  {v['rank']:>2} {n:<34} {v['grade']:<12} score={v['score']}")
    res, secs, shape = real_run(end=None)
    print(f"real full-data run (timing only): {shape[1]} models x {shape[0]} days in {secs:.1f}s")
