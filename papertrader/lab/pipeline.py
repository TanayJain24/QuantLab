"""The lab pipeline: TRAIN search -> robustness gates -> one VALIDATION look -> freeze -> sealed TEST -> FORWARD.

Each stage only receives data up to its own end date (data.load(end) cuts the snapshot), so a stage
cannot see later prices even by accident. Every backtest is written to the ledger.
"""
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from .. import multi_options
from ..evaluate import deflated_sharpe, evaluate_models
from ..multi_options import run_multi_backtest
from ..options import run_options_backtest
from . import data, engine, ledger
from .config import CASH, FREEZE_DATE, GATES, SLIPPAGE_BPS, STATE, TEST_START, TRAIN, VALIDATION
from .families import all_families, load as load_family

TRAIN_YEARS = list(range(int(TRAIN[0][:4]), int(TRAIN[1][:4]) + 1))
_SNAP = {}


# ------------------------------------------------------------------ running one model
def run_model(fam, params, snap, start, end, cost_mult=1.0, delay=0, exclude=()) -> engine.Result:
    if fam.ENGINE == "etf":
        return engine.run(fam.build(dict(params)), snap, start, end, slippage_bps=SLIPPAGE_BPS * cost_mult,
                          delay=delay, exclude=exclude)
    if fam.ENGINE == "fly":
        v = fam.build(dict(params))
        if cost_mult != 1.0:
            v = fam.with_cost(v, cost_mult)
        eq, acct = run_options_backtest(v, snap["spy_vix"].loc[:end], CASH, pd.Timestamp(start))
        return engine.Result(eq.rename(v.name), acct.trades, {})
    if fam.ENGINE == "calls":
        strat = fam.build(dict(params))
        multi_options.COST_MULT = cost_mult
        try:
            eq, acct = run_multi_backtest(strat, snap["market"].loc[:end], CASH, pd.Timestamp(start))
        finally:
            multi_options.COST_MULT = 1.0
        return engine.Result(eq.rename(strat.name), acct.trades, {})
    raise ValueError(fam.ENGINE)


def bench_curve(snap, dates) -> pd.Series:
    b = snap["bench"].reindex(dates, method="ffill")
    return (b / b.iloc[0] * CASH).rename("VOO")


def yearly_sharpes(eq: pd.Series, rf: pd.Series) -> dict:
    return {str(y): data.sharpe(g, rf) for y, g in eq.groupby(eq.index.year) if len(g) > 50}


def summarize(eq, rf, n_fills) -> dict:
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    return {"sharpe": data.sharpe(eq, rf), "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1),
            "max_dd": float((eq / eq.cummax() - 1).min()), "fills": int(n_fills), "fills_per_year": n_fills / yrs,
            "yearly_sharpe": yearly_sharpes(eq, rf), "yearly_return": data.annual_returns(eq)}


# ------------------------------------------------------------------ worker processes (train data only)
def _init_train():
    _SNAP["train"] = data.load(TRAIN[1])


def _train_job(job):
    key, params, kind, arg = job
    fam = load_family(key)
    snap = _SNAP["train"]
    rf = data.risk_free(snap["prices"])
    if kind == "base":
        r = run_model(fam, params, snap, TRAIN[0], TRAIN[1])
    elif kind == "cost":
        r = run_model(fam, params, snap, TRAIN[0], TRAIN[1], cost_mult=arg)
    elif kind == "delay":
        r = run_model(fam, params, snap, TRAIN[0], TRAIN[1], delay=arg)
    elif kind == "exclude":
        r = run_model(fam, params, snap, TRAIN[0], TRAIN[1], exclude=tuple(arg))
    else:
        raise ValueError(kind)
    s = summarize(r.equity, rf, r.n_fills)
    s["pnl_by_asset"] = r.pnl_by_asset
    s["daily_sharpe"] = s["sharpe"] / math.sqrt(252)
    return s


# ------------------------------------------------------------------ fitness (TRAIN only)
def fitness(s: dict, bench: dict) -> float:
    ex = [s["yearly_sharpe"][y] - bench["yearly_sharpe"][y] for y in bench["yearly_sharpe"] if y in s["yearly_sharpe"]]
    if s["fills"] < 6 or len(ex) < 5:
        return -5.0
    core = float(np.mean(ex) - 0.5 * np.std(ex))
    dd_pen = 2 * max(0.0, abs(s["max_dd"]) - abs(bench["max_dd"]))
    turn_pen = 0.1 if s["fills_per_year"] > 150 else 0.0
    return core - dd_pen - turn_pen


# ------------------------------------------------------------------ search space helpers
def key_of(p):
    return json.dumps(p, sort_keys=True)


def neighbours(space, p):
    out = []
    for k, vals in space.items():
        i = vals.index(p[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                out.append({**p, k: vals[j]})
    return out


def mutate(space, p, rng):
    q = dict(p)
    for k in rng.sample(list(space), k=min(len(space), rng.choice([1, 1, 2]))):
        vals = space[k]
        i = vals.index(q[k]) + rng.choice([-1, 1])
        q[k] = vals[max(0, min(len(vals) - 1, i))]
    return q


def crossover(space, a, b, rng):
    return {k: (a if rng.random() < 0.5 else b)[k] for k in space}


# ------------------------------------------------------------------ stage 1: TRAIN search + gates
def search_family(fam, pool, generations=4, pop=12, elites=3, log=print) -> dict:
    reg = ledger.current_registration(fam)
    rng = random.Random(f"lab-{reg['id']}")
    snap = data.load(TRAIN[1])
    rf = data.risk_free(snap["prices"])
    bench_eq = bench_curve(snap, snap["prices"]["Close"].loc[TRAIN[0]:].index)
    bench = summarize(bench_eq, rf, 1)
    trials: dict[str, dict] = {}

    def evaluate(batch, gen):
        batch = [p for p in batch if key_of(p) not in trials]
        uniq = list({key_of(p): p for p in batch}.values())
        for p, s in zip(uniq, pool.map(_train_job, [(fam.KEY, p, "base", None) for p in uniq])):
            f = fitness(s, bench)
            trials[key_of(p)] = {"params": p, "gen": gen, "stats": s, "fitness": f, "name": fam.name_for(p)}
            ledger.log("trial", reg["id"], p, split="train", fitness=round(f, 4), sharpe=round(s["sharpe"], 4))

    def smooth():
        for t in trials.values():
            nb = [trials[key_of(q)]["fitness"] for q in neighbours(fam.SPACE, t["params"]) if key_of(q) in trials]
            t["n_nbrs"], t["nbr_mean"] = len(nb), (float(np.mean(nb)) if nb else None)
            t["smoothed"] = 0.5 * t["fitness"] + 0.5 * t["nbr_mean"] if len(nb) >= 2 else t["fitness"] - 0.25

    def ranked():
        return sorted(trials.values(), key=lambda t: (-t["smoothed"], t["name"]))

    gen0 = [dict(fam.SEED)] + [mutate(fam.SPACE, mutate(fam.SPACE, fam.SEED, rng), rng) for _ in range(pop * 3)]
    evaluate(list({key_of(p): p for p in gen0}.values())[:pop], 0)
    smooth()
    history = [{"gen": 0, "best": ranked()[0]["name"], "best_smoothed": ranked()[0]["smoothed"]}]
    for gen in range(1, generations):
        el = ranked()[:elites]
        kids = []
        for _ in range(pop * 4):
            if len(kids) >= pop:
                break
            if rng.random() < 0.7:
                kid = mutate(fam.SPACE, rng.choice(el)["params"], rng)
            else:
                a, b = rng.sample(el, 2) if len(el) > 1 else (el[0], el[0])
                kid = crossover(fam.SPACE, a["params"], b["params"], rng)
            if key_of(kid) not in trials and kid not in kids:
                kids.append(kid)
        evaluate(kids, gen)
        smooth()
        history.append({"gen": gen, "best": ranked()[0]["name"], "best_smoothed": ranked()[0]["smoothed"]})
    # plateau check: measure every neighbour of the current leaders
    fill = [q for t in ranked()[:elites] for q in neighbours(fam.SPACE, t["params"])]
    evaluate(fill, generations)
    smooth()
    history.append({"gen": generations, "best": ranked()[0]["name"], "best_smoothed": ranked()[0]["smoothed"],
                    "kind": "neighbour fill"})
    best = next((t for t in ranked() if t["n_nbrs"] >= min(4, len(neighbours(fam.SPACE, t["params"])))), ranked()[0])
    log(f"  {fam.NAME}: {len(trials)} trials, finalist {best['name']} (train fitness {best['fitness']:+.2f}, "
        f"smoothed {best['smoothed']:+.2f})")
    gates = run_gates(fam, best, bench, pool)
    sharpes = [t["stats"]["sharpe"] for t in trials.values() if t["fitness"] > -5]
    return {"registration": reg, "bench_train": {k: bench[k] for k in ("sharpe", "cagr", "max_dd")},
            "history": history, "n_trials": len(trials), "train_sharpe_var": float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0,
            "trials": [{"name": t["name"], "gen": t["gen"], "fitness": t["fitness"], "smoothed": t["smoothed"],
                        "sharpe": t["stats"]["sharpe"]} for t in trials.values()],
            "finalist": {"name": best["name"], "params": best["params"], "fitness": best["fitness"],
                         "smoothed": best["smoothed"], "nbr_mean": best["nbr_mean"], "train": {
                             k: best["stats"][k] for k in ("sharpe", "cagr", "max_dd", "fills_per_year", "yearly_return")}},
            "gates": gates}


def run_gates(fam, best, bench, pool) -> dict:
    """Robustness checks on TRAIN data. Each returns pass / fail / n.a. with the measured value."""
    p, s = best["params"], best["stats"]
    b_sh = bench["sharpe"]
    out = {"beats_benchmark": {"pass": s["sharpe"] > b_sh, "value": f"Sharpe {s['sharpe']:.2f} vs VOO {b_sh:.2f}"}}
    yrs = [y for y in bench["yearly_return"] if y in s["yearly_return"]]
    ahead = sum(s["yearly_return"][y] > bench["yearly_return"][y] for y in yrs) / max(1, len(yrs))
    out["years_ahead"] = {"pass": ahead >= GATES["years_ahead_share"], "value": f"ahead in {ahead:.0%} of years"}
    nb = best["nbr_mean"]
    out["plateau"] = {"pass": nb is not None and (best["fitness"] <= 0 or nb >= GATES["plateau_frac"] * best["fitness"]),
                      "value": f"neighbours {nb:+.2f} vs own {best['fitness']:+.2f}" if nb is not None else "n/a"}
    jobs = [(fam.KEY, p, "cost", GATES["cost_multiplier"])]
    if fam.ENGINE == "etf":
        jobs.append((fam.KEY, p, "delay", GATES["delay_days"]))
    strat = fam.build(dict(p)) if fam.ENGINE == "etf" else None
    universe = [t for t in getattr(strat, "universe", [])]
    many = len(universe) >= 4
    if fam.ENGINE == "etf" and many:
        jobs += [(fam.KEY, p, "exclude", [t]) for t in universe]
        if fam.CROSS_SECTIONAL:
            rng = random.Random(f"subsets-{fam.KEY}")
            k = max(2, int(round(0.3 * len(universe))))
            jobs += [(fam.KEY, p, "exclude", sorted(rng.sample(universe, k))) for _ in range(20)]
    res = list(pool.map(_train_job, jobs))
    it = iter(res)
    c = next(it)
    out["triple_costs"] = {"pass": c["sharpe"] > b_sh, "value": f"Sharpe {c['sharpe']:.2f} at {GATES['cost_multiplier']:.0f}x costs"}
    if fam.ENGINE == "etf":
        d = next(it)
        out["late_fills"] = {"pass": d["sharpe"] > b_sh, "value": f"Sharpe {d['sharpe']:.2f} filling {GATES['delay_days']} day late"}
    else:
        out["late_fills"] = {"pass": None, "value": "n/a (options fill at the signal close)"}
    if fam.ENGINE == "etf" and many:
        loo = [next(it)["sharpe"] for _ in universe]
        worst = min(loo)
        out["leave_one_out"] = {"pass": worst >= GATES["loo_sharpe_frac"] * s["sharpe"],
                                "value": f"worst Sharpe without one fund {worst:.2f} ({universe[loo.index(worst)]} removed)"}
        pnl = s["pnl_by_asset"]
        total = sum(pnl.values())
        top_t = max(pnl, key=pnl.get) if pnl else None
        share = pnl[top_t] / total if total > 0 and top_t else 1.0
        out["no_single_winner"] = {"pass": share <= GATES["max_pnl_share"], "value": f"{top_t} = {share:.0%} of profit"}
        if fam.CROSS_SECTIONAL:
            subs = [next(it)["sharpe"] for _ in range(20)]
            beat = float(np.mean([x > b_sh for x in subs]))
            out["random_universes"] = {"pass": beat >= GATES["subset_beat_share"],
                                       "value": f"beat VOO's Sharpe in {beat:.0%} of 20 random 70% universes"}
        else:
            out["random_universes"] = {"pass": None, "value": "n/a (not a stock-picking model)"}
    else:
        for g in ("leave_one_out", "no_single_winner", "random_universes"):
            out[g] = {"pass": None, "value": "n/a (fewer than 4 assets)"}
    for g in out.values():  # plain bools: a numpy False must never read as a pass
        if g["pass"] is not None:
            g["pass"] = bool(g["pass"])
    return out


# ------------------------------------------------------------------ stage 2: one VALIDATION look
def validate(fam, fam_result) -> dict:
    p = fam_result["finalist"]["params"]
    reg = fam_result["registration"]
    snap = data.load(VALIDATION[1])
    rf = data.risk_free(snap["prices"])
    r = run_model(fam, p, snap, VALIDATION[0], VALIDATION[1])
    b = bench_curve(snap, r.equity.index)
    ev = evaluate_models(pd.DataFrame({"model": r.equity, "VOO": b}), "VOO", rf, seed=7, n_windows=500, n_boot=2000)
    m, bm = ev["models"]["model"], ev["models"]["VOO"]
    # Deflated Sharpe over train + validation, counting every trial in the project
    full = run_model(fam, p, snap, TRAIN[0], VALIDATION[1])
    ret = full.equity.pct_change().dropna()
    ex = ret - rf.reindex(ret.index).ffill().shift(1).fillna(0) / 252
    sr = float(ex.mean() / ret.std()) if ret.std() > 0 else 0.0
    n_global = ledger.global_trials()
    dsr = deflated_sharpe(sr, len(ex), n_global, fam_result["train_sharpe_var"] / 252, float(ex.skew()), float(ex.kurt() + 3))
    checks = {
        "beats_voo_sharpe": bool(m["sharpe"] > bm["sharpe"]),
        "bootstrap_p": (m["boot_p_sharpe_beats_bench"] or 0) >= GATES["val_boot_p"],
        "drawdown": abs(m["max_dd"]) <= GATES["val_max_dd_mult"] * abs(bm["max_dd"]),
        "deflated_sharpe": bool(dsr >= GATES["dsr_min"]),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    ledger.log("validation", reg["id"], p, sharpe=round(m["sharpe"], 4), voo_sharpe=round(bm["sharpe"], 4),
               dsr=round(dsr, 4), passed=all(checks.values()))
    return {"sharpe": m["sharpe"], "voo_sharpe": bm["sharpe"], "cagr": m["cagr"], "voo_cagr": bm["cagr"],
            "max_dd": m["max_dd"], "voo_max_dd": bm["max_dd"], "boot_p": m["boot_p_sharpe_beats_bench"],
            "dsr": dsr, "dsr_trials": n_global, "checks": checks, "passed": all(checks.values())}


# ------------------------------------------------------------------ the whole research run
def research(keys=None, workers=None, log=print) -> dict:
    data.load()  # make sure the snapshot exists before workers start
    fams = all_families(keys)
    for fam in fams:
        ledger.register(fam, fam.HYPOTHESIS)
    report = {"families": {}}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_train) as pool:
        for fam in fams:
            log(f"TRAIN search: {fam.NAME}")
            report["families"][fam.KEY] = search_family(fam, pool, log=log)
    for fam in fams:
        fr = report["families"][fam.KEY]
        train_ok = all(g["pass"] is None or bool(g["pass"]) for g in fr["gates"].values())
        fr["train_gates_passed"] = train_ok
        if not train_ok:
            fr["validation"], fr["promoted"] = None, False
            log(f"  {fam.NAME}: failed train gates -> not validated")
            continue
        fr["validation"] = validate(fam, fr)
        fr["promoted"] = fr["validation"]["passed"]
        log(f"  {fam.NAME}: validation Sharpe {fr['validation']['sharpe']:.2f} vs VOO {fr['validation']['voo_sharpe']:.2f}, "
            f"DSR {fr['validation']['dsr']:.2f} -> {'PROMOTED' if fr['promoted'] else 'not promoted'}")
        if fr["promoted"]:
            mid = f"{fr['registration']['id']}__{fam.name_for(fr['finalist']['params'])}".replace("/", "-").replace(" ", "_")
            fr["frozen_id"] = mid
            if not (ledger.FROZEN / f"{mid}.json").exists():
                ledger.freeze(mid, {"experiment": fr["registration"]["id"], "family": fam.KEY,
                                    "params": fr["finalist"]["params"], "name": fam.name_for(fr["finalist"]["params"]),
                                    "module_sha256": fr["registration"]["module_sha256"], "data_through": FREEZE_DATE,
                                    "validation": fr["validation"], "gates": fr["gates"]})
    report["global_trials"] = ledger.global_trials()
    STATE.mkdir(exist_ok=True)
    (STATE / "research.json").write_text(json.dumps(report, indent=1, default=str))
    return report


# ------------------------------------------------------------------ stage 3: sealed TEST (frozen models only)
def test_frozen(log=print) -> dict:
    snap = data.load(FREEZE_DATE)
    rf = data.risk_free(snap["prices"])
    out = {}
    for rec in ledger.frozen_models():
        fam = load_family(rec["family"])
        ledger.check_frozen(rec, fam)
        r = run_model(fam, rec["params"], snap, TEST_START, FREEZE_DATE)
        b = bench_curve(snap, r.equity.index)
        ev = evaluate_models(pd.DataFrame({"model": r.equity, "VOO": b}), "VOO", rf, seed=7)
        m, bm = ev["models"]["model"], ev["models"]["VOO"]
        hist = run_model(fam, rec["params"], snap, TRAIN[0], FREEZE_DATE)
        hb = bench_curve(snap, hist.equity.index)
        ledger.log("test", rec["experiment"], rec["params"], model=rec["id"], sharpe=round(m["sharpe"], 4),
                   voo_sharpe=round(bm["sharpe"], 4))
        verdict = ("HELD UP" if m["sharpe"] > bm["sharpe"] and (m["boot_p_sharpe_beats_bench"] or 0) >= 0.5
                   else "DID NOT HOLD UP")
        out[rec["id"]] = {"name": rec["name"], "family": rec["family"], "sharpe": m["sharpe"], "voo_sharpe": bm["sharpe"],
                          "cagr": m["cagr"], "voo_cagr": bm["cagr"], "max_dd": m["max_dd"], "voo_max_dd": bm["max_dd"],
                          "boot_p": m["boot_p_sharpe_beats_bench"], "verdict": verdict,
                          "history": {"dates": [str(d.date()) for d in hist.equity.index[::5]],
                                      "model": [round(float(x), 0) for x in hist.equity.values[::5]],
                                      "voo": [round(float(x), 0) for x in hb.values[::5]]}}
        log(f"  TEST {rec['name']}: Sharpe {m['sharpe']:.2f} vs VOO {bm['sharpe']:.2f} -> {verdict}")
    (STATE / "test.json").write_text(json.dumps(out, indent=1, default=str))
    return out


# ------------------------------------------------------------------ stage 4: FORWARD paper trading
def forward(refresh=True, log=print) -> dict:
    snap = data.refresh() if refresh else data.load()
    rf = data.risk_free(snap["prices"])
    dates = snap["prices"]["Close"].loc[FREEZE_DATE:].index
    out = {"asof": snap["asof"], "freeze_date": FREEZE_DATE, "models": {}}
    if len(dates) < 2:
        out["note"] = "No trading days after the freeze date yet."
    for rec in ledger.frozen_models():
        fam = load_family(rec["family"])
        ledger.check_frozen(rec, fam)
        if len(dates) < 2:
            out["models"][rec["id"]] = {"name": rec["name"], "dates": [], "model": [], "voo": []}
            continue
        r = run_model(fam, rec["params"], snap, dates[1], None)
        b = bench_curve(snap, r.equity.index)
        out["models"][rec["id"]] = {"name": rec["name"], "dates": [str(d.date()) for d in r.equity.index],
                                    "model": [round(float(x), 2) for x in r.equity.values],
                                    "voo": [round(float(x), 2) for x in b.values],
                                    "return": float(r.equity.iloc[-1] / CASH - 1), "voo_return": float(b.iloc[-1] / CASH - 1)}
        ledger.log("forward", rec["experiment"], rec["params"], model=rec["id"], asof=snap["asof"],
                   ret=round(out["models"][rec["id"]]["return"], 5))
        log(f"  FORWARD {rec['name']}: {out['models'][rec['id']]['return']:+.2%} vs VOO "
            f"{out['models'][rec['id']]['voo_return']:+.2%} since {FREEZE_DATE}")
    (STATE / "forward.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def report() -> dict:
    """Everything the dashboard shows about the lab."""
    def read(name):
        p = STATE / name
        return json.loads(p.read_text()) if p.exists() else None
    research_ = read("research.json")
    if research_:
        for fr in research_["families"].values():
            fr["trials"] = fr["trials"][:400]
    val_looks = {}
    for e in ledger.entries("validation"):
        val_looks[e["experiment"]] = val_looks.get(e["experiment"], 0) + 1
    return {"config": {"train": TRAIN, "validation": VALIDATION, "test_start": TEST_START, "freeze_date": FREEZE_DATE,
                       "gates": GATES, "cash": CASH},
            "research": research_, "test": read("test.json"), "forward": read("forward.json"),
            "integrity": {"global_trials": ledger.global_trials(), "test_looks": ledger.test_looks(),
                          "validation_looks": val_looks, "frozen": [r["id"] for r in ledger.frozen_models()],
                          "registrations": len(list(ledger.REGISTRY.glob("*.json"))) if ledger.REGISTRY.exists() else 0}}
