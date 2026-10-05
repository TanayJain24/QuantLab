"""Deterministic multi-generation evolution over the pre-registered variant families.

Protocol (see research/anti_overfitting.md):
  * Generation and SELECTION use TRAIN data only (train_data.load_train(), ends 2023-12-31).
  * Gen 0 = SEED + single-parameter +/-1 / +/-2 step mutations of SEED.
  * Gens 1.. = one-step mutations (1-2 params) of the elites + uniform crossover between elites.
    Duplicates are never re-run; every evaluated combo is a counted trial.
  * Fitness (train only): per-year (2020..2023) annualised excess-over-T-bill Sharpe from ONE
    continuous backtest, core = mean - 0.5*std, minus VOO's core (so >0 = beats VOO robustly),
    minus a drawdown penalty 2*max(0, |MaxDD| - 25%), minus 0.1 if > 100 fills/year;
    fewer than 10 fills -> sentinel (TOO_FEW).
  * Smoothing (plateau preference): 0.5*raw + 0.5*mean(raw of evaluated one-step neighbours)
    if >= 2 neighbours are evaluated, else raw - 0.25; capped at raw. Ties -> closer to SEED.
  * Elites must differ pairwise by >= 2 grid steps.
  * After the last generation, missing one-step neighbours of the top candidates are evaluated
    (counted as trials), repeated up to NBR_FILL_ROUNDS times while the leader is unmeasured.
    1 finalist per family = best smoothed train fitness among MEASURED candidates (>= NBR_FILL_TARGET
    evaluated one-step neighbours, or all of them if fewer exist), so a lucky isolated point that
    the fill itself stumbled on cannot win without its own plateau being checked.
  * ONLY THEN full data (load_all()) is loaded: every trial and the finalists are re-run on it and
    their daily equity saved. Nothing computed on full data is used for selection.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import deflated_sharpe, pbo_cscv

from . import train_data
from .backtest import run_backtest
from .multi_options import run_multi_backtest
from .variants import FAMILIES

TOO_FEW = -10.0          # fitness sentinel for < MIN_TRADES fills (JSON-safe stand-in for -inf)
MIN_TRADES = 10
DD_LIMIT, DD_WEIGHT = 0.25, 2.0
TURNOVER_LIMIT, TURNOVER_PEN = 100, 0.1
STD_WEIGHT = 0.5
SMOOTH_MIN_NBRS, SMOOTH_PEN = 2, 0.25
RAW_FLOOR = -3.0         # neighbour raws are floored here before averaging (sentinels would dominate)
NBR_FILL_TOP, NBR_FILL_TARGET = 3, 4
NBR_FILL_ROUNDS = 3     # repeat the fill until the leader's plateau is measured (all counted)
TRAIN_YEARS = [2020, 2021, 2022, 2023]
SLIPPAGE_BPS = 5.0


# ------------------------------------------------------------------ family loading
def load_families(names: list[str] | None = None, log=print):
    """Import the family modules that exist (missing/broken ones are logged and skipped)."""
    out = []
    for n in names or FAMILIES:
        try:
            mod = importlib.import_module(f"papertrader.variants.{n}")
        except ModuleNotFoundError as e:
            log(f"[skip] family module '{n}' not found ({e})")
            continue
        for attr in ("FAMILY", "PARENT", "ENGINE", "SPACE", "SEED", "name_for", "build"):
            if not hasattr(mod, attr):
                raise ValueError(f"variants.{n} is missing {attr}")
        for k, v in mod.SEED.items():
            if v not in mod.SPACE[k]:
                raise ValueError(f"variants.{n}: SEED[{k}]={v!r} not in SPACE")
        out.append((n, mod))
    return out


# ------------------------------------------------------------------ worker side
_DATA = {}


def _init_worker(full: bool):
    prices, market, _ = train_data.load_all() if full else train_data.load_train()
    _DATA.update(prices=prices, market=market)


def _run(job):
    """job = (module_name, params, cash, start) -> (equity Series, n_fills)."""
    mod_name, params, cash, start = job
    mod = importlib.import_module(f"papertrader.variants.{mod_name}")
    strat = mod.build(dict(params))
    return run_strategy(strat, mod.ENGINE, _DATA["prices"], _DATA["market"], cash, start)


def run_strategy(strat, engine, prices, market, cash, start):
    if engine == "stock":
        eq, broker = run_backtest(strat, prices, cash, pd.Timestamp(start), SLIPPAGE_BPS)
        return eq, len(broker.trades)
    if engine == "multi":
        eq, acct = run_multi_backtest(strat, market, cash, pd.Timestamp(start))
        return eq, len(acct.trades)
    raise ValueError(f"unknown engine {engine}")


# ------------------------------------------------------------------ metrics / fitness
def on_dates(eq: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    return eq.reindex(dates).ffill().bfill().rename(eq.name)


def _sharpe(daily: pd.Series, excess: pd.Series) -> float:
    sd = daily.std()
    if not np.isfinite(sd) or sd * np.sqrt(252) <= 0.005 or len(daily) < 20:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(252))


def train_stats(eq: pd.Series, n_fills: int, rf: pd.Series) -> dict:
    daily = eq.pct_change().dropna()
    excess = daily - rf.reindex(daily.index).ffill().fillna(0) / 252
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    per_year = {str(y): _sharpe(daily[daily.index.year == y], excess[excess.index.year == y])
                for y in TRAIN_YEARS}
    dd = float((eq / eq.cummax() - 1).min())
    return {
        "sharpe": _sharpe(daily, excess),
        "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if years > 0 else 0.0,
        "max_dd": dd,
        "trades": int(n_fills),
        "trades_per_year": float(n_fills / years) if years > 0 else 0.0,
        "per_year_sharpe": per_year,
    }


def core_score(per_year: dict) -> float:
    v = np.array(list(per_year.values()), dtype=float)
    return float(v.mean() - STD_WEIGHT * v.std(ddof=0))


def raw_fitness(st: dict, voo_core: float) -> float:
    if st["trades"] < MIN_TRADES:
        return TOO_FEW
    dd_pen = DD_WEIGHT * max(0.0, abs(st["max_dd"]) - DD_LIMIT)
    turn_pen = TURNOVER_PEN if st["trades_per_year"] > TURNOVER_LIMIT else 0.0
    return core_score(st["per_year_sharpe"]) - voo_core - dd_pen - turn_pen


# ------------------------------------------------------------------ grid helpers
def key(p: dict) -> str:
    return json.dumps(p, sort_keys=True)


def idx(space, p):
    return {k: space[k].index(p[k]) for k in space}


def steps(space, a, b) -> int:
    ia, ib = idx(space, a), idx(space, b)
    return sum(abs(ia[k] - ib[k]) for k in space)


def neighbours(space, p):
    out = []
    for k, vals in space.items():
        i = vals.index(p[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                out.append({**p, k: vals[j]})
    return out


def mutate(space, p, rng, n_params, max_step=1):
    q = dict(p)
    movable = [k for k in space if len(space[k]) > 1]
    for k in rng.sample(movable, min(n_params, len(movable))):
        vals, i = space[k], space[k].index(q[k])
        opts = [i + d for d in range(-max_step, max_step + 1) if d and 0 <= i + d < len(vals)]
        q[k] = vals[rng.choice(opts)]
    return q


def crossover(space, a, b, rng):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in space}


# ------------------------------------------------------------------ the engine
class FamilyRun:
    def __init__(self, mod_name, mod, seed):
        self.mod_name, self.mod = mod_name, mod
        self.space = {k: list(v) for k, v in mod.SPACE.items()}
        self.seed_params = {k: mod.SEED[k] for k in self.space}
        self.rng = random.Random(f"{seed}-{mod.FAMILY}")   # str seeding is deterministic
        self.trials: list[dict] = []
        self.by_key: dict[str, dict] = {}
        self.elites: list[dict] = []
        self.generations: list[dict] = []
        self.train_eq: dict[str, pd.Series] = {}   # TRAIN-phase equity per trial id (load_train() only)

    def add(self, params, gen, parents):
        t = {"id": f"{self.mod_name}-{len(self.trials):03d}", "gen": gen, "name": self.mod.name_for(params),
             "params": params, "parents": parents}
        self.trials.append(t)
        self.by_key[key(params)] = t
        return t

    def fresh(self, params):
        return key(params) not in self.by_key

    def smooth(self):
        for t in self.trials:
            if "fitness" not in t:
                continue
            nb = [self.by_key[key(q)] for q in neighbours(self.space, t["params"])
                  if key(q) in self.by_key and "fitness" in self.by_key[key(q)]]
            raw = t["fitness"]
            t["n_neighbours"] = len(nb)
            if raw == TOO_FEW:
                t["smoothed"] = TOO_FEW
                t["neighbour_mean"] = None
            elif len(nb) >= SMOOTH_MIN_NBRS:
                m = float(np.mean([max(n["fitness"], RAW_FLOOR) for n in nb]))
                t["neighbour_mean"] = m
                t["smoothed"] = min(raw, 0.5 * raw + 0.5 * m)
            else:
                t["neighbour_mean"] = None
                t["smoothed"] = raw - SMOOTH_PEN

    def ranked(self):
        done = [t for t in self.trials if "smoothed" in t]
        return sorted(done, key=lambda t: (-t["smoothed"], steps(self.space, t["params"], self.seed_params), t["id"]))

    def pick_elites(self, n):
        el = []
        for t in self.ranked():
            if all(steps(self.space, t["params"], e["params"]) >= 2 for e in el):
                el.append(t)
            if len(el) == n:
                break
        self.elites = el
        return el

    def measured(self, t) -> bool:
        need = min(NBR_FILL_TARGET, len(neighbours(self.space, t["params"])))
        return (t.get("n_neighbours") or 0) >= need

    def finalist(self):
        ranked = self.ranked()
        for t in ranked:
            if t["smoothed"] != TOO_FEW and self.measured(t):
                return t
        return ranked[0]

    def propose_gen0(self, pop):
        out = [self.add(dict(self.seed_params), 0, [])]
        moves = []
        for k, vals in self.space.items():
            i = vals.index(self.seed_params[k])
            for d in (-1, 1, -2, 2):
                if 0 <= i + d < len(vals):
                    moves.append((abs(d), {**self.seed_params, k: vals[i + d]}))
        self.rng.shuffle(moves)
        moves.sort(key=lambda m: m[0])           # prefer +/-1 steps, then +/-2
        for _, p in moves:
            if len(out) >= pop:
                break
            if self.fresh(p):
                out.append(self.add(p, 0, [self.trials[0]["id"]]))
        return out

    def propose(self, gen, n_new):
        out, tries = [], 0
        n_cross = n_new // 3 if len(self.elites) >= 2 else 0
        while len(out) < n_new and tries < 2000:
            tries += 1
            if len(out) < n_cross and tries < 300:
                a, b = self.rng.sample(self.elites, 2)
                p = crossover(self.space, a["params"], b["params"], self.rng)
                parents = [a["id"], b["id"]]
                if not self.fresh(p):  # close elites give few distinct crosses: nudge one param a step
                    p = mutate(self.space, p, self.rng, 1)
            else:
                a = self.rng.choice(self.elites)
                p = mutate(self.space, a["params"], self.rng, self.rng.choice([1, 1, 2]))
                parents = [a["id"]]
            if self.fresh(p):
                out.append(self.add(p, gen, parents))
        return out

    def propose_neighbour_fill(self, gen):
        out = []
        for t in self.pick_elites(NBR_FILL_TOP):
            if t["smoothed"] == TOO_FEW:
                continue
            nbrs = neighbours(self.space, t["params"])
            have = sum(1 for q in nbrs if not self.fresh(q))
            missing = [q for q in nbrs if self.fresh(q)]
            self.rng.shuffle(missing)
            for q in missing[:max(0, NBR_FILL_TARGET - have)]:
                out.append(self.add(q, gen, [t["id"]]))
        return out


def _evaluate(pool, runs_and_trials, cash, start, rf, voo_core):
    jobs = [(fr.mod_name, t["params"], cash, start) for fr, t in runs_and_trials]
    for (fr, t), (eq, n) in zip(runs_and_trials, pool.map(_run, jobs, chunksize=1)):
        fr.train_eq[t["id"]] = eq
        st = train_stats(eq, n, rf)
        st["excess_sharpe"] = st["sharpe"] - _evaluate.voo_sharpe
        t["train"] = st
        t["fitness"] = raw_fitness(st, voo_core)


def evolve(generations=4, pop=12, elites=4, seed=7, cash=50_000, workers=None, families=None,
           out_dir: Path = Path("results/evolution"), log=print) -> dict:
    t0 = time.time()
    # Backtests iterate sets of tickers, so results depend on the string hash seed. Worker processes are
    # spawned fresh and read this at startup, so pinning it here makes API callers deterministic too.
    os.environ["PYTHONHASHSEED"] = "0"
    start = train_data.TRAIN_START
    fams = load_families(families, log)
    if not fams:
        raise SystemExit("no variant families available")

    # ---------------- TRAIN ONLY ----------------
    prices, market, bench = train_data.load_train()
    rf = train_data.risk_free(prices)
    dates = prices["Close"].loc[start:].index
    s = bench.reindex(dates, method="ffill")
    voo_eq = (s / s.iloc[0] * cash).rename("VOO")
    voo = train_stats(voo_eq, MIN_TRADES, rf)
    voo_core = core_score(voo["per_year_sharpe"])
    _evaluate.voo_sharpe = voo["sharpe"]
    log(f"VOO train: Sharpe {voo['sharpe']:.3f}, core(mean-0.5sd of yearly) {voo_core:.3f}")

    runs = [FamilyRun(n, m, seed) for n, m in fams]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(False,)) as pool:
        for gen in range(generations):
            batch = []
            for fr in runs:
                new = fr.propose_gen0(pop) if gen == 0 else fr.propose(gen, pop)
                if len(new) < pop:
                    log(f"[note] {fr.mod.FAMILY} gen {gen}: only {len(new)} new combos (space exhausted)")
                batch += [(fr, t) for t in new]
            _evaluate(pool, batch, cash, start, rf, voo_core)
            for fr in runs:
                fr.smooth()
                el = fr.pick_elites(elites)
                best = el[0]
                fr.generations.append({"gen": gen, "best_name": best["name"], "best_params": best["params"],
                                       "best_fitness": round(best["smoothed"], 4),
                                       "best_raw": round(best["fitness"], 4),
                                       "n_new": sum(1 for f, _ in batch if f is fr)})
                log(f"gen {gen} {fr.mod.FAMILY:<10} best smoothed {best['smoothed']:+.3f} "
                    f"(raw {best['fitness']:+.3f}) {best['name']}  [{len(fr.trials)} trials]")
        # neighbour fill so the finalist's plateau is actually measured (counted as trials). Repeated
        # while a family's leader still has too few evaluated neighbours (new fill points can lead).
        n_fill = {fr.mod_name: 0 for fr in runs}
        rounds = 0
        for r in range(NBR_FILL_ROUNDS):
            batch = []
            for fr in runs:
                if r and fr.measured(fr.ranked()[0]):
                    continue
                batch += [(fr, t) for t in fr.propose_neighbour_fill(generations)]
            if not batch:
                break
            rounds += 1
            _evaluate(pool, batch, cash, start, rf, voo_core)
            for fr in runs:
                fr.smooth()
                n_fill[fr.mod_name] += sum(1 for f, _ in batch if f is fr)
        for fr in runs:
            best = fr.finalist()
            fr.generations.append({"gen": generations, "best_name": best["name"], "best_params": best["params"],
                                   "best_fitness": round(best["smoothed"], 4), "best_raw": round(best["fitness"], 4),
                                   "n_new": n_fill[fr.mod_name], "fill_rounds": rounds, "kind": "neighbour_fill",
                                   "leader_unmeasured": fr.ranked()[0]["id"] != best["id"]})
    t_train = time.time() - t0

    # ---------------- selection is FROZEN here ----------------
    finalists = {}
    for fr in runs:
        best = fr.finalist()
        seed_t = fr.by_key[key(fr.seed_params)]
        strat = fr.mod.build(dict(best["params"]))
        nm = best.get("neighbour_mean")
        finalists[fr.mod.FAMILY] = {
            "id": best["id"], "name": strat.name, "params": best["params"],
            "description": strat.description, "rules": list(strat.rules), "engine": fr.mod.ENGINE,
            "train": best["train"], "fitness": best["fitness"], "smoothed": best["smoothed"],
            "seed_smoothed": seed_t["smoothed"],
            "gate": {  # research step 4 checks that need only TRAIN numbers (PBO/DSR are computed downstream)
                "beats_seed_by": round(best["smoothed"] - seed_t["smoothed"], 4),
                "beats_seed_by_0_15": best["smoothed"] - seed_t["smoothed"] >= 0.15,
                "neighbour_mean_ge_0_7_raw": nm is not None and (best["fitness"] <= 0 or nm >= 0.7 * best["fitness"]),
                "is_seed": best["id"] == seed_t["id"],
                "n_neighbours": best.get("n_neighbours"),
            },
        }
    _promotion_gate(runs, finalists, prices, rf, start)
    log(f"Selection frozen after {t_train:.0f}s of TRAIN-only work. Loading full data for reporting runs.")

    # ---------------- FULL DATA (reporting only, never fed back) ----------------
    out_dir.mkdir(parents=True, exist_ok=True)
    fprices, _, _ = train_data.load_all()
    fdates = fprices["Close"].loc[start:].index
    all_pairs = [(fr, t) for fr in runs for t in fr.trials]
    summary = _summary(runs, finalists, generations, pop, elites, seed, cash, workers, voo, voo_core)
    fin = [(f["module"], f["finalist"]["params"], cash, start) for f in summary["families"].values()]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(True,)) as pool:
        res = list(pool.map(_run, [(fr.mod_name, t["params"], cash, start) for fr, t in all_pairs], chunksize=1))
        fin_res = list(pool.map(_run, fin, chunksize=1))
    cols = {(fr.mod.FAMILY, t["id"]): on_dates(eq, fdates).values for (fr, t), (eq, _) in zip(all_pairs, res)}
    trial_eq = pd.DataFrame(cols, index=fdates)
    trial_eq.columns = pd.MultiIndex.from_tuples(trial_eq.columns, names=["family", "trial_id"])
    trial_eq.to_pickle(out_dir / "trial_equity.pkl")
    # TRAIN-only equity from the selection phase itself: use THIS for PBO / DSR / any selection gate.
    tcols = {(fr.mod.FAMILY, t["id"]): fr.train_eq[t["id"]] for fr in runs for t in fr.trials}
    tdates = prices["Close"].loc[start:].index
    train_eq = pd.DataFrame({k: on_dates(v, tdates).values for k, v in tcols.items()}, index=tdates)
    train_eq.columns = pd.MultiIndex.from_tuples(train_eq.columns, names=["family", "trial_id"])
    train_eq.to_pickle(out_dir / "trial_equity_train.pkl")

    fin_eq = {eq.name: on_dates(eq, fdates) for eq, _ in fin_res}
    pd.DataFrame(fin_eq, index=fdates).to_pickle(out_dir / "finalists_equity.pkl")
    summary["runtime_sec"] = {"train_phase": round(t_train, 1), "total": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    log(f"Wrote {out_dir}/summary.json, trial_equity.pkl ({trial_eq.shape[1]} trials), finalists_equity.pkl "
        f"in {time.time() - t0:.0f}s")
    return summary


def _promotion_gate(runs, finalists, prices, rf, start):
    """Research step 4, TRAIN data only: a finalist replaces its parent only if it beats the parent's
    smoothed fitness by >= 0.15, sits on a plateau (neighbour mean >= 0.7 x its own fitness), the family's
    PBO (CSCV over every trial's train returns) is < 0.5, and its Deflated Sharpe (N = family trials) >= 0.90.
    Finalists that fail are still reported, but marked not promoted."""
    tdates = prices["Close"].loc[start:].index
    for fr in runs:
        f = finalists[fr.mod.FAMILY]
        teq = pd.DataFrame({tid: on_dates(eq, tdates) for tid, eq in fr.train_eq.items()})
        rets = teq.pct_change().iloc[1:]
        daily_rf = rf.reindex(rets.index).ffill().fillna(0) / 252
        exc = rets.sub(daily_rf, axis=0)
        pbo = pbo_cscv(exc)["pbo"] if exc.shape[1] >= 2 else None
        sd = exc.std().replace(0, np.nan)
        trial_srs = (exc.mean() / sd).dropna()
        x = exc[f["id"]]
        sr = float(x.mean() / x.std()) if x.std() > 0 else 0.0
        dsr = deflated_sharpe(sr, len(x), len(teq.columns), float(trial_srs.var()), float(x.skew()), float(x.kurt() + 3))
        g = f["gate"]
        checks = {
            "beats_parent_by_0_15": bool(g["beats_seed_by_0_15"]),
            "plateau": bool(g["neighbour_mean_ge_0_7_raw"]),
            "pbo_below_0_5": pbo is not None and pbo < 0.5,
            "dsr_at_least_0_90": dsr >= 0.90,
        }
        f["promotion"] = {"promoted": (not g["is_seed"]) and all(checks.values()), "checks": checks,
                          "pbo": None if pbo is None else round(float(pbo), 3), "dsr": round(float(dsr), 3),
                          "n_trials": len(teq.columns), "train_daily_sharpe": round(sr, 5)}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _summary(runs, finalists, generations, pop, elites, seed, cash, workers, voo, voo_core):
    fams = {}
    for fr in runs:
        sh = [t["train"]["sharpe"] for t in fr.trials]
        fams[fr.mod.FAMILY] = {
            "module": fr.mod_name, "parent": fr.mod.PARENT, "engine": fr.mod.ENGINE,
            "space": fr.space, "seed": fr.seed_params,
            "space_size": int(math.prod(len(v) for v in fr.space.values())),
            "n_trials": len(fr.trials),
            "train_sharpe_var": float(np.var(sh, ddof=1)) if len(sh) > 1 else 0.0,
            "generations": fr.generations,
            "trials": [{k: t.get(k) for k in ("id", "gen", "name", "params", "parents", "train", "fitness",
                                              "smoothed", "n_neighbours", "neighbour_mean")} for t in fr.trials],
            "finalist": finalists[fr.mod.FAMILY],
        }
    return {
        "protocol": {
            "train": [train_data.TRAIN_START, train_data.TRAIN_END],
            "test": [train_data.TEST_START, "latest"],
            "trade_start": train_data.TRAIN_START, "cash": cash,
            "generations": generations, "pop": pop, "elites": elites, "seed": seed, "workers": workers,
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "gen0": "SEED + single-parameter +/-1 (then +/-2) step mutations of SEED",
            "later_gens": "1/3 uniform crossover between elites, rest one-step mutations of 1-2 params of an elite; "
                          "duplicates skipped; elites pairwise >= 2 grid steps apart",
            "neighbour_fill": f"after the last generation, the top {NBR_FILL_TOP} candidates get up to "
                              f"{NBR_FILL_TARGET} evaluated one-step neighbours (counted as trials)",
            "fitness": "TRAIN only. SR_y = annualised daily Sharpe of returns over T-bill for each year 2020-2023 "
                       "(one continuous backtest). raw = [mean(SR_y) - 0.5*std(SR_y)] - same for VOO "
                       f"- 2*max(0,|MaxDD|-0.25) - 0.1 if > 100 fills/yr; {TOO_FEW} if < {MIN_TRADES} fills.",
            "smoothing": "smoothed = min(raw, 0.5*raw + 0.5*mean(raw of evaluated one-step grid neighbours, "
                         f"floored at {RAW_FLOOR})) if >= 2 neighbours evaluated, else raw - 0.25. "
                         "Ties -> fewer grid steps from SEED.",
            "selection": "1 finalist per family = best smoothed TRAIN fitness. Full data (incl. 2024+) is loaded "
                         "only after selection is frozen, for reporting / PBO; it never feeds back.",
            "voo_train": {"sharpe": voo["sharpe"], "core": voo_core, "per_year_sharpe": voo["per_year_sharpe"],
                          "max_dd": voo["max_dd"], "cagr": voo["cagr"]},
            "trial_equity_pkl": "DataFrame, index = trading days from 2020-01-01 on full data (INCLUDES TEST "
                                "2024+), columns MultiIndex (family, trial_id). Reporting only: do NOT use it "
                                "for PBO/DSR/promotion gates, use trial_equity_train.pkl.",
            "trial_equity_train_pkl": "same columns, TRAIN dates only (2020-01-01..2023-12-31), saved from the "
                                      "train-only selection runs; the input for PBO / DSR / gates.",
            "finalist_rule": f"best smoothed among candidates with >= {NBR_FILL_TARGET} evaluated one-step "
                             f"neighbours (or all that exist); fill repeated up to {NBR_FILL_ROUNDS} rounds",
        },
        "families": fams,
        "total_trials": sum(f["n_trials"] for f in fams.values()),
    }


def build_finalists(summary: dict) -> list:
    """Fresh strategy instances for every family finalist that differs from its parent (run them from any
    start date). Each carries .engine, .parent, .promoted and a rule line saying how it was chosen."""
    out = []
    for fam, f in summary["families"].items():
        fin = f["finalist"]
        if fin["gate"]["is_seed"]:
            continue  # evolution found nothing better than the parent, which is already in the race
        mod = importlib.import_module(f"papertrader.variants.{f['module']}")
        strat = mod.build(dict(fin["params"]))
        strat.family = "Evolved"
        strat.engine, strat.parent = f["engine"], f["parent"]
        promo = fin.get("promotion", {})
        strat.promoted = bool(promo.get("promoted"))
        strat.rules = list(strat.rules) + [
            f"Evolved from {f['parent']}: best of {f['n_trials']} variants, chosen on 2020-2023 data only. "
            + ("Passed every overfitting check." if strat.promoted else
               "Did not pass every overfitting check, so treat 2024+ results as the real test.")]
        out.append(strat)
    return out
