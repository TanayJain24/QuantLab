"""Evolve the pre-registered variant families on TRAIN data (2020-2023) only.

    python evolve.py                       # 4 generations x 12 candidates, 4 elites, seed 7
    python evolve.py --generations 3 --pop 8 --families momentum turtle

Writes results/evolution/{summary.json, trial_equity.pkl, trial_equity_train.pkl, finalists_equity.pkl}.
trial_equity.pkl includes TEST (2024+) and is for reporting only; PBO/DSR/gates must use trial_equity_train.pkl.
See papertrader/evolution.py for the protocol.
"""
import argparse
import os
import sys
from pathlib import Path

# Backtests iterate over sets of tickers (broker, PickSetStrategy), so tiny fill-order differences
# depend on Python's per-process string hash seed. Pin it so runs (and worker processes) repeat exactly.
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from papertrader.evolution import build_finalists, evolve  # noqa: F401  (build_finalists re-exported)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--pop", type=int, default=12, help="new candidates per family per generation")
    ap.add_argument("--elites", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cash", type=float, default=50_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--families", nargs="*", default=None, help="module names, e.g. momentum turtle")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "evolution"))
    a = ap.parse_args()
    s = evolve(a.generations, a.pop, a.elites, a.seed, a.cash, a.workers, a.families, Path(a.out))
    print(f"\nTotal trials: {s['total_trials']}   runtime: {s['runtime_sec']}")
    print("Best smoothed TRAIN fitness by generation:")
    for fam, f in s["families"].items():
        row = "  ".join(f"g{g['gen']}:{g['best_fitness']:+.3f}" for g in f["generations"])
        print(f"  {fam:<10} n={f['n_trials']:<3} {row}  -> {f['finalist']['name']}")


if __name__ == "__main__":
    main()
