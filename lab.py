"""Research lab: the only way models get promoted.

    python lab.py research [--families rotation trend ...]   TRAIN search + gates + one VALIDATION look, freezes winners
    python lab.py test                                       run FROZEN models on the sealed 2020+ TEST (logged)
    python lab.py forward [--no-refresh]                     paper-trade frozen models on data after the freeze date
    python lab.py status                                     integrity summary: trials, looks, frozen models
    python lab.py schedule                                   install a daily macOS job that runs `forward` + rebuilds the dashboard

Rules live in papertrader/lab/config.py; state (ledger, registry, frozen models) in lab_state/.
"""
import argparse
import json
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from papertrader.lab import ledger, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["research", "test", "forward", "status", "schedule"])
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()
    if a.command == "research":
        pipeline.research(a.families, a.workers)
    elif a.command == "test":
        pipeline.test_frozen()
    elif a.command == "forward":
        pipeline.forward(refresh=not a.no_refresh)
    elif a.command == "status":
        print(json.dumps(pipeline.report()["integrity"], indent=1))
    elif a.command == "schedule":
        from papertrader.lab import schedule
        schedule.install()


if __name__ == "__main__":
    main()
