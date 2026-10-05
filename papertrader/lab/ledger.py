"""Integrity layer: pre-registration, an append-only trial ledger, frozen models, and a sealed test.

- register(family): records the family's search space and a SHA-256 of its source file BEFORE any run.
  If the file changes afterwards, every stage refuses to run it (register a new version instead).
- log(...): every backtest the lab runs is appended to lab_state/ledger.jsonl. The global trial count
  (feeds the Deflated Sharpe) = LEGACY_TRIALS + every distinct (experiment, params) ever evaluated.
- freeze(...): writes lab_state/frozen/<id>.json. Only frozen models may be run on TEST or FORWARD data,
  and every TEST evaluation is logged and counted as a "test look".
"""
import hashlib
import inspect
import json
from datetime import datetime

from .config import LEGACY_TRIALS, STATE

LEDGER = STATE / "ledger.jsonl"
REGISTRY = STATE / "registry"
FROZEN = STATE / "frozen"


class IntegrityError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def module_hash(mod) -> str:
    """Fingerprint of a family's source plus any modules it declares in DEPENDS (e.g. the option pricer)."""
    src = inspect.getsource(mod) + "".join(inspect.getsource(d) for d in getattr(mod, "DEPENDS", []))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def log(kind: str, experiment: str, params: dict | None = None, **fields) -> None:
    STATE.mkdir(exist_ok=True)
    rec = {"ts": _now(), "kind": kind, "experiment": experiment,
           "params": params_key(params) if params is not None else None, **fields}
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def entries(kind: str | None = None) -> list[dict]:
    if not LEDGER.exists():
        return []
    out = [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]
    return [e for e in out if kind is None or e["kind"] == kind]


def global_trials() -> int:
    seen = {(e["experiment"], e["params"]) for e in entries("trial")}
    return LEGACY_TRIALS + len(seen)


def register(fam, hypothesis: str) -> dict:
    """Pre-register a family. Re-registering an unchanged family is a no-op; a changed one gets a new version."""
    REGISTRY.mkdir(parents=True, exist_ok=True)
    h = module_hash(fam)
    existing = sorted(REGISTRY.glob(f"{fam.KEY}-v*.json"))
    for p in existing:
        rec = json.loads(p.read_text())
        if rec["module_sha256"] == h:
            return rec
    rec = {"id": f"{fam.KEY}-v{len(existing) + 1}", "family": fam.KEY, "name": fam.NAME,
           "module": fam.__name__, "module_sha256": h, "registered_at": _now(), "hypothesis": hypothesis,
           "space": fam.SPACE, "seed": fam.SEED, "rationale": fam.RATIONALE, "engine": fam.ENGINE,
           "universe": getattr(fam, "UNIVERSE_NOTE", "")}
    (REGISTRY / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1))
    log("register", rec["id"], module_sha256=h)
    return rec


def current_registration(fam) -> dict:
    """The registration matching the family's CURRENT source; refuses if the code changed unregistered."""
    h = module_hash(fam)
    for p in sorted(REGISTRY.glob(f"{fam.KEY}-v*.json")):
        rec = json.loads(p.read_text())
        if rec["module_sha256"] == h:
            return rec
    raise IntegrityError(f"{fam.KEY}: source changed since registration. Run `lab.py register` first "
                         f"(this creates a new experiment version and counts as new trials).")


def freeze(model_id: str, rec: dict) -> dict:
    FROZEN.mkdir(parents=True, exist_ok=True)
    path = FROZEN / f"{model_id}.json"
    if path.exists():
        raise IntegrityError(f"{model_id} is already frozen; frozen models are never edited")
    rec = {**rec, "id": model_id, "frozen_at": _now()}
    path.write_text(json.dumps(rec, indent=1, default=str))
    log("freeze", rec["experiment"], rec["params"], model=model_id)
    return rec


def frozen_models() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(FROZEN.glob("*.json"))] if FROZEN.exists() else []


def check_frozen(rec: dict, fam) -> None:
    if module_hash(fam) != rec["module_sha256"]:
        raise IntegrityError(f"{rec['id']}: its family's code changed after freezing; results would not be "
                             f"for the frozen model")


def test_looks() -> int:
    return len(entries("test"))
