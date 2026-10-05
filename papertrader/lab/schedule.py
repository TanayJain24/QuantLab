"""Daily forward paper-trading job for macOS (launchd).

install() writes ~/Library/LaunchAgents/com.financelab.forward.plist, which runs every weekday at 18:00
local time (after US close data is available): `lab.py forward` (download new prices, advance frozen
models' paper accounts) then `run.py` (rebuild results/dashboard.html). Output goes to
lab_state/forward.log. Everything stays on this machine.

Remove it with:  launchctl unload ~/Library/LaunchAgents/com.financelab.forward.plist && rm that file
"""
import plistlib
import subprocess
from pathlib import Path

from .config import ROOT, STATE

LABEL = "com.financelab.forward"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def install(hour: int = 18, minute: int = 0) -> Path:
    STATE.mkdir(exist_ok=True)
    py = ROOT / ".venv" / "bin" / "python"
    cmd = f"cd '{ROOT}' && '{py}' lab.py forward && '{py}' run.py"
    plist = {
        "Label": LABEL,
        "ProgramArguments": ["/bin/bash", "-lc", cmd],
        "StartCalendarInterval": [{"Weekday": d, "Hour": hour, "Minute": minute} for d in range(1, 6)],
        "StandardOutPath": str(STATE / "forward.log"),
        "StandardErrorPath": str(STATE / "forward.log"),
        "EnvironmentVariables": {"PYTHONHASHSEED": "0"},
    }
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["launchctl", "unload", str(PLIST)], capture_output=True)
    PLIST.write_bytes(plistlib.dumps(plist))
    subprocess.run(["launchctl", "load", str(PLIST)], check=True)
    print(f"Installed {PLIST}: weekdays {hour:02d}:{minute:02d}. Log: {STATE / 'forward.log'}")
    return PLIST


def uninstall() -> None:
    subprocess.run(["launchctl", "unload", str(PLIST)], capture_output=True)
    PLIST.unlink(missing_ok=True)
    print(f"Removed {PLIST}")
