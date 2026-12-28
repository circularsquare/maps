"""Restart the 8800 server (maps/serve.py): stop the running one, start a new one via WMI outside any session.

Anita, 2026-11-16: serve.py restarts are fine at any time (they only affect her pages).
Usage, from anywhere: venv\\Scripts\\python.exe trainworld/tools/ops/restart_serve.py
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
START_HIDDEN = HERE.parent / "country" / "start_hidden.ps1"
SERVE_CMD = HERE / "serve-8800.cmd"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def serve_pids():
    # Without UTF-8 (no BOM), IBM437 turns curly quotes in a command line into plain " and breaks json.loads.
    ps = ("[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false; "
          "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
          "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress")
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        encoding="utf-8",
        creationflags=CREATE_NO_WINDOW,
    ).stdout.strip()
    rows = json.loads(out) if out else []
    if isinstance(rows, dict):
        rows = [rows]
    pids = []
    for r in rows:
        cmd = (r.get("CommandLine") or "").strip()
        # only a bare "python serve.py" (the maps root server), never other servers or tools
        if re.fullmatch(r'"?[^"\s]*python(?:\.exe)?"?\s+serve\.py', cmd, re.I):
            pids.append(int(r["ProcessId"]))
    return pids


def start_serve():
    """Start serve-8800.cmd through start_hidden.ps1 (WMI Win32_Process.Create) so 8800 outlives the calling session."""
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(START_HIDDEN),
            str(SERVE_CMD),
            "-NoChildren",
        ],
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )


def main():
    pids = serve_pids()
    for pid in pids:
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, creationflags=CREATE_NO_WINDOW)
    time.sleep(1)
    launch = start_serve()
    if launch.returncode != 0 or not re.search(r"\brc\s+0\b", launch.stdout or ""):
        detail = ((launch.stdout or "") + " " + (launch.stderr or "")).strip()
        print(f"stopped {pids or 'none'}; start_hidden failed (exit {launch.returncode}): {detail}", file=sys.stderr)
        return 1
    for _ in range(20):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen("http://localhost:8800/", timeout=2) as r:
                print(f"stopped {pids or 'none'}; 8800 answers {r.status}")
                return 0
        except Exception:
            pass
    print(f"stopped {pids or 'none'}; 8800 did not answer within 10 s", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
