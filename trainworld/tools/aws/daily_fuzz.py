"""T-4166: the daily usage run on Anita's own AWS account (notes/T-4166.md "The daily run"), started by a Windows
scheduled task; also fine to run by hand. One 1-vCPU on-demand machine runs edit_fuzz on the NYC save for about 3
hours (bench.py run --fuzz nyc), which builds the usage history AWS asked for before it raises the vCPU quota.

    python trainworld/tools/aws/daily_fuzz.py [--force]

Skips (and says why in artifacts/trainworld/awsbench/daily.log) when a run already started today, when this month's
runs cost over MONTH_CAP, or when a machine is up. First tears down runs whose session died (a PC that slept).
"""
import datetime
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAPS = HERE.parents[2]
STATE = MAPS / "artifacts" / "trainworld" / "awsbench"
LOG = STATE / "daily.log"
BENCH = HERE / "bench.py"
MONTH_CAP = 12.0   # $: her 11-28 estimate was 5-12 for the month; the account's own hard stop is 20
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(*a):
    STATE.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(datetime.datetime.now().isoformat(timespec="seconds") + " " + " ".join(str(x) for x in a) + "\n")


def bench(*args):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("--- bench.py " + " ".join(args) + "\n")
        f.flush()
        return subprocess.call([sys.executable, str(BENCH), *args], stdout=f, stderr=subprocess.STDOUT, creationflags=NOWIN, cwd=str(MAPS))


def records():
    out = []
    for p in sorted(STATE.glob("b*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except ValueError:
            pass
    return out


def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    recs = records()
    for r in recs:  # a run whose session died: its machine ended by its timer, its objects and record are still here
        if "ended" not in r:
            due = datetime.datetime.fromisoformat(r["launched"]) + datetime.timedelta(minutes=r["timer_min"] + 15)
            if now > due:
                log("tearing down", r["run"])
                bench("teardown", r["run"])
    recs = records()
    month = now.strftime("%Y-%m")
    spent = sum(r.get("cost_usd", 0) for r in recs if r["launched"].startswith(month))
    if spent > MONTH_CAP and "--force" not in sys.argv:
        log(f"skipped: {month} runs cost {spent:.2f} already (cap {MONTH_CAP})")
        return
    today = now.strftime("%Y-%m-%d")
    if any(r["launched"].startswith(today) and "fuzz" in r["jobs"] and "ended" in r for r in recs) and "--force" not in sys.argv:
        log("skipped: a fuzz run already went today")
        return
    log("starting the daily fuzz run")
    rc = bench("run", "--fuzz", "nyc")
    log("bench.py run exited", rc)


main()
