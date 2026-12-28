"""Which sim/ passed the full Rust tests (T-7780): nothing is built or released from a commit whose sim/ hasn't.
agent_cargo.py records full runs here, its own and GitHub's (from_github, T-8093). finish, the nightly checks, the 8800 build and deploy.py ask.

    python trainworld/tools/master_tests.py    {"state": "green" | "red" | "untested" | "unknown", "why": "..."} for master as it is now
"""
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import twpaths

sys.path.append(str(Path(__file__).resolve().parents[1] / "pipeline"))
import shared_lock  # noqa: E402

WORKFLOW = "sim-tests.yml"   # runs the full tests on GitHub on a push to a tw/ branch, and holds the daily limit
GITHUB_WAIT_MIN = 60


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True, encoding="utf-8",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()


def _sim(tree, commit):
    return _git(tree, "rev-parse", f"{commit}:trainworld/sim")


def _file():
    return twpaths.data() / "work" / "master-tests.json"


def _results():
    """{sim/ hash: what failed in its full run, [] for a pass}. Keyed by content, so no landing or revert makes one stale."""
    try:
        return shared_lock.read_json(_file())
    except FileNotFoundError:
        return {}


def passed(sim):
    return _results().get(sim) == []


def status(commit="master", tree=None):
    try:
        failed = _results().get(_sim(tree or twpaths.maps(), commit))
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        return {"state": "unknown", "why": f"can't tell whether the sim/ of {commit} has passed the full Rust tests ({e})"}
    if failed is None:
        return {"state": "untested", "why": f"the sim/ of {commit} has not passed the full Rust tests"}
    if failed:
        return {"state": "red", "why": f"the full Rust tests failed on the sim/ of {commit} ({', '.join(failed[:5])})"}
    return {"state": "green", "why": ""}


def record(sim, failed=()):
    """A finished full run of the tests on `sim`. A rerun that fails doesn't undo a pass."""
    if twpaths.worker_run():
        return
    with shared_lock.held("master-tests", "master_tests.py", root=twpaths.main()):
        results = _results()
        if results.get(sim) == []:
            return
        results[sim] = list(failed)
        shared_lock.write_atomic(_file(), json.dumps(results, indent=1))
    maps = twpaths.maps()
    if failed and sim == _sim(maps, "master"):
        import inbox
        landings = _git(maps, "log", "-20", "--oneline", "master", "--", "trainworld/sim").splitlines()
        since = itertools.takewhile(lambda line: results.get(_sim(maps, line.split()[0])) != [], landings)
        inbox.send(f"[full Rust tests, automatic] {status()['why']}. Sim landings since the last pass: {'; '.join(since)}. "
                   "Others are refused until the fix lands with finish --fixes-master, or a revert", roles=("main", "world"))


def _gh(*args):
    return subprocess.run(["gh", *args], cwd=twpaths.maps(), check=True, capture_output=True, text=True, encoding="utf-8", timeout=60,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout


def _github_runs(sim):
    """GitHub's runs on exactly this sim/ by master's own copy of the workflow: a branch that changes the workflow proves nothing."""
    maps = twpaths.maps()
    ours = _git(maps, "rev-parse", f"master:.github/workflows/{WORKFLOW}")
    runs = []
    for run in json.loads(_gh("run", "list", "--workflow", WORKFLOW, "--limit", "50", "--json", "headSha,status,conclusion,url")):
        try:
            same = _sim(maps, run["headSha"]) == sim and _git(maps, "rev-parse", f"{run['headSha']}:.github/workflows/{WORKFLOW}") == ours
        except subprocess.CalledProcessError:
            continue   # pushed from another clone, so the commit isn't here
        if same:
            runs.append(run)
    return runs


def from_github(sim):
    """Whether a full run of exactly this sim/ passed on GitHub; waits for one still going, and a minute for one just pushed.
    A failure there is only printed: a fault of Linux or the network can't turn master red, so the run here decides."""
    for minute in range(GITHUB_WAIT_MIN + 1):
        if minute:
            time.sleep(60)
        try:
            runs = _github_runs(sim)
            done = [r for r in runs if r["status"] == "completed"]
            passes = [r["url"] for r in done if r["conclusion"] == "success"]
        except (OSError, ValueError, LookupError, TypeError, subprocess.SubprocessError) as e:
            print(f"no answer from GitHub about the full Rust tests ({getattr(e, 'stderr', None) or e})", flush=True)
            return False
        if passes:
            record(sim)
            print(f"the full Rust tests passed on this sim/ on GitHub: {passes[0]}", flush=True)
            return True
        if minute and len(done) == len(runs):
            break
        print(f"waiting for the full Rust tests on GitHub, {minute} min: {next((r['url'] for r in runs if r not in done), 'no run listed yet')}",
              flush=True)
    print("no pass on GitHub for this sim/: " + (", ".join(f"{r['conclusion'] or r['status']} {r['url']}" for r in runs) or "no run"), flush=True)
    return False


def refusal(commit, tree):
    """Why nothing is built or released from `commit` of the checkout `tree`, or None."""
    now = status(commit, tree)
    return None if now["state"] == "green" else (f"{now['why']}. With it checked out, run "
                                                 f"venv/Scripts/python.exe {Path(tree).as_posix()}/trainworld/tools/agent_cargo.py test --full")


if __name__ == "__main__":
    print(json.dumps(status()))
