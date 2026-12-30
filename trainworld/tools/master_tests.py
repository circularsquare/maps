"""Which sim/ passed the full Rust tests (T-7780): nothing is built or released from a commit whose sim/ hasn't.
A run elsewhere needs the local save tests too. Only a full run here counts for deployment.

    python trainworld/tools/master_tests.py    {"state": "green" | "red" | "untested" | "unknown", "why": "..."} for master as it is now
"""
import argparse
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import twpaths

sys.path.append(str(Path(__file__).resolve().parents[1] / "pipeline"))
import shared_lock  # noqa: E402

WORKFLOW = "sim-tests.yml"   # runs the full tests on GitHub on a push to a tw/ branch, and holds the daily limit
GITHUB_WAIT_MIN = 60
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
CLOUD_MIN_PASSED = 1750
CLOUD_MIN_WITHOUT_DEMAND = 1400


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True, encoding="utf-8",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()


def _sim(tree, commit):
    return _git(tree, "rev-parse", f"{commit}:trainworld/sim")


def _file():
    return twpaths.data() / "work" / "master-tests.json"


def _results():
    """Results keyed by the git tree of sim/, so landing or reverting cannot make one stale."""
    try:
        return shared_lock.read_json(_file())
    except FileNotFoundError:
        return {}


def _entry(results, sim):
    entry = results.get(sim, {})
    return {"full": entry} if isinstance(entry, list) else entry


def _result(entry, here=False):
    """The local run still needed (None when green) and any failures. A full run here covers both parts."""
    if "full" in entry:
        failed = entry["full"]
        return ("full" if failed else None), failed
    failed = entry.get("elsewhere") or entry.get("saves")
    if here or entry.get("elsewhere") != []:
        return "full", failed
    return (None if entry.get("saves") == [] else "saves"), failed


def _can_use_github(missing, failed, here):
    return missing == "full" and not failed and not here


def needed(sim, here=False, *, wait_for_github=False):
    missing, failed = _result(_entry(_results(), sim), here)
    if wait_for_github and _can_use_github(missing, failed, here) and from_github(sim):
        missing, _ = _result(_entry(_results(), sim))
    return missing


def status(commit="master", tree=None, here=False):
    try:
        entry = _entry(_results(), _sim(tree or twpaths.maps(), commit))
        missing, failed = _result(entry, here)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        return {"state": "unknown", "why": f"can't tell whether the sim/ of {commit} has passed the full Rust tests ({e})"}
    if failed:
        return {"state": "red", "missing": missing,
                "why": f"the full Rust tests failed on the sim/ of {commit} ({', '.join(failed[:5])})"}
    if missing:
        tests = "save tests here" if missing == "saves" else "full Rust tests here" if here else "full Rust tests"
        return {"state": "untested", "missing": missing, "can_use_github": _can_use_github(missing, failed, here),
                "why": f"the sim/ of {commit} has not passed the {tests}"}
    return {"state": "green", "why": ""}


def record(sim, failed=(), *, part="full"):
    """A failed rerun doesn't undo a pass of the same part."""
    if twpaths.worker_run():
        return
    with shared_lock.held("master-tests", "master_tests.py", root=twpaths.main()):
        results = _results()
        entry = _entry(results, sim)
        if entry.get(part) == []:
            return
        entry[part] = list(failed)
        results[sim] = entry
        shared_lock.write_atomic(_file(), json.dumps(results, indent=1))
    if not failed or not _result(entry)[1]:
        return
    maps = twpaths.maps()
    if sim == _sim(maps, "master"):
        import inbox
        landings = _git(maps, "log", "-20", "--oneline", "master", "--", "trainworld/sim").splitlines()
        since = itertools.takewhile(lambda line: _result(_entry(results, _sim(maps, line.split()[0])))[0] is not None, landings)
        inbox.send(f"[full Rust tests, automatic] {status()['why']}. Sim landings since the last pass: {'; '.join(since)}. "
                   "Others are refused until the fix lands with finish --fixes-master, or a revert", roles=("main", "world"))


def _cloud(args):
    if twpaths.worker_run():
        raise ValueError("only the orchestrator can record a cloud run")
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise ValueError("give the full commit hash")
    if args.passed < CLOUD_MIN_PASSED or args.without_demand < CLOUD_MIN_WITHOUT_DEMAND:
        raise ValueError(f"need at least {CLOUD_MIN_PASSED} passes with demand and {CLOUD_MIN_WITHOUT_DEMAND} without")

    maps = twpaths.maps()
    branches = "refs/remotes/origin/claude/"
    _git(maps, "fetch", "--no-tags", "--prune", "origin", f"+refs/heads/claude/*:{branches}*")
    if not _git(maps, "for-each-ref", "--contains", args.commit, "--format=%(refname)", branches):
        raise ValueError("commit must be on a claude/ branch of origin")
    if _git(maps, "rev-parse", f"{args.commit}:{WORKFLOW_PATH}") != _git(maps, "rev-parse", f"master:{WORKFLOW_PATH}"):
        raise ValueError("workflow must match master")
    sim = _sim(maps, args.commit)
    record(sim, part="elsewhere")
    print(f"recorded cloud run on {args.commit} for sim/ {sim}")


def _gh(*args):
    return subprocess.run(["gh", *args], cwd=twpaths.maps(), check=True, capture_output=True, text=True, encoding="utf-8", timeout=60,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout


def _github_runs(sim):
    """GitHub's runs on exactly this sim/ by master's own copy of the workflow: a branch that changes the workflow proves nothing."""
    maps = twpaths.maps()
    ours = _git(maps, "rev-parse", f"master:{WORKFLOW_PATH}")
    runs = []
    for run in json.loads(_gh("run", "list", "--workflow", WORKFLOW, "--limit", "50", "--json", "headSha,status,conclusion,url")):
        try:
            same = _sim(maps, run["headSha"]) == sim and _git(maps, "rev-parse", f"{run['headSha']}:{WORKFLOW_PATH}") == ours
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
            record(sim, part="elsewhere")
            print(f"the full Rust tests passed on this sim/ on GitHub: {passes[0]}", flush=True)
            return True
        if minute and len(done) == len(runs):
            break
        print(f"waiting for the full Rust tests on GitHub, {minute} min: {next((r['url'] for r in runs if r not in done), 'no run listed yet')}",
              flush=True)
    print("no pass on GitHub for this sim/: " + (", ".join(f"{r['conclusion'] or r['status']} {r['url']}" for r in runs) or "no run"), flush=True)
    return False


def refusal(commit, tree, here=False):
    """Why nothing is built or released from `commit` of the checkout `tree`, or None."""
    now = status(commit, tree, here)
    return None if now["state"] == "green" else (f"{now['why']}. With it checked out, run "
                                                 f"venv/Scripts/python.exe {Path(tree).as_posix()}/trainworld/tools/agent_cargo.py test --full"
                                                 + (" --here" if here else ""))


def main(argv):
    if not argv:
        print(json.dumps(status()))
        return
    parser = argparse.ArgumentParser()
    cloud = parser.add_subparsers(required=True).add_parser("cloud")
    cloud.add_argument("commit")
    cloud.add_argument("--passed", type=int, required=True)
    cloud.add_argument("--without-demand", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        _cloud(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        parser.error(getattr(e, "stderr", None) or str(e))


if __name__ == "__main__":
    main(sys.argv[1:])
