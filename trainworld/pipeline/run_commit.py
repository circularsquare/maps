"""T-4760: a world run or rebuild job commits the tracked game json it wrote when it ends, so the main tree's json is
dirty only while a run is going.

    python -I pipeline/run_commit.py [label] [--root DIR] [--force] [--dry]    commit what is dirty now (by hand: after a
                                                                               window ended, or a run that was killed)

OUTPUTS is the one list of tracked files the pipeline writes. world_run.py calls commit() at the start of its freeze (so a
freeze always matches a commit) and at the end of a run, a join, a market step and a reseam; tools/rebuildq.py after a job
that wrote data and ended clean. It commits the changed files of the list with explicit paths and one sentence
(docs/orchestrator-ref.md "Commit without asking"), under data/work/landing.lock, the file landings take (an exclusive create of
{pid, since}), so it never meets a landing's merge. Nothing is committed (the files stay dirty, and it says why):

- another world run is live (its rows may be registered and not yet joined): the last run to end commits them all;
- HEAD is not master (a tree), or a merge window (agent-tree.mjs hold) is open, since master is to stand still in one;
- the registry lacks a zone once shipped that is lost: no successor chain ends at a registered zone, an entry of none or
  a plan row being rebuilt (freeze.classify, T-5705); a zone being rebuilt (pending) passes, as zones_shipped.json keeps
  its id after the commit drops it from HEAD. Commit by hand with --force once the loss is meant;
- landing.lock stays held by a live landing for 30 minutes.

Before committing it writes pipeline/zones_shipped.json (in OUTPUTS): every id once shipped (freeze.baseline) less those
a successor resolves, so the ids a freeze or commit must account for stay in git after HEAD's registry drops them.
"""
import contextlib
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze  # noqa: E402
import shared_lock  # noqa: E402

GAME_DIR = "app/src/game"
OUTPUTS = (*(f"{GAME_DIR}/{g}" for g in freeze.GAME),
           f"{GAME_DIR}/realms.json", f"{GAME_DIR}/start-difficulty.json", f"{GAME_DIR}/countryIncome.json",
           f"{GAME_DIR}/zone-successors.json", "pipeline/world_plan.json", "pipeline/borders.json", freeze.SHIPPED)
WAIT_S = 30 * 60
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", creationflags=NO_WINDOW)


class Refused(Exception):
    """Why nothing is committed (the files stay dirty)."""


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@contextlib.contextmanager
def landing_lock(root, what, wait_s=WAIT_S, sleep=3):
    """data/work/landing.lock, as agent-tree.mjs takes it: an exclusive create of {pid, since}; a live landing is waited for,
    a dead or 45-minute-old one taken over; an open merge window refuses at once."""
    path = Path(root) / "data/work/landing.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"pid": os.getpid(), "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "what": what})
    t0 = time.time()
    while True:
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(body)
            break
        except FileExistsError:
            pass
        j = _read(path)
        if isinstance(j, dict) and j.get("until"):
            if datetime.datetime.fromisoformat(j["until"].replace("Z", "+00:00")) > datetime.datetime.now(datetime.timezone.utc):
                raise Refused(f"a merge window for {j.get('tree')} is open until {j['until'][11:16]} UTC ({j.get('why')}): master stands still in one")
            path.unlink(missing_ok=True)  # past its time
        elif not shared_lock.lock_file_live(path):
            try:
                path.unlink(missing_ok=True)  # a dead or old owner's
            except OSError:
                pass
        elif time.time() - t0 > wait_s:
            raise Refused(f"landing.lock was held by a live landing (pid {j.get('pid') if isinstance(j, dict) else '?'}) for {wait_s // 60} minutes")
        else:
            time.sleep(sleep)
    try:
        yield
    finally:
        j = _read(path)
        if isinstance(j, dict) and j.get("pid") == os.getpid():
            path.unlink(missing_ok=True)


def dirty(repo, rels):
    """The repo-relative paths of rels that differ from HEAD or are new, and which of them are untracked."""
    r = git(repo, "status", "--porcelain", "--", *rels)
    changed, new = [], []
    for ln in r.stdout.splitlines():
        if len(ln) > 3:
            p = ln[3:].strip().strip('"')
            changed.append(p)
            if ln.startswith("??"):
                new.append(p)
    return changed, new


def commit(root, label, ignore=(), force=False, dry=False, say=None, wait_s=WAIT_S):
    """Commits root's changed OUTPUTS. Returns (what happened, problem): problem is None when nothing is wrong (committed, or
    nothing to commit, or left for the last run to end), else why the files stay dirty. ignore: lock stems of this process's own
    run, which don't count as another live run."""
    say = say or (lambda m: print(m, flush=True))
    root = Path(root).resolve()
    top = git(root, "rev-parse", "--show-toplevel")
    if top.returncode:
        return "not a git tree", None
    repo = Path(top.stdout.strip()).resolve()
    sub = root.relative_to(repo).as_posix()
    rels = [f"{sub}/{o}" if sub != "." else o for o in OUTPUTS if (root / o).exists()]
    changed, _ = dirty(repo, rels)
    if not changed:
        return "nothing to commit", None
    names = [Path(p).name for p in changed]
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch != "master" and not force:
        return f"not committed: {repo} is on {branch}, not master", None
    others = [s for s in freeze.live_runs(root) if s not in ignore]
    if others:
        say(f"  game json not committed yet ({', '.join(names)}): {' '.join(others)} live; the last run to end commits it")
        return "left for the live run", None
    try:
        with landing_lock(root, f"run commit {label}", wait_s=wait_s):
            with shared_lock.held("registry", "run_commit", root=root), shared_lock.held("plan", "run_commit", root=root):
                changed, new = dirty(repo, rels)  # again, under the locks
                if not changed:
                    return "nothing to commit", None
                reg = shared_lock.read_json(root / GAME_DIR / "registry.json")
                have = {c["id"] for c in reg["cities"]}
                base = freeze.baseline(root)
                got = freeze.classify(have, root, base)
                lost = freeze.shipped_message(got and ([], got[1]), "registry.json", base)
                if lost and not force:
                    return "not committed", f"{lost}; the files stay dirty (python -I pipeline/run_commit.py {label!r} --force commits them)"
                if got is not None and not dry:
                    # pending and lost ids stay in the list, so a commit that drops them from HEAD still remembers them
                    keep = {*have, *got[0], *got[1]}
                    freeze.write_shipped(root, {**{z: r for z, r in base.items() if z in keep}, **freeze.registry_rows([reg])})
                    changed, new = dirty(repo, rels)
                names = [Path(p).name for p in changed]
                msg = f"{label}: the game json the run wrote ({', '.join(names)})"
                if dry:
                    return f"would commit: {msg}", None
                if new:
                    git(repo, "add", "--", *new)
                for attempt in range(6):  # another process's git may hold index.lock for a moment
                    r = git(repo, "commit", "-m", msg, "--", *changed)
                    if r.returncode == 0 or "index.lock" not in r.stderr:
                        break
                    time.sleep(2)
                if r.returncode:
                    return "not committed", f"git commit failed: {(r.stderr or r.stdout).strip()[-300:]}"
                h = git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
                say(f"  committed {h}: {msg}")
                return f"committed {h}", None
    except Refused as x:
        say(f"  game json not committed: {x}")
        return "not committed", None if "merge window" in str(x) else str(x)


def main(argv):
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else freeze.ROOT
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and not (i and argv[i - 1] == "--root")]
    what, problem = commit(root, pos[0] if pos else "run outputs", force="--force" in argv, dry="--dry" in argv)
    print(what + (f"\nPROBLEM: {problem}" if problem else ""))
    sys.exit(2 if problem else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
