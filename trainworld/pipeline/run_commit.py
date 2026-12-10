"""T-4760, T-5896: one writer for master's world game json, plus pipeline-file commits.

    python -I pipeline/run_commit.py sync [label] [--root DIR] [--force] [--dry]  set master's game json to the newest
                                                                                  freeze's copies (by blob, without
                                                                                  touching the working tree)
    python -I pipeline/run_commit.py [label] [--root DIR] [--force] [--dry]       commit dirty pipeline files and sync

Invariant (T-5896): master's copy of each game file the pipeline writes (freeze.GAME) changes only from a freeze's own
copies, via `sync`. `sync` hashes each `data/frozen/<stamp>/game/*` file into git, writes a tree from HEAD with those
blobs in a temporary index, commits, moves master by compare-and-swap under data/work/landing.lock, and refreshes only
those paths in the main index. The working tree is never touched: live game json stays the run's scratch, and a stopped,
faulted, parked-out, --no-join or --build-only run commits only PIPELINE_OUTPUTS (world_plan.json, borders.json), never
game json. `sync` is idempotent: when master already matches the newest freeze, it does nothing.

Before syncing, `sync` writes pipeline/zones_shipped.json (every id once shipped from freeze.baseline less those a
successor resolves, against the freeze's registry) and includes it in the same commit, so HEAD's registry and
zones_shipped.json move together.

Nothing is committed (and it says why) when HEAD is not master (unless --force), a merge window (agent-tree.mjs hold)
is open, zones_shipped.json cannot be read, or landing.lock stays held by a live landing for 30 minutes.
"""
import contextlib
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import freeze  # noqa: E402
import shared_lock  # noqa: E402
import twpaths  # noqa: E402 (shared_lock puts tools/ on sys.path)

GAME_DIR = "app/src/game"
GAME_OUTPUTS = tuple(f"{GAME_DIR}/{g}" for g in freeze.GAME)
PIPELINE_OUTPUTS = ("pipeline/world_plan.json", "pipeline/borders.json", freeze.SHIPPED)
# T-5897 (S1): one list of every tracked file the pipeline writes (simbin.code_on ignores these).
OUTPUTS = (*GAME_OUTPUTS, *PIPELINE_OUTPUTS)
WAIT_S = 30 * 60
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def git(repo, *args, env=None):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, creationflags=NO_WINDOW)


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


def _repo_info(root):
    root = Path(root).resolve()
    top = git(root, "rev-parse", "--show-toplevel")
    if top.returncode:
        return None
    repo = Path(top.stdout.strip()).resolve()
    return root, repo, root.relative_to(repo).as_posix()


def _rel(sub, path):
    return f"{sub}/{path}" if sub != "." else path


def _head_blob(repo, rev, repo_rel):
    r = git(repo, "rev-parse", "--verify", f"{rev}:{repo_rel}")
    return r.stdout.strip() if r.returncode == 0 else None


def _hash_blob(repo, repo_rel, abs_path, write=False):
    args = ["hash-object", *(("-w",) if write else ()), "--path", repo_rel, str(abs_path)]
    r = git(repo, *args)
    if r.returncode:
        raise RuntimeError(f"git hash-object failed for {repo_rel}: {(r.stderr or r.stdout).strip()[-200:]}")
    return r.stdout.strip()


def _freeze_diffs(repo, sub, rev, latest):
    """[(repo_rel, abs_path)] of freeze.GAME files in `latest` whose blob differs from `rev`."""
    out = []
    for g in freeze.GAME:
        src = latest / "game" / g
        if not src.is_file():
            continue
        rel = _rel(sub, f"{GAME_DIR}/{g}")
        if _hash_blob(repo, rel, src) != _head_blob(repo, rev, rel):
            out.append((rel, src))
    return out


def _refresh_index(repo, rels):
    """Reset ONLY the main index entries for `rels` to HEAD (never touches the working tree). Returns error or None."""
    if not rels:
        return None
    r = None
    for _ in range(6):
        r = git(repo, "reset", "-q", "HEAD", "--", *rels)
        if r.returncode == 0 or "index.lock" not in r.stderr:
            break
        time.sleep(2)
    return None if (r and r.returncode == 0) else (r.stderr or r.stdout).strip()[-300:]


def _repair_staged(repo, rels):
    """If a previous sync moved HEAD but failed to refresh the main index, heal those staged entries now."""
    r = git(repo, "diff", "--cached", "--name-only", "--", *rels)
    if r.returncode == 0 and r.stdout.strip():
        return _refresh_index(repo, rels)
    return None


def _git_in_progress(repo):
    """Return ref name if a merge, cherry-pick or revert is in progress on `repo`, else None."""
    for ref in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD"):
        if git(repo, "rev-parse", "--verify", "-q", ref).returncode == 0:
            return ref
    return None


def _freeze_problem(latest, root):
    """Why `latest` may not be synced to master without --force, or None when it is safe to sync."""
    man = json.loads((latest / "manifest.json").read_text(encoding="utf-8"))
    reasons = []
    if man.get("forced_live"):
        reasons.append("frozen with --force while a run was live")
    if man.get("dropped"):
        reasons.append(f"dropped {len(man['dropped'])} lost zone(s)")
    if man.get("missing"):
        reasons.append(f"missing {len(man['missing'])} pack file(s)")
    if man.get("unchecked"):
        reasons.append("baseline was unreadable at freeze time")
    fit_ok, fit_lines = freeze.fit_ok(latest)
    if not fit_ok:
        reasons.append(f"pack mismatch ({'; '.join(fit_lines[:3])})" if fit_lines else "pack mismatch")
    reg_path = latest / "game/registry.json"
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        have = {c["id"] for c in reg["cities"]}
        base = freeze.baseline(root)
        got = freeze.classify(have, root, base)
        lost_msg = freeze.shipped_message(got and got[1], f"freeze {latest.name}", base)
        if lost_msg:
            reasons.append(lost_msg)
    if not reasons:
        return None
    return f"freeze {latest.name} not synced: {'; '.join(reasons)} (run_commit.py sync --force overrides)"


def _select_freeze(root, stamp=None, force=False):
    """(freeze_path, skipped[(name, reason)], error). With no stamp and no --force, picks the newest freeze that passes
    _freeze_problem, recording any newer ones it skipped."""
    fs = freeze.freezes(root)
    if not fs:
        return None, [], None
    if stamp is not None:
        for p in fs:
            if p.name == stamp:
                prob = None if force else _freeze_problem(p, root)
                return (None, [], prob) if prob else (p, [], None)
        return None, [], f"no freeze {stamp} in {freeze.frozen_dir(root)}"
    if force:
        return fs[0], [], None
    skipped = []
    for p in fs:
        prob = _freeze_problem(p, root)
        if prob is None:
            return p, skipped, None
        skipped.append((p.name, prob))
    return None, skipped, f"no passing freeze in {freeze.frozen_dir(root)} (newest {skipped[0][0]}: {skipped[0][1]})"


def sync(root, label=None, force=False, dry=False, say=None, wait_s=WAIT_S, stamp=None):
    """T-5896: set master's freeze.GAME files to the newest passing (or named) freeze's copies, by blob, without
    touching the working tree. Idempotent: returns ('nothing to sync', None) when master already matches. Never raises."""
    say = say or (lambda m: print(m, flush=True))
    try:
        return _sync(root, label, force, dry, say, wait_s, stamp)
    except Refused as x:
        say(f"  game json not synced: {x}")
        if "merge window" in str(x):
            return "not synced (merge window)", None
        return "not synced", str(x)
    except Exception as e:  # noqa: BLE001 — never crash write_report or rebuildq
        msg = f"sync failed: {type(e).__name__}: {e}"
        say(f"  {msg}")
        return "not synced", msg


def _skip_note(skipped):
    return f" (skipped {', '.join(s for s, _ in skipped)})" if skipped else ""


def _sync(root, label, force, dry, say, wait_s, stamp):
    info = _repo_info(root)
    if info is None:
        return "not a git tree", None
    root, repo, sub = info
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch != "master" and not force:
        return f"not synced: {repo} is on {branch}, not master", None
    in_prog = _git_in_progress(repo)
    if in_prog:
        return "not synced", f"a git operation is in progress on master ({in_prog} exists)"
    latest, skipped, err = _select_freeze(root, stamp=stamp, force=force)
    if err:
        return "not synced", err
    if latest is None:
        return "no freeze to sync", None
    if skipped:
        say(f"  sync skipped unverified freeze(s): {'; '.join(f'{n} ({r})' for n, r in skipped)}")
    sync_rels = [_rel(sub, f"{GAME_DIR}/{g}") for g in freeze.GAME] + [_rel(sub, freeze.SHIPPED)]
    note = _skip_note(skipped)
    if not _freeze_diffs(repo, sub, "HEAD", latest):
        if not dry:
            idx_err = _repair_staged(repo, sync_rels)
            if idx_err:
                return f"nothing to sync{note}; index not refreshed", f"main index refresh failed: {idx_err}"
        return f"nothing to sync{note}", None
    synced = None
    with landing_lock(root, f"sync {label or latest.name}", wait_s=wait_s):
        with shared_lock.held("plan", "run_commit", root=root):
            latest, skipped, err = _select_freeze(root, stamp=stamp, force=force)
            if err:
                return "not synced", err
            if latest is None:
                return "no freeze to sync", None
            note = _skip_note(skipped)
            ref = git(repo, "symbolic-ref", "-q", "HEAD").stdout.strip()
            if not ref:
                return "not synced", "HEAD is detached"
            in_prog = _git_in_progress(repo)
            if in_prog:
                return "not synced", f"a git operation is in progress on master ({in_prog} exists)"
            reg_path = latest / "game/registry.json"
            if reg_path.is_file():
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
                have = {c["id"] for c in reg["cities"]}
                base = freeze.baseline(root)
                got = freeze.classify(have, root, base)
                if got is None and not force:
                    return "not synced", freeze.shipped_message(None, "sync", base)
                if got is not None and not dry:
                    keep = {*have, *got[0], *got[1]}
                    freeze.write_shipped(root, {**{z: r for z, r in base.items() if z in keep}, **freeze.registry_rows([reg])})
            shipped_path = root / freeze.SHIPPED
            shipped_rel = _rel(sub, freeze.SHIPPED)
            for attempt in range(3):  # retry compare-and-swap if a hand commit moved HEAD
                head_sha = git(repo, "rev-parse", "HEAD").stdout.strip()
                updates = _freeze_diffs(repo, sub, head_sha, latest)
                if not updates:
                    if not dry:
                        idx_err = _repair_staged(repo, sync_rels)
                        if idx_err:
                            return f"nothing to sync{note}; index not refreshed", f"main index refresh failed: {idx_err}"
                    return f"nothing to sync{note}", None
                if shipped_path.is_file() and _hash_blob(repo, shipped_rel, shipped_path) != _head_blob(repo, head_sha, shipped_rel):
                    updates.append((shipped_rel, shipped_path))
                names = [Path(rel).name for rel, _ in updates]
                tag = label or latest.name
                msg = f"{tag}: sync game json from freeze {latest.name} ({', '.join(names)})"
                if dry:
                    return f"would sync: {msg}{note}", None
                blobs = [(rel, _hash_blob(repo, rel, src, write=True)) for rel, src in updates]
                cacheinfo = [arg for rel, sha in blobs for arg in ("--cacheinfo", f"100644,{sha},{rel}")]
                with tempfile.TemporaryDirectory() as td:
                    env = {**os.environ, "GIT_INDEX_FILE": str(Path(td) / "index")}
                    for args in (("read-tree", head_sha), ("update-index", "--add", *cacheinfo)):
                        r = git(repo, *args, env=env)
                        if r.returncode:
                            return "not synced", f"git {args[0]} failed: {(r.stderr or r.stdout).strip()[-300:]}"
                    wt = git(repo, "write-tree", env=env)
                    if wt.returncode:
                        return "not synced", f"git write-tree failed: {(wt.stderr or wt.stdout).strip()[-300:]}"
                    tree_sha = wt.stdout.strip()
                if tree_sha == git(repo, "rev-parse", f"{head_sha}^{{tree}}").stdout.strip():
                    return f"nothing to sync{note}", None
                ct = git(repo, "commit-tree", tree_sha, "-p", head_sha, "-m", msg)
                if ct.returncode:
                    return "not synced", f"git commit-tree failed: {(ct.stderr or ct.stdout).strip()[-300:]}"
                new_sha = ct.stdout.strip()
                ur = git(repo, "update-ref", "-m", msg, ref, new_sha, head_sha)
                if ur.returncode == 0:
                    h = git(repo, "rev-parse", "--short", new_sha).stdout.strip() or new_sha[:9]
                    idx_err = _refresh_index(repo, [rel for rel, _ in blobs])
                    if idx_err:
                        synced = (h, tag, (f"synced {h}{note}; index not refreshed", f"committed {h} but main index refresh failed: {idx_err}"))
                    else:
                        say(f"  synced {h}: {msg}{note}")
                        synced = (h, tag, (f"synced {h}{note}", None))
                    break
                if attempt == 2:
                    return "not synced", f"git update-ref failed after 3 attempts: {(ur.stderr or ur.stdout).strip()[-300:]}"
                time.sleep(0.5)
    if synced is not None:
        h, tag, result = synced
        if branch == "master" and twpaths.is_main(root):
            import inbox
            clean_tag = " ".join(str(tag).split())[:300]
            inbox.send(f"[run_commit, automatic] master's game json moved to {h} ({clean_tag}): 8800 rebuild owed",
                       roles=("main", "world"))
        return result
    return "not synced", "update-ref loop exited unexpectedly"


def commit_pipeline(root, label, force=False, dry=False, say=None, wait_s=WAIT_S):
    """Commit root's dirty PIPELINE_OUTPUTS only (never app/src/game/*) under landing.lock and the plan lock. Never raises."""
    say = say or (lambda m: print(m, flush=True))
    try:
        return _commit_pipeline(root, label, force, dry, say, wait_s)
    except Refused as x:
        say(f"  pipeline files not committed: {x}")
        if "merge window" in str(x):
            return "not committed (merge window)", None
        return "not committed", str(x)
    except Exception as e:  # noqa: BLE001 — never crash write_report or rebuildq
        msg = f"pipeline commit failed: {type(e).__name__}: {e}"
        say(f"  {msg}")
        return "not committed", msg


def _commit_pipeline(root, label, force, dry, say, wait_s):
    info = _repo_info(root)
    if info is None:
        return "not a git tree", None
    root, repo, sub = info
    rels = [_rel(sub, o) for o in PIPELINE_OUTPUTS if (root / o).exists()]
    changed, _ = dirty(repo, rels)
    if not changed:
        return "nothing to commit", None
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch != "master" and not force:
        return f"not committed: {repo} is on {branch}, not master", None
    with landing_lock(root, f"run commit {label}", wait_s=wait_s):
        with shared_lock.held("plan", "run_commit", root=root):
            changed, new = dirty(repo, rels)  # again, under the locks
            if not changed:
                return "nothing to commit", None
            names = [Path(p).name for p in changed]
            msg = f"{label}: pipeline files ({', '.join(names)})"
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


def commit(root, label, force=False, dry=False, say=None, wait_s=WAIT_S):
    """Commit root's dirty pipeline files and sync master's game json to the newest freeze (no-op if already in sync).
    Never commits working copies of app/src/game/*."""
    say = say or (lambda m: print(m, flush=True))
    pw, pp = commit_pipeline(root, label, force=force, dry=dry, say=say, wait_s=wait_s)
    sw, sp = sync(root, label, force=force, dry=dry, say=say, wait_s=wait_s)
    probs = [p for p in (pp, sp) if p]
    parts = [w for w in (pw, sw) if w not in ("nothing to commit", "nothing to sync", "no freeze to sync")]
    return ("; ".join(parts) if parts else "nothing to commit"), ("; ".join(probs) if probs else None)


def main(argv):
    def opt(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    root = Path(opt("--root", freeze.ROOT))
    stamp = opt("--freeze")
    valued = {i for i, a in enumerate(argv) if i and argv[i - 1] in ("--root", "--freeze")}
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in valued]
    force, dry = "--force" in argv, "--dry" in argv
    if pos and pos[0] == "sync":
        what, problem = sync(root, pos[1] if len(pos) > 1 else None, force=force, dry=dry, stamp=stamp)
    else:
        what, problem = commit(root, pos[0] if pos else "run outputs", force=force, dry=dry)
    print(what + (f"\nPROBLEM: {problem}" if problem else ""))
    sys.exit(2 if problem else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
