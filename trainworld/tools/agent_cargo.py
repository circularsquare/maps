"""Agents' fast Rust builds (T-3664): the `agent` cargo profile (sim/Cargo.toml: no LTO, incremental), with the
cores claimed in the ledger for the run and released after (not for `check`, below).
Diagnosis workers may rerun only failing tests by full path (automatic --exact), at most three runs in total.

    python trainworld/tools/agent_cargo.py [--tree <name>] test [--full] [--next] [--demand|--all-features] [--verbose|-v|-q|--quiet]
                                                   cargo test --profile agent --lib; with --features demand when
                                                   sim/src/demand, sim/src/shared or sim/Cargo.toml changed (or with
                                                   --demand/--all-features): that build holds every other test too;
                                                   summarizes passing output by default (full output in target/agent-test.log;
                                                   --verbose/-v streams full output).
                                                   T-5781: without --full, only the tests of the modules whose files the tree
                                                   changed (changed_test_filters); the landing runs --full once it is on master.
                                                   --full runs `check` (below) before it claims cores; a filtered run doesn't: its own
                                                   build finds the same errors
                                                   --full is skipped when it passed on this sim/ before: a worker's by its tree's stamp
                                                   tw-sim-tested, others (the demand build, whatever changed) by master_tests.py's record
    python trainworld/tools/agent_cargo.py [--tree <name>] test [--lib] <name> [--save <path>] [--skip <name>] [--ignored] [--nocapture] [--secs N]
                                                   Astra runs a command with a bare -- inside the sandbox. Pass test flags directly.
                                                   a filtered run (names: letters, digits, _ and :: only)
                                                   every test run is a line in target/agent-cargo-runs.jsonl; the 6th run of
                                                   one filter in a row without a pass does not start (--force: the
                                                   orchestrator's, refused inside a worker run)
                                                   in a worker run (the git dir's tw-test-record.jsonl), the run after one
                                                   with failing tests waits for a new "Before rerun N"
                                                   section in notes/<task>.md (what the worker thinks is wrong, what it
                                                   changed; a cause | count | what to do table past 10 failures), which the
                                                   runner copies into the report. A refusal is this command's output
                                                   (exit 3), which says what to do first; the worker's session goes on (T-5754)
    python trainworld/tools/agent_cargo.py [--tree <name>] wasm [--demand|--all]
                                                   the tree's WASM bindings (only needed when running the game or typechecking
                                                   app/ against sim/ changes; skips demand WASM when demand/Cargo.toml untouched);
                                                   stamps app/src/wasm/.sim-tree so agent-tree.mjs knows when they are stale;
                                                   without --demand/--all, ends at once when both modules are of this sim/
    python trainworld/tools/agent_cargo.py landing-wasm <module> ...
                                                   build only the modules the landing couldn't reuse; agent-tree owns the stamp
    python trainworld/tools/agent_cargo.py [--tree <name>] check
                                                   cargo check of everything the two test builds and the two WASM modules compile (T-4996):
                                                   no code generation (lib tests after an edit: 17 s, where the test build takes
                                                   minutes, T-5738); run once before reporting a sim/ change. Refuses any
                                                   #[test] or #[cfg(test)] under sim/src/bin/ (tests live only in the lib).
                                                   It claims no cores and so never waits for them (T-5753): CHECK_JOBS jobs at
                                                   the below-normal priority of every agent build. A pass with no extra
                                                   arguments stamps tw-sim-checked; full tests and checks reuse it for unchanged sim/
    python trainworld/tools/agent_cargo.py [--tree <name>] checked
                                                   whether sim/ is as on the merge-base with master or as the last passing
                                                   `check` saw it; a worker's runner asks it before taking a report (T-5755)
    python trainworld/tools/agent_cargo.py [--tree <name>] figures [--next] <args>
                                                   the figure diff: demand_mem (agent profile) on master's committed game json, e.g.
                                                   figures --player typical --rounds 3 --lines FILE (T-5046, T-7590);
                                                   a relative FILE is from where you run it. After building, request just one core.
    python trainworld/tools/agent_cargo.py warm-seed [--force] [--bg] [--dry-run]
                                                   refresh .tw-trees/_seed/target for master's sim/ when stale (60 GB free-disk guard)
    python trainworld/tools/agent_cargo.py [--tree <name>] cargo <args>
                                                   any other cargo command, run from trainworld/sim; TW_GAME_JSON is master's committed game json
                                                   in a worker run (T-5743): build, check, test --no-run, clippy, tree or metadata
                                                   only, on the worker's own target folder and the agent profile (worker_refusal)

Run from anywhere; it works on the tree this file is in (or `.tw-trees/<name>` when `--tree <name>` is passed).
Never ships: 8800 and deploy use release/wasm.

A tree made by agent-tree.mjs has no Rust build folder yet (T-4672): the first run here copies the warm one kept from an earlier
tree (.tw-trees/_seed/target) into the tree's trainworld/sim/target, so the first build recompiles only the sim crate. Each tree
builds in its own folder; they are never shared (see agent-tree.mjs for why). TW_NO_SEED=1 skips the copy.
"""

import contextlib
from contextlib import ExitStack
from datetime import datetime, timezone
import gzip
import json
import os
import posixpath
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import twpaths  # noqa: E402
import master_tests  # noqa: E402
import progress  # noqa: E402
import win_pin  # noqa: E402

TREE = FILE_TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the tree's root
MAPS_CORES = os.path.join(TREE, "cores.py")   # finds the shared ledger itself from a worktree
SIM = os.path.join(TREE, "trainworld", "sim")
APP = os.path.join(TREE, "trainworld", "app")
WANT = 3
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SEED_MIN_FREE_GB = float(os.environ.get("TW_SEED_MIN_FREE_GB", "60"))
SEED_EMERGENCY_FREE_GB = 15.0
LOCK_STALE_SEC = 45 * 60
READER_STALE_SEC = 30 * 60
# What `check` compiles: the track module's features with every target (lib, tests, bins), then the demand module's, then the
# demand-only build (lib and pipeline bins, proving no pipeline binary reaches into track).
CHECKS = (["--all-targets"], ["--all-targets", "--features", "demand"], ["--lib", "--bins", "--no-default-features", "--features", "demand"])
# Paths whose edits affect demand tests and the demand WASM build (single source of truth).
DEMAND_PATHS = ("trainworld/sim/src/demand", "trainworld/sim/src/shared", "trainworld/sim/Cargo.toml")
# A check is mostly one crate's front end, seconds long: unclaimed, it shares the CPU rather than queueing behind full builds.
CHECK_JOBS = 2
TESTED, CHECKED = "tw-sim-tested", "tw-sim-checked"   # stamps: the sim/ hash the last passing full test / check ran on


def _iso_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cores():
    if TREE not in sys.path:
        sys.path.insert(0, TREE)
    import cores
    return cores


def _pid_alive(pid, since=None):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        return bool(_cores().alive(pid, since=since))
    except Exception:
        return False


def seed_paths(maps=None):
    maps = maps or str(twpaths.maps())
    trees = os.path.join(maps, ".tw-trees")
    root = os.path.join(trees, "_seed")
    return (
        trees,
        root,
        os.path.join(root, "target"),
        os.path.join(root, "stamp"),
        os.path.join(root, "seed.lock"),
        os.path.join(root, "warm.lock"),
        os.path.join(root, "readers"),
    )


def free_disk_gb(path):
    probe = path if os.path.exists(path) else os.path.dirname(path)
    return shutil.disk_usage(probe).free / (1024 ** 3)


def read_seed_stamp(stamp_file):
    try:
        with open(stamp_file, encoding="utf-8") as f:
            raw = f.read().strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    return {"sim": None, "from": raw}


def master_sim_info(maps):
    """Return (sim_tree_hash, short_commit) for master, or (None, None)."""
    try:
        sim_hash = subprocess.run(
            ["git", "-C", maps, "rev-parse", "master:trainworld/sim"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "-C", maps, "rev-parse", "--short", "master"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout.strip()
        return (sim_hash or None, commit or None)
    except (OSError, subprocess.CalledProcessError):
        return (None, None)


def _live_owner(path, stale_sec, read_only, *, action=None):
    """The pid in lock or marker `path` while its owner lives, -1 while it can't be read (being written; with read_only,
    whatever is unclear), None once it is free. The owner started before the file's last write, or its id was reused."""
    try:
        with open(path, encoding="utf-8") as f:
            written = os.fstat(f.fileno()).st_mtime  # age and pid of the one file opened: a new owner can replace it any time
            data = json.load(f)
        pid = data.get("pid") if isinstance(data, dict) else None
        if action and (not pid or data.get("action") != action):
            return None
    except FileNotFoundError:
        return None
    except ValueError:
        pid = -1
    except OSError:
        pid = -1
        try:
            written = os.stat(path).st_mtime
        except OSError:
            return -1 if read_only else None
    if read_only and (type(pid) is not int or pid <= 0):
        return -1
    age = time.time() - written
    if pid == -1:
        return -1 if age < 10.0 else None
    return pid if pid and age < stale_sec and _pid_alive(pid, written) else None


def _lock_live(lock_path, stale_sec, *, read_only=False):
    if _live_owner(lock_path, stale_sec, read_only) is not None:
        return True
    if not read_only:
        try:
            os.remove(lock_path)
        except OSError:
            pass
    return False


def _acquire_lock(lock_path, action, wait_sec=0.0, stale_sec=LOCK_STALE_SEC):
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    deadline = time.time() + wait_sec
    payload = json.dumps({"pid": os.getpid(), "since": _iso_now(), "action": action}).encode("utf-8")
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            if not _lock_live(lock_path, stale_sec):
                continue
            if time.time() >= deadline:
                return False
            time.sleep(0.5)


def _release_lock(lock_path):
    try:
        with open(lock_path, encoding="utf-8") as f:
            data = json.loads(f.read())
        if isinstance(data, dict) and data.get("pid") == os.getpid():
            os.remove(lock_path)
    except (OSError, json.JSONDecodeError):
        pass


def _live_readers(readers_dir, exclude_pid=None, *, read_only=False):
    if not read_only and not os.path.isdir(readers_dir):
        return []
    try:
        names = os.listdir(readers_dir)
    except FileNotFoundError:
        return []
    live = []
    for name in names:
        if not name.endswith(".json") or name == f"{exclude_pid}.json":
            continue
        p = os.path.join(readers_dir, name)
        owner = _live_owner(p, READER_STALE_SEC, read_only)
        if owner is not None:
            live.append(owner)
        elif not read_only:
            try:
                os.remove(p)
            except OSError:
                pass
    return live


def _register_reader(readers_dir, seed_lock, wait_sec=60.0):
    """Register this process as an active _seed/target reader; waits if a swap holds seed.lock."""
    os.makedirs(readers_dir, exist_ok=True)
    marker = os.path.join(readers_dir, f"{os.getpid()}.json")
    deadline = time.time() + wait_sec
    while True:
        if _lock_live(seed_lock, LOCK_STALE_SEC):
            if time.time() >= deadline:
                return None
            time.sleep(0.5)
            continue
        with open(marker, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "since": _iso_now()}, f)
        if not _lock_live(seed_lock, LOCK_STALE_SEC):
            return marker
        # A writer grabbed seed.lock in the window before our marker landed: back off and retry.
        try:
            os.remove(marker)
        except OSError:
            pass
        if time.time() >= deadline:
            return None
        time.sleep(0.5)


def _unregister_reader(marker):
    if not marker:
        return
    try:
        os.remove(marker)
    except OSError:
        pass


def _cleanup_old_dirs(seed_root, prefix):
    if not os.path.isdir(seed_root):
        return
    for name in os.listdir(seed_root):
        if not name.startswith(prefix):
            continue
        # For staging-<pid>, skip if the owning PID is still alive.
        if prefix == "staging-":
            try:
                owner = int(name[len(prefix):].split("-")[0])
                if _pid_alive(owner):
                    continue
            except ValueError:
                pass
        shutil.rmtree(os.path.join(seed_root, name), ignore_errors=True)


SEED_ROOT_FILES = (".rustc_info.json", "CACHEDIR.TAG")

# T-5561: a hard link is one file under two names, so a tree may share a warm-cache file with the seed only if every
# tool that writes that path replaces it (temp and rename, or delete and create) and never writes into it. Measured
# with rustc 1.99 (notes/T-5561.md): rlib/rmeta are renamed into place; in an incremental session the dep graph, query
# cache and work-product list are deleted before writing, and the .o/.rmeta work products are linked in after the old
# name is removed. Everything else is copied: cargo and build scripts rewrite fingerprints, build/ and .d files in
# place, rustc rewrites *.pre-lto.bc and thin-lto-past-keys.bin in place inside a session, and lock files must stay
# per tree. deps/*.rcgu.o are temporaries a killed build left (each rustc run names its own), never read again.
SEED_LINK_SUFFIXES = (".rlib", ".rmeta", ".o")
SEED_LINK_SESSION_FILES = ("dep-graph.bin", "query-cache.bin", "work-products.bin")


def seed_file_action(parts):
    """'link', 'skip' or 'copy' for a warm-cache file, from its path parts below the copied folder."""
    name = parts[-1]
    if len(parts) >= 2 and parts[-2] == "deps":
        if name.endswith(".rcgu.o"):
            return "skip"
        if name.endswith((".rlib", ".rmeta")):
            return "link"
    if len(parts) >= 4 and parts[-4] == "incremental" and (
            name in SEED_LINK_SESSION_FILES or name.endswith((".o", ".rmeta"))):
        return "link"
    return "copy"


def _link_seed_files(src, dst):
    """After robocopy (which leaves out every name a link could apply to), links or copies the rest of src into dst
    by seed_file_action. Returns (bytes linked, files that could be neither linked nor copied)."""
    linked = failed = 0
    for dirpath, _, files in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        parts = [] if rel == "." else rel.split(os.sep)
        for name in files:
            action = seed_file_action(parts + [name])
            if action == "skip":
                continue
            s = os.path.join(dirpath, name)
            d = os.path.join(dst, *parts, name)
            if os.path.exists(d):
                continue
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if action == "link":
                try:
                    os.link(s, d)
                    linked += os.path.getsize(d)
                    continue
                except OSError:
                    pass   # another volume or the link limit: a copy is always safe
            try:
                shutil.copy2(s, d)
            except OSError:
                failed += 1
    return linked, failed


def seed_parts(wasm):
    """What the warm copy takes from _seed/target: (name, is_dir) pairs. The agent profile and the root files cargo wants;
    the WASM folder only when the tree builds WASM; never debug/."""
    parts = [(n, False) for n in SEED_ROOT_FILES] + [("agent", True)]
    if wasm:
        parts.append(("wasm32-unknown-unknown", True))
    return parts


def touch_crate_roots(sim):
    """Makes cargo run build.rs and compile the sim crate again: it compares timestamps only, so output copied from another
    tree passes for this one's when this tree's sources are older."""
    for root in ("build.rs", "src/lib.rs"):
        os.utime(os.path.join(sim, root))


def seed_target(wasm=False):
    """Copies the warm Rust target's parts (seed_parts) into a tree that has not built them yet (a main-tree run, or a tree
    with its own, is left alone), hard-linking the files seed_file_action allows."""
    trees = os.path.dirname(TREE)
    if os.path.basename(trees) != ".tw-trees" or os.environ.get("TW_NO_SEED"):
        return
    maps = str(twpaths.maps())
    _, _, seed, stamp_file, seed_lock, _, readers_dir = seed_paths(maps)
    tgt = os.path.join(SIM, "target")
    if not os.path.isdir(seed):
        return
    have = [n for n, is_dir in seed_parts(wasm) if is_dir and os.path.exists(os.path.join(tgt, n))]
    if wasm and "wasm32-unknown-unknown" in have or not wasm and "agent" in have:
        return
    if not shutil.which("robocopy"):
        return
    free_gb = free_disk_gb(trees)
    if free_gb < SEED_EMERGENCY_FREE_GB:
        print(f"skipping warm Rust cache copy: only {free_gb:.1f} GB free (< {SEED_EMERGENCY_FREE_GB:.0f} GB)", file=sys.stderr)
        return
    if free_gb < SEED_MIN_FREE_GB:
        print(f"note: only {free_gb:.1f} GB free (< {SEED_MIN_FREE_GB:.0f} GB guard)", file=sys.stderr)
    marker = _register_reader(readers_dir, seed_lock, wait_sec=60.0)
    if marker is None:
        print("warm Rust cache is busy being swapped; building without it", file=sys.stderr)
        return
    try:
        if not os.path.isdir(seed):
            return
        t0 = time.time()
        os.makedirs(tgt, exist_ok=True)
        touch_crate_roots(SIM)   # before the copy: one cut short is still never trusted
        rc = 0
        linked = 0
        no_robocopy = ["*" + s for s in SEED_LINK_SUFFIXES] + list(SEED_LINK_SESSION_FILES)
        for name, is_dir in seed_parts(wasm):
            src = os.path.join(seed, name)
            if not os.path.exists(src) or os.path.exists(os.path.join(tgt, name)):
                continue
            if is_dir:
                rc = max(rc, subprocess.call(
                    ["robocopy", src, os.path.join(tgt, name), "/E", "/MT:8", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/NC", "/NS",
                     "/XF"] + no_robocopy,
                    creationflags=CREATE_NO_WINDOW,
                ))
                got, failed = _link_seed_files(src, os.path.join(tgt, name))
                linked += got
                if failed:
                    rc = max(rc, 8)
            else:
                shutil.copy2(src, os.path.join(tgt, name))
        if rc >= 8:
            print("the warm Rust cache could not be copied; building from nothing (several minutes)", file=sys.stderr)
        else:
            print(f"warm Rust cache copied in {round(time.time() - t0)} s ({linked / 1e9:.1f} GB of it shared with the seed by hard link)")
            master_sim, _ = master_sim_info(maps)
            st = read_seed_stamp(stamp_file)
            if master_sim and (not st or st.get("sim") != master_sim):
                print("note: warm Rust cache is behind master's sim/ (refresh: python trainworld/tools/agent_cargo.py warm-seed)")
    finally:
        _unregister_reader(marker)


PROFILE_VERBS = ("build", "b", "check", "c", "test", "t", "run", "r", "bench", "clippy", "doc", "d")


def cargo_passthrough_args(rest):
    """The passthrough's arguments with the agent profile added to a build-like command that names no profile (so no debug/ gets built)."""
    if not rest or rest[0] not in PROFILE_VERBS:
        return list(rest)
    args = rest[1:]
    if any(a in ("--release", "-r") or a == "--profile" or a.startswith("--profile=") for a in args):
        return list(rest)
    return [rest[0], "--profile", "agent"] + list(args)


# A worker compiles and inspects; running code, other profiles and other build folders are the orchestrator's (T-5743).
# Tests run only through `test`, which keeps the rerun limit and the "Before rerun" note.
WORKER_VERBS = ("build", "check", "test", "clippy", "tree", "metadata")
WORKER_REFUSED_FLAGS = ("--target-dir", "--out-dir", "--artifact-dir", "--manifest-path", "--config", "--release")
_LINT_LEVELS = ("-D", "-W", "-A", "-F")


def worker_refusal(verb, args):
    """Why a worker run may not run `cargo <verb> <args>`, or None."""
    if verb not in WORKER_VERBS:
        return f"a worker runs cargo {' | '.join(WORKER_VERBS)} only (tests: agent_cargo.py test), not cargo {verb}"
    before, after = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    for i, a in enumerate(before):
        flag = a.split("=", 1)[0]
        if flag in WORKER_REFUSED_FLAGS or (a.startswith("-") and not a.startswith("--") and ("r" in a or "C" in a)):
            return f"{a}: a worker builds in its own target folder with the agent profile (no -r/-C or {', '.join(WORKER_REFUSED_FLAGS)})"
        if flag == "--profile" and (a.split("=", 1)[1] if "=" in a else (before[i + 1] if i + 1 < len(before) else "")) != "agent":
            return "a worker builds with --profile agent only"
    if verb == "test" and "--no-run" not in before:
        return "a worker's cargo test compiles only: add --no-run before -- (agent_cargo.py test runs them)"
    # clippy hands what follows -- to the compiler, where -C linker=... would run a program: lint levels only
    if verb == "clippy" and not all(w[:2] in _LINT_LEVELS or (i and after[i - 1] in _LINT_LEVELS)
                                    for i, w in enumerate(after)):
        return "cargo clippy takes only lint levels after -- (-D|-W|-A|-F <lint>)"
    return None


def worker_main_refusal(cmd, rest, tree=None):
    """Why a worker run may not run `agent_cargo.py [--tree] <cmd> <rest>`, or None: --tree names the worker's own tree
    only (TW_WORKER_TREE, else the one this file is in), no warm-seed (the seed every tree shares), and the cargo
    arguments `check` and `cargo` pass on by worker_refusal."""
    if cmd == "sim-tree":
        return None
    own = twpaths.worker_tree() or FILE_TREE
    if tree and os.path.normcase(os.path.realpath(tree)) != os.path.normcase(os.path.realpath(own)):
        return "a worker builds only its own tree (no --tree <other>)"
    if cmd == "warm-seed":
        return "warm-seed refreshes the seed every tree shares; the orchestrator runs it"
    if cmd == "landing-wasm":
        return "only the landing builds the main tree's WASM"
    if cmd in ("wasm", "figures") and twpaths.worker_diagnosis():
        return f"a diagnosis cannot run {cmd} with temporary changes in the builder's tree"
    if cmd == "check":
        return worker_refusal("check", rest)
    if cmd == "cargo":
        return worker_refusal(rest[0], rest[1:]) if rest else "cargo needs a command"
    return None


def cargo_exe(env):
    """cargo by its full path on the build's PATH, run without a shell, so no argument can start another command."""
    exe = shutil.which("cargo", path=env.get("PATH"))
    if not exe:
        sys.exit("cargo not found on PATH")
    return exe


def sim_tree():
    """The git hash sim/ would have if committed as it is now (what agent-tree.mjs compares with the sim/ it lands on), or None."""
    tmp = tempfile.mkdtemp(prefix="simtree-")
    env = dict(os.environ, GIT_INDEX_FILE=os.path.join(tmp, "index"))
    try:
        for args in (["read-tree", "HEAD"], ["add", "-A", "--", "trainworld/sim"]):
            subprocess.run(["git", "-C", TREE] + args, env=env, check=True, capture_output=True, creationflags=CREATE_NO_WINDOW)
        out = subprocess.run(["git", "-C", TREE, "write-tree", "--prefix=trainworld/sim"], env=env, check=True,
                             capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def git_dir():
    try:
        out = subprocess.run(
            ["git", "-C", TREE, "rev-parse", "--absolute-git-dir"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


def stamp_paths(name):
    """Where stamp `name` is kept: the tree's git dir (never copied to another tree, never committed), then gitignored
    sim/target/ when .git/worktrees is not writable (e.g. a sandbox)."""
    gd = git_dir()
    return ([os.path.join(gd, name)] if gd else []) + [os.path.join(SIM, "target", name)]


def write_stamp(name, sim_hash):
    """Write the passing sim/ hash to the first stamp path that takes it."""
    if not sim_hash:
        return False
    errs = []
    for p in stamp_paths(name):
        try:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(sim_hash + "\n")
            if errs:
                print(f"note: could not write {'; '.join(errs)}; wrote {p}", file=sys.stderr)
            return True
        except OSError as e:
            errs.append(f"{p} ({e})")
    print(f"warning: the run passed, but could not write its {name} stamp to {' or '.join(errs)}", file=sys.stderr)
    return False


def stamp_matches(name, now):
    """True when stamp `name` holds the sim/ hash `now`."""
    for p in stamp_paths(name):
        try:
            with open(p, encoding="utf-8") as f:
                if f.read().strip() == now:
                    return True
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"warning: could not read {p} ({e})", file=sys.stderr)
    return False


def checked():
    """T-5755: exit 0 when sim/ is as on the merge-base or the last passing `check` ran on it as it is now; else exit 1
    saying what to run (a worker's runner hands that to the worker instead of taking its report)."""
    if sim_changed_files() == []:
        return 0
    now = sim_tree()
    if now and stamp_matches(CHECKED, now):
        return 0
    print("trainworld/sim/ changed since its last passing compile check. Run\n"
          "  venv/Scripts/python.exe trainworld/tools/agent_cargo.py check\n"
          "and fix what it finds (or undo the sim/ change you don't keep), then report again.")
    return 1


def master_game_json():
    """T-5046: master's committed app/src/game/*.json in the tree's target folder (re-written only when master's changed); returns the folder.
    A tree's own copies are the main tree's uncommitted world-run json, so figures run on them drift from master's stored ones."""
    rel = "trainworld/app/src/game"
    ref = subprocess.run(["git", "-C", TREE, "rev-parse", f"master:{rel}"], check=True, capture_output=True, text=True).stdout.strip()
    out = os.path.join(SIM, "target", "master-game-json")
    stamp = os.path.join(out, ".tree")
    try:
        with open(stamp) as f:
            if f.read().strip() == ref:
                return out
    except OSError:
        pass
    os.makedirs(out, exist_ok=True)
    names = subprocess.run(["git", "-C", TREE, "ls-tree", "--name-only", f"master:{rel}"], check=True, capture_output=True, text=True).stdout.split()
    for n in (n for n in names if n.endswith(".json")):
        data = subprocess.run(["git", "-C", TREE, "show", f"master:{rel}/{n}"], check=True, capture_output=True).stdout
        with open(os.path.join(out, n), "wb") as f:
            f.write(data)
    with open(stamp, "w") as f:
        f.write(ref + "\n")
    return out


FIGURE_FILE_FLAGS = ("--lines", "--meta", "--save", "--snapshot")


def player_figures(name):
    """`figures --player typical|big`: the flags that run demand_mem on that players' save (checks/player-saves.json), its
    zones fine and no market. The network goes in sim/target/figures-<name>.net."""
    with open(os.path.join(TREE, "trainworld", "checks", "player-saves.json"), encoding="utf-8") as f:
        saves = json.load(f)
    if name not in saves:
        raise SystemExit(f"agent_cargo.py figures --player: {' or '.join(saves)}, not {name}")
    art = Path(twpaths.maps()) / "artifacts" / "trainworld"
    kept, source = art / "perfbench" / "saves" / saves[name]["file"], art / saves[name]["from"]
    raw = gzip.decompress((kept if kept.exists() else source).read_bytes())
    end = 8 + int.from_bytes(raw[4:8], "little")
    header = json.loads(raw[8:end])
    net = os.path.join(SIM, "target", f"figures-{name}.net")
    os.makedirs(os.path.dirname(net), exist_ok=True)
    with open(net, "wb") as f:
        f.write(raw[end:])
    return ["--save", net, "--save-level", str(header.get("level", 0)), "--zones", ",".join(header["opened"]),
            "--net", header["opened"][0], "--market", ","]


def figure_args(argv):
    """demand_mem runs in trainworld/sim, so a relative FILE is made absolute from where `figures` was run. Its --lines
    and --meta files are written by Rust, outside the venv's write guard, so the guard's rule is asked here."""
    if "--player" in argv:
        i = argv.index("--player")
        argv = argv[:i] + player_figures("".join(argv[i + 1:i + 2])) + argv[i + 2:]
    out, roots = list(argv), twpaths.writable()
    for i, a in enumerate(argv[:-1]):
        if a in FIGURE_FILE_FLAGS and not argv[i + 1].startswith("--"):
            out[i + 1] = os.path.abspath(argv[i + 1])
            why = roots and a in ("--lines", "--meta") and twpaths.refusal("open", (out[i + 1], "w", os.O_WRONLY), roots)
            if why:
                raise SystemExit(f"agent_cargo.py figures: {why}")
    return out


def claim(name, *, landing=False):
    limits = ["--min", "1", "--timeout", "10"] if landing else ["--min", "2"]
    r = subprocess.run([sys.executable, MAPS_CORES, "claim", str(WANT), name, "--pid", str(os.getpid()), *limits, "Rust build"],
                       stdout=subprocess.PIPE, text=True, creationflags=CREATE_NO_WINDOW)
    if r.returncode:
        if landing:
            print("no core grant for the landing; rebuilding with one job", file=sys.stderr)
            return 0
        sys.exit("no cores from the ledger (see above); not building")
    last = (r.stdout.strip().splitlines() or ["1"])[-1]
    try:
        return max(1, min(WANT, int(last.split()[0])))
    except ValueError:
        return 1


_BIN_TEST_ATTR = re.compile(r"#\[\s*(?:test|cfg\(\s*test\s*\))\s*\]")


def bin_tests(sim=None):
    """Sorted paths (relative to sim/) of .rs files under src/bin/ containing #[test] or #[cfg(test)]."""
    root = Path(sim or SIM)
    bin_dir = root / "src" / "bin"
    if not bin_dir.is_dir():
        return []
    found = []
    for p in sorted(bin_dir.rglob("*.rs")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _BIN_TEST_ATTR.search(text):
            found.append(p.relative_to(root).as_posix())
    return found


def still_on(sim_hash):
    """Whether sim/ is as it was when a run began: a landing or an edit during the run mixes two versions in one result."""
    if sim_hash and sim_tree() == sim_hash:
        return True
    print("result not recorded: trainworld/sim/ changed during the run, or could not be hashed", file=sys.stderr)
    return False


def compile_check(extra_args=()):
    """Only a complete pass certifies the sim/ hash taken before the checks started."""
    bad = bin_tests()
    if bad:
        print(
            f"{', '.join(bad)}: tests live only in the lib; move the tested code into a lib module "
            "(as demand/joint_balance.rs) and its tests with it",
            file=sys.stderr,
        )
        return 2
    checked_on = None if extra_args else sim_tree()
    if checked_on and stamp_matches(CHECKED, checked_on):
        print("compile check already passed on this sim/")
        return 0
    env = _cargo_env(CHECK_JOBS)
    with progress.Progress("cargo check", len(CHECKS)) as status:
        for extra in CHECKS:
            status.step(" ".join(extra))
            rc = subprocess.call([cargo_exe(env), "check", "--profile", "agent"] + extra + list(extra_args), cwd=SIM, env=env)
            if rc:
                return rc
    if checked_on and still_on(checked_on):
        write_stamp(CHECKED, checked_on)
    return 0


def _find_lld_link():
    # rustup ships lld with every msvc toolchain; it links the test binary much faster than link.exe. Point cargo
    # at rust-lld.exe itself: rustc passes "-flavor link" to any lld, which gcc-ld/lld-link.exe and LLVM's
    # lld-link treat as an input file.
    if os.name != "nt":
        return None
    tail = os.path.join("lib", "rustlib", "x86_64-pc-windows-msvc", "bin", "rust-lld.exe")
    home = os.environ.get("RUSTUP_HOME") or os.path.join(os.path.expanduser("~"), ".rustup")
    try:
        names = sorted(os.listdir(os.path.join(home, "toolchains")), key=lambda n: (not n.startswith("stable-"), n))
    except OSError:
        return None
    for name in names:
        path = os.path.join(home, "toolchains", name, tail)
        if os.path.isfile(path):
            return path
    return None


def _cargo_env(jobs, target_dir=None):
    # wasm-pack's wasm-opt, rayon pools and Rust test binaries otherwise take every core, outside the claim.
    # Avoid RUSTFLAGS/-C codegen-units here: changing RUSTFLAGS alters Cargo fingerprints and invalidates
    # .tw-trees/_seed/target whenever claimed cores vary (2 vs 3). So rustc's LLVM
    # threads and link.exe may use more than the claim, on the job cores only (win_pin.pin_self).
    s = str(jobs)
    env = dict(os.environ, CARGO_BUILD_JOBS=s, BINARYEN_CORES=s, RAYON_NUM_THREADS=s, RUST_TEST_THREADS=s)
    twpaths.dedupe_path(env, os.path.join(os.environ.get("USERPROFILE", ""), ".cargo", "bin"))
    if target_dir:
        env["CARGO_TARGET_DIR"] = target_dir
    # Host target only, so wasm builds and RUSTFLAGS (the seed's fingerprints) are untouched. TW_NO_LLD=1 opts out.
    linker_var = "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"
    if os.environ.get("TW_NO_LLD") != "1" and not env.get(linker_var):
        lld = _find_lld_link()
        if lld:
            env[linker_var] = lld
    return env


def incremental_dir(target=None, profile="agent", env=None):
    """Path to the incremental cache directory for a native or cross-target cargo build."""
    target_root = (env or {}).get("CARGO_TARGET_DIR") or os.path.join(SIM, "target")
    parts = [target_root]
    if target:
        parts.append(target)
    parts.extend([profile, "incremental"])
    return os.path.join(*parts)


def _is_corrupt_incremental(output):
    """True when linker output indicates a corrupt incremental cache (LNK1120, undefined symbol, or .rcgu.o error)."""
    if not output:
        return False
    if "LNK1120" in output or "error: undefined symbol:" in output:
        return True
    return ("rust-lld" in output or "lld-link" in output) and ("undefined symbol:" in output or ".rcgu.o" in output)


class TestTiming:
    def __init__(self):
        self.compile_s = self.run_s = 0.0

    def start(self):
        self.started = time.monotonic()
        self.running = None

    def finish(self):
        end = time.monotonic()
        split = end if self.running is None else self.running
        self.compile_s += split - self.started
        self.run_s += end - split


def cargo_progress(timing=None):
    crates = total = tests = failed = 0

    def parse(line):
        nonlocal crates, total, tests, failed
        if timing is not None and timing.running is None and line.lstrip().startswith("Running "):
            timing.running = time.monotonic()
        if line.lstrip().startswith("Compiling "):
            crates += 1
            return f"compiling, {crates} crate{'s' if crates != 1 else ''}"
        if match := re.match(r"running (\d+) tests?\b", line):
            total, tests, failed = int(match[1]), 0, 0
        elif match := re.match(r"test .+ \.\.\. (ok|FAILED|ignored)\b", line):
            tests += 1
            failed += match[1] == "FAILED"
        else:
            return None
        return f"tests {tests} of {total}, {failed} failed"

    return parse


# A worker killed mid-link leaves target[/<target>]/<profile>/incremental half-written and the next link dies with
# LNK1120 (link.exe) or rust-lld/lld-link undefined-symbol / .rcgu.o errors. Clearing just that folder fixes it;
# one retry, so a real unresolved external still fails.
def run_cargo_captured(cmd, env, sh, *, cwd=None, target=None, profile="agent", log=None, echo=False, timing=None):
    run_cwd = SIM if cwd is None else cwd
    def once():
        return progress.run_child(cmd, cwd=run_cwd, env=env, shell=sh, log=log, echo=echo, parse=cargo_progress(timing))
    proc = once()
    inc = incremental_dir(target=target, profile=profile, env=env)
    out = proc.stdout or ""
    if proc.returncode and _is_corrupt_incremental(out) and os.path.isdir(inc):
        rel = "/".join(["target"] + ([target] if target else []) + [profile, "incremental"])
        print(f"unresolved symbols (corrupt incremental cache): removed {rel}, retrying once")
        shutil.rmtree(inc, ignore_errors=True)
        again = once()
        again.stdout = out + "\n" + (again.stdout or "")
        return again
    return proc


# Invariant: tests live only in the lib (compile_check refuses #[test]/#[cfg(test)] under src/bin/), so --lib runs
# every test without linking zero-test bins or doctests; `check` still compiles bins.
def _test_cmd(extra, jobs, cargo_args=(), harness=()):
    extra = list(extra)
    for a in ["--lib", *cargo_args]:
        if a not in extra:
            extra.append(a)
    return ["cargo", "test", "--profile", "agent"] + extra + ["--", f"--test-threads={jobs}"] + list(harness)


def sim_changed_files(tree=None, base_ref="master"):
    """Changed and untracked paths under trainworld/sim/ vs merge-base(base_ref, HEAD), or None if git fails."""
    root = tree or TREE
    try:
        base = subprocess.run(
            ["git", "-C", root, "merge-base", base_ref, "HEAD"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout.strip()
        if not base:
            return None
        diff = subprocess.run(
            ["git", "-C", root, "-c", "core.quotepath=false", "diff", "--name-only", base, "--", "trainworld/sim"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout
        untracked = subprocess.run(
            ["git", "-C", root, "-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard", "--", "trainworld/sim"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    files = set()
    for out in (diff, untracked):
        for line in out.splitlines():
            p = line.strip().replace("\\", "/")
            if p:
                files.add(p)
    return sorted(files)


def demand_files_touched(paths):
    """True when any changed path touches DEMAND_PATHS (or when paths is None, fail-safe)."""
    if paths is None:
        return True
    for raw in paths:
        p = raw.strip().replace("\\", "/").lstrip("./")
        if any(p == d or p.startswith(d + "/") for d in DEMAND_PATHS):
            return True
    return False


# Test names only: cargo runs through cmd.exe on Windows (shell=True), so anything else could chain a command.
_TEST_NAME = re.compile(r"[A-Za-z0-9_:]+")


_HARNESS_FLAGS = ("--nocapture", "--exact", "--ignored", "--include-ignored", "--show-output")
_NARROW_FLAGS = ("--skip", "--exact", "--ignored")
# `mod name;` with its attributes (a #[path] among them) on the lines before or the same line
_MOD_DECL = re.compile(r"^[ \t]*((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", re.M)
_PATH_ATTR = re.compile(r'#\[path\s*=\s*"([^"]+)"\]')
_TEST_ATTR = re.compile(r"^[ \t]*#\[\s*test\s*\]", re.M)


def sim_modules(src=None):
    """Return the file-to-module map under sim/src/ and the modules with tests anywhere in their subtree.
    A #[path] is relative to the declaring file's folder. Test names are `<module path>::<fn>`."""
    src = src or os.path.join(SIM, "src")
    out = {}
    tested = set()

    def walk(rel, modpath):
        if rel in out:
            return
        out[rel] = modpath
        try:
            with open(os.path.join(src, rel), encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            return
        if _TEST_ATTR.search(text):
            parent = modpath
            while parent and parent not in tested:
                tested.add(parent)
                parent = parent.rpartition("::")[0]
        here, stem = posixpath.split(rel)
        stem = stem[:-3]
        own = here if stem in ("lib", "mod") else posixpath.join(here, stem)
        for m in _MOD_DECL.finditer(text):
            path, name = _PATH_ATTR.search(m.group(1)), m.group(2)
            if path:
                child = posixpath.normpath(posixpath.join(here, path.group(1)))
            else:
                child = posixpath.join(own, name + ".rs")
                if not os.path.isfile(os.path.join(src, child)):
                    child = posixpath.join(own, name, "mod.rs")
            walk(child, f"{modpath}::{name}" if modpath else name)

    walk("lib.rs", "")
    return out, tested


def changed_test_filters(paths, modules=None):
    """Run each changed module or, when it lacks tests of its own, its nearest tested parent below demand or track.
    Include every `<name>_tests.rs`, but only local matches count as the module's own tests.
    None requests the full suite for shared, crate-wide or unmapped changes, or when git failed.
    The landing's full run covers dependents."""
    if paths is None:
        return None
    out = set()
    for raw in paths:
        p = raw.strip().replace("\\", "/")
        if not p.startswith("trainworld/sim/") or p.startswith("trainworld/sim/src/bin/"):
            continue   # bins hold no tests (compile_check refuses one)
        if not (p.startswith("trainworld/sim/src/") and p.endswith(".rs")):
            return None
        if modules is None:
            modules = sim_modules()
        files, tested = modules
        rel = p[len("trainworld/sim/src/"):]
        if rel.startswith("shared/") or not files.get(rel):
            return None
        module = files[rel]
        folder, name = posixpath.split(rel)
        tests = name[:-3] + "_tests.rs"
        matches = {m for f, m in files.items() if posixpath.basename(f) == tests}
        out.update(m + "::" for m in matches)
        local = {files.get(posixpath.join(folder, tests)), module.rpartition("::")[0] + "::tests::" + tests[:-3]}
        if rel.startswith(("demand/", "track/")) and not (matches & local & tested):
            while module not in tested and module.count("::") > 1:
                module = module.rpartition("::")[0]
        out.add(module + "::")
        if rel.startswith("track/") and (table := files.get("track/wasm/edit_table_tests.rs")):
            out.add(table + "::")
    if not all(_TEST_NAME.fullmatch(f) for f in out):
        return None
    return sorted(out)


def _test_name(a):
    if not _TEST_NAME.fullmatch(a or ""):
        raise ValueError(f"bad test filter {a!r}: use a test name or path fragment (letters, digits, _ and :: only)")
    return a


def parse_test_opts(argv):
    """Parse `agent_cargo.py test` options; returns (force_demand, verbose, cargo_args, harness_args, test_env) or raises ValueError.
    A run with test names or --lib runs those; without, test_plan picks the tests (--full is main's, like --force)."""
    force_demand = False
    verbose = False
    cargo_args = []
    harness = []
    test_env = {}
    after_sep = False
    it = iter(argv)
    for a in it:
        if a == "--" and not after_sep:
            after_sep = True
        elif a in _HARNESS_FLAGS:
            harness.append(a)
        elif a in ("--filter", "--skip"):
            val = _test_name(next(it, ""))
            harness += [val] if a == "--filter" else ["--skip", val]
        elif a.startswith(("--filter=", "--skip=")):
            flag, val = a.split("=", 1)
            harness += [_test_name(val)] if flag == "--filter" else ["--skip", _test_name(val)]
        elif after_sep:
            harness.append(_test_name(a))
        elif a == "--save":
            value = next(it, "")
            if not value or value.startswith("-"):
                raise ValueError("--save requires a path")
            tree, scratch = Path(TREE).resolve(), twpaths.scratch(TREE).resolve()
            save = Path(value).resolve()
            shared = any(folder.parent.parent == scratch.parent and folder.name == "fetched" for folder in save.parents)
            if tree not in save.parents and scratch not in save.parents and not shared:
                raise ValueError(f"--save must be inside the tree ({tree}), its scratch folder ({scratch}), "
                                 f"or a shared fetched folder ({scratch.parent / '<name>' / 'fetched'})")
            test_env["T6179_SAVE"] = str(save)
        elif a == "--secs":
            value = next(it, "")
            if not value.isascii() or not value.isdecimal() or not 1 <= int(value) < 2**64:
                raise ValueError("--secs requires a positive whole number of seconds")
            test_env["T6179_SECS"] = value
        elif a in ("--demand", "--all-features"):
            force_demand = True
        elif a in ("--verbose", "-v"):
            verbose = True
        elif a in ("-q", "--quiet"):
            verbose = False
        elif a == "--lib":
            if a not in cargo_args:
                cargo_args.append(a)
        elif a.startswith("-"):
            raise ValueError(
                f"unknown test option: {a} (use --demand, --all-features, --verbose/-v, -q/--quiet, --lib, a test name filter, "
                f"--save <path>, --secs N, --filter/--skip <name>, or {', '.join(_HARNESS_FLAGS)})"
            )
        else:
            harness.append(_test_name(a))
    return force_demand, verbose, cargo_args, harness, test_env


def test_plan(full, cargo_args, harness, changed):
    """(key, harness, full suite?) for a test run: names given -> those; --full, or a change that reaches every test ->
    the whole suite; else the changed modules' tests (key "(changed)", so its reruns count as one in rerun_gate)."""
    if [a for a in harness if a not in _HARNESS_FLAGS] or cargo_args:
        if full:
            raise ValueError("--full runs every test: give it no test names or --lib")
        return run_key(harness), harness, False
    filters = None if full else changed_test_filters(changed)
    if filters is None:
        return "(full)", harness, True
    return "(changed)", (harness + filters) if filters else None, False   # None: no test module changed, nothing to run


def parse_test_args(argv):
    """Parse `agent_cargo.py test` options; returns force_demand bool or raises ValueError."""
    return parse_test_opts(argv)[0]


_CARGO_WARN_SUMMARY = re.compile(r"^warning:\s+`[^`]+`\s+\([^)]+\)\s+generated\s+\d+\s+warnings?")


def summarize_test_output(output, rc):
    """Return compact summary for passing `cargo test` runs, or failure/compile details on non-zero exit."""
    lines = output.splitlines()
    warnings = sum(
        1 for line in lines if line.startswith("warning:") and not _CARGO_WARN_SUMMARY.match(line)
    )
    results = [line for line in lines if line.startswith("test result:")]
    if rc == 0:
        if not results:
            return output.rstrip()
        out = list(results)
        out.append(f"compiler warnings: {warnings}")
        return "\n".join(out)

    # Failure: keep every `failures:` block (panic output + failing test names + `test result: FAILED...`).
    kept = []
    in_failures = False
    for line in lines:
        if line.strip() == "failures:":
            in_failures = True
        if in_failures:
            kept.append(line)
            if line.startswith("test result:"):
                in_failures = False
    if not kept:
        return output.rstrip()
    return "\n".join(kept)


def test_suite(force_demand, changed_files):
    """Return (feature args, skip_note) for `agent_cargo.py test`. The demand build's tests include all of the plain
    one's (test_agent_cargo.py holds sim/src to that), so a run is one or the other."""
    if force_demand or demand_files_touched(changed_files):
        return (["--features", "demand"], None)
    return (
        [],
        "skipping --features demand tests (sim/src/demand, sim/src/shared and sim/Cargo.toml untouched; use --demand to run demand tests)",
    )


# Reruns of one test filter without a pass: a [spinning, automatic] message at the soft count, a refusal at the hard one. Runs
# older than the window, or by another worker run (TW_WORKER_RUN, set by gemini_agent.py and claude_agent.py), don't
# count, so a reused tree starts afresh. The worker's own nudge comes earlier, from note_refusal.
RERUN_SOFT = int(os.environ.get("TW_CARGO_RERUN_SOFT", "3"))
DIAGNOSIS_RUNS = 3
RERUN_HARD = int(os.environ.get("TW_CARGO_RERUN_HARD", "6"))
RERUN_WINDOW_MIN = 90
_FAILED_TEST = re.compile(r"^test (\S+) \.\.\. FAILED", re.M)
_TESTS_BEGAN = re.compile(r"^(?:running \d+ tests?$|test \S+ \.\.\. )", re.M)


def runs_log(sim=None):
    """One JSON line per `test` run, in the tree's gitignored target/ (rerun_gate reads it for its [spinning, automatic] message)."""
    return os.path.join(sim or SIM, "target", "agent-cargo-runs.jsonl")


def _test_lock(sim=None):
    return runs_log(sim) + ".lock"


FULL_RUN = "agent_cargo.py test --full"


def rust_claim(tree):
    return "rust-" + os.path.basename(tree)


def full_run(tree):
    lock = _test_lock(Path(tree) / "trainworld" / "sim")
    pid = _live_owner(lock, float("inf"), read_only=True, action=FULL_RUN)
    if pid and pid > 0:
        return f"{FULL_RUN} in {Path(tree).name} (pid {pid})"


def run_key(harness):
    """The test filter a run names, harness flags left out (--nocapture doesn't make it another run); "(full)" for none."""
    return " ".join(a for a in harness if a not in _HARNESS_FLAGS) or "(full)"


def read_runs(path):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    out.append(e)
    except OSError:
        pass
    return out


def run_covers(harness):
    """Name filters covered by a passing test run: [] for the whole suite, None when a narrowing flag is present."""
    if any(a in _NARROW_FLAGS for a in harness):
        return None
    return [a for a in harness if a not in _HARNESS_FLAGS]


def _key_words(key):
    if key in ("(full)", "(changed)"):
        return None
    words, it = [], iter(key.split())
    for w in it:
        if w == "--skip":
            next(it, None)
        else:
            words.append(w)
    return words or None


def _covers_all(entry):
    if "covers" not in entry:
        return entry.get("key") == "(full)"
    return entry["covers"] == []


def _pass_covers(entry, target):
    if entry.get("key") == target:
        return True
    if "covers" not in entry:
        return entry.get("key") == "(full)"
    cov = entry["covers"]
    if cov is None:
        return False
    if cov == []:
        return True
    words = _key_words(target)
    return bool(words) and all(any(p in w for p in cov) for w in words)


def log_run(path, key, rc, seconds, failed=None, refused=False, *, compile_s=None, run_s=None, covers=None):
    rec = {"at": _iso_now(), "t": round(time.time()), "key": key, "exit": rc, "duration_s": round(seconds, 1),
           "failed": failed, "pid": os.getpid(), "run": os.environ.get("TW_WORKER_RUN", ""),
           "covers": None if covers is None else list(covers)}
    if compile_s is not None:
        rec["compile_s"] = compile_s
    if run_s is not None:
        rec["run_s"] = run_s
    if refused:
        rec["refused"] = True
    if twpaths.worker_diagnosis():
        rec["diagnosis"] = True
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError as e:
        print(f"note: could not log the run to {path} ({e})", file=sys.stderr)


def streaks(entries, run, now=None):
    """{filter: its latest runs in a row without a pass} within one worker run (its TW_WORKER_RUN, "" outside a runner),
    counting back until a covering pass, a run older than RERUN_WINDOW_MIN, or another worker run."""
    now = time.time() if now is None else now
    counts, closed, passes = {}, set(), []
    for e in reversed(entries):
        k = e.get("key")
        if e.get("diagnosis") or not isinstance(k, str):
            continue
        if (e.get("run") or "") != run or now - (e.get("t") or 0) > RERUN_WINDOW_MIN * 60:
            closed.add(k)
            continue
        if e.get("exit") == 0:
            closed.add(k)
            passes.append(e)
            if _covers_all(e):
                break
            continue
        if k in closed or any(_pass_covers(p, k) for p in passes):
            closed.add(k)
            continue
        counts[k] = counts.get(k, 0) + 1
    return counts


def diagnosis_refusal(key, full, entries):
    if not twpaths.worker_diagnosis():
        return None
    if full or key in ("(full)", "(changed)") or not re.sub(r"--skip \S+", "", key).strip():
        return "Not run: a diagnosis requires an exact failing test path: agent_cargo.py test <full Rust test path>"
    run = os.environ.get("TW_WORKER_RUN", "")
    if sum(1 for e in entries if e.get("diagnosis") and e.get("run") == run and not e.get("refused")) >= DIAGNOSIS_RUNS:
        return f"Not run: a diagnosis has {DIAGNOSIS_RUNS} test runs. Report what they showed."
    return None


def rerun_gate(key, force=False, path=None):
    """(run number, refusal text or None) for the run about to start."""
    path = path or runs_log()
    n = streaks(read_runs(path), run=os.environ.get("TW_WORKER_RUN", "")).get(key, 0) + 1
    if n < RERUN_HARD or force:
        return n, None
    return n, (f"Not run: this would be run {n} of `agent_cargo.py test {key}` in a row without a pass (limit {RERUN_HARD}). "
               "The same tests failing again rarely pass on the next try, so more runs only cost time. "
               f"Before any rerun of it: write the failing tests, what you tried and the fixture or helper you lack in "
               f"trainworld/notes/{notes_name()}, then go on with the rest of your task (this filter starts again after a "
               f"pass or {RERUN_WINDOW_MIN} minutes), and say in your report what is left.")


# The worker's record of test runs, across filters and relaunches, lives in the tree's git dir (outside target/, which
# parking deletes, and not scoped to TW_WORKER_RUN); it goes when the tree does.
SORT_FAILS = 10      # a run failing more tests than this: its "Before rerun" note sorts them in a table (note_refusal)
_SORT_HEAD = ("cause", "count", "what to do")


def test_record():
    """The tree's record of test runs: its git dir, else artifacts/trainworld/agent-cargo/<tree>.jsonl (a sandbox that can't write it)."""
    gd = git_dir()
    if gd and os.access(gd, os.W_OK):
        return os.path.join(gd, "tw-test-record.jsonl")
    return os.path.join(str(twpaths.maps()), "artifacts", "trainworld", "agent-cargo", os.path.basename(TREE) + ".jsonl")


def append_record(path, rec):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError as e:
        print(f"note: could not write the test record {path} ({e})", file=sys.stderr)


def notes_name():
    return (os.environ.get("TW_WORKER_TASK") or "T-xxxx") + ".md"


def has_sort_table(text):
    """A markdown table whose header names cause, count and what to do, with at least one row."""
    lines = (text or "").splitlines()
    for i in range(len(lines) - 2):
        head = lines[i].strip()
        if not head.startswith("|"):
            continue
        cells = [c.strip().lower() for c in head.strip("|").split("|")]
        if all(any(h in c for c in cells) for h in _SORT_HEAD) and re.match(r"^\s*\|?\s*:?-{3,}", lines[i + 1]) \
                and lines[i + 2].strip().startswith("|"):
            return True
    return False


_RERUN_HEAD = re.compile(r"^(#+)\s*Before rerun\b", re.I)


def rerun_sections(text):
    """The notes' "Before rerun" sections in order, each from its heading to the next heading as high or higher."""
    out, cur, level = [], None, 0
    for line in (text or "").splitlines():
        h = re.match(r"^(#+)\s", line)
        if h and cur is not None and len(h.group(1)) <= level:
            out.append("\n".join(cur).strip())
            cur = None
        m = _RERUN_HEAD.match(line)
        if m:
            cur, level = [line], len(m.group(1))
        elif cur is not None:
            cur.append(line)
    if cur is not None:
        out.append("\n".join(cur).strip())
    return out


def notes_text():
    """The worker's notes/<task>.md, or None outside a worker run with a task (no note is asked for there)."""
    if not os.environ.get("TW_WORKER_TASK"):
        return None
    try:
        with open(os.path.join(TREE, "trainworld", "notes", notes_name()), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def note_refusal(entries, text):
    """Refusal text when the last run failed tests and the notes have no "Before rerun" section written since it (with
    the cause table when it failed more than SORT_FAILS); the runner copies those sections into the report."""
    last = next((e for e in reversed(entries) if not e.get("refused")), None)
    if text is None or not last or last.get("exit") in (0, None) or not last.get("failed_n"):
        return None
    sections = rerun_sections(text)
    big = last["failed_n"] > SORT_FAILS
    if len(sections) > (last.get("notes_reruns") or 0) and (not big or has_sort_table(sections[-1])):
        return None
    note = "trainworld/notes/" + notes_name()
    names = last.get("failed") or []
    shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    n = len(sections) + 1
    out = [f"Not run: the last run (at {last.get('at')}) had {last['failed_n']} failing test(s): {shown}.",
           'Follow trainworld/CLAUDE.md "A failing test".',
           f"Before rerunning, add a short section to {note}:",
           f"## Before rerun {n}",
           "- what you think is wrong now (a guess is fine: it is your current reading, not a verdict)",
           "- what you changed since that run"]
    if big:
        out.append(f"It failed more than {SORT_FAILS} tests, so sort them in that section by cause from target/agent-test.log: "
                   "a table with the columns cause | count | what to do, one row per cause.")
    out.append("The orchestrator reads these sections with your report.")
    return "\n".join(out)


def parse_wasm_args(argv):
    """Parse `agent_cargo.py wasm` options; returns force_demand bool or raises ValueError."""
    force_demand = False
    for a in argv:
        if a in ("--demand", "--all", "--all-features"):
            force_demand = True
        else:
            raise ValueError(f"unknown wasm option: {a} (use --demand or --all to build both WASM modules)")
    return force_demand


def demand_wasm_fresh(tree=None, app_dir=None, base_ref="master"):
    """True when app/src/wasm/demand/ exists and is at least as new as merge-base's last demand/Cargo.toml commit."""
    root = tree or TREE
    app = app_dir or APP
    wasm_bin = os.path.join(app, "src", "wasm", "demand", "sim_bg.wasm")
    wasm_dts = os.path.join(app, "src", "wasm", "demand", "sim.d.ts")
    try:
        bin_mtime = os.stat(wasm_bin).st_mtime
        os.stat(wasm_dts)
    except OSError:
        return False
    try:
        base = subprocess.run(
            ["git", "-C", root, "merge-base", base_ref, "HEAD"],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout.strip()
        if not base:
            return False
        ts_out = subprocess.run(
            ["git", "-C", root, "log", "-1", "--format=%ct", base, "--", *DEMAND_PATHS],
            check=True, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
        ).stdout.strip()
        if not ts_out:
            return False
        return bin_mtime >= float(ts_out)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return False


def wasm_script(force_demand, changed_files, demand_fresh):
    """Return (npm_script, skip_note) for `agent_cargo.py wasm`."""
    if force_demand or demand_files_touched(changed_files) or not demand_fresh:
        return ("wasm:agent", None)
    return (
        "wasm:agent:track",
        "skipping demand WASM build (sim/src/demand, sim/src/shared and sim/Cargo.toml untouched; use --demand to build both)",
    )


def wasm_current():
    """Whether both modules in app/src/wasm are of the sim/ and the other build inputs as they are now."""
    import snap_wasm   # it imports this module at its top
    wasm = os.path.join(APP, "src", "wasm")
    root = os.path.join(TREE, "trainworld")
    inputs = [p for p in snap_wasm.INPUTS if not p.startswith("sim/")]
    try:
        stamp = os.path.join(wasm, ".sim-tree")
        with open(stamp, encoding="utf-8") as f:
            stamped_sim = f.read().strip()
        stamped = os.path.getmtime(stamp)
        built = min(os.path.getmtime(os.path.join(wasm, m, "sim_bg.wasm")) for m in ("track", "demand"))
        if stamped_sim != sim_tree():
            return False

        def git_out(*args):
            return subprocess.run(["git", "-C", root, *args], check=True, capture_output=True, text=True,
                                  creationflags=CREATE_NO_WINDOW).stdout.strip()

        for rel in inputs:
            written = os.path.getmtime(os.path.join(root, rel))
            # A checkout gives an unchanged file a new mtime, and a copy of the modules keeps their old one:
            # a committed input is as old as its commit, unless written here since the stamp.
            changed = written if git_out("status", "--porcelain", "--", rel) else float(git_out("log", "-1", "--format=%ct", "--", rel))
            if written > stamped or changed > built:
                return False
    except (OSError, ValueError, subprocess.CalledProcessError):
        return False
    return True


def warm_seed(argv):
    """Refresh .tw-trees/_seed/target to match master's sim/ safely (concurrency-safe, 60 GB disk guard)."""
    win_pin.pin_self()
    force = False
    bg = False
    dry = False
    for a in argv:
        if a == "--force":
            force = True
        elif a == "--bg":
            bg = True
        elif a == "--dry-run":
            dry = True
        else:
            print(f"unknown warm-seed option: {a}", file=sys.stderr)
            return 2

    maps = str(twpaths.maps())
    main_sim = os.path.join(maps, "trainworld", "sim")
    if not os.path.isdir(main_sim):
        print(f"skipping _seed refresh: no {main_sim}", file=sys.stderr)
        return 0
    _, seed_root, seed_dir, stamp_file, seed_lock, warm_lock, readers_dir = seed_paths(maps)
    master_sim, master_commit = master_sim_info(maps)
    if not master_sim:
        print("skipping _seed refresh: could not read master:trainworld/sim", file=sys.stderr)
        return 0
    st = read_seed_stamp(stamp_file)
    has_agent = os.path.isdir(os.path.join(seed_dir, "agent"))
    has_wasm = os.path.isdir(os.path.join(seed_dir, "wasm32-unknown-unknown", "agent"))
    fresh = bool(has_agent and has_wasm and st and st.get("sim") == master_sim)
    sim_dirty = bool(subprocess.run(
        ["git", "-C", maps, "status", "--porcelain", "--", "trainworld/sim"],
        capture_output=True, text=True, creationflags=CREATE_NO_WINDOW,
    ).stdout.strip())
    free_gb = free_disk_gb(maps)
    warm_busy = _lock_live(warm_lock, LOCK_STALE_SEC)

    if dry:
        stamp_sim = (st or {}).get("sim") or "(none)"
        print(f"master sim:  {master_sim[:12]} ({master_commit})")
        print(f"_seed stamp: {stamp_sim[:12] if stamp_sim != '(none)' else stamp_sim} (agent={has_agent}, wasm={has_wasm}, fresh={fresh})")
        print(f"free disk:   {free_gb:.1f} GB (guard >= {SEED_MIN_FREE_GB:.0f} GB)")
        print(f"main sim/:   {'dirty' if sim_dirty else 'clean'}")
        print(f"warm.lock:   {'busy' if warm_busy else 'free'}")
        if not force and fresh:
            print("action:      skip (already fresh for master's sim/)")
        elif sim_dirty:
            print("action:      skip (main tree has uncommitted edits in trainworld/sim/)")
        elif free_gb < SEED_MIN_FREE_GB:
            print(f"action:      skip (free disk {free_gb:.1f} GB < {SEED_MIN_FREE_GB:.0f} GB guard)")
        elif warm_busy:
            print("action:      skip (another warm-seed refresh is already running)")
        else:
            print(f"action:      would refresh _seed/target for master {master_commit}" + (" (background)" if bg else ""))
        return 0

    if not force and fresh:
        print(f"_seed is already fresh for master's sim/ ({master_commit})")
        return 0
    if sim_dirty:
        print("skipping _seed refresh: main tree has uncommitted edits in trainworld/sim/")
        return 0
    if free_gb < SEED_MIN_FREE_GB:
        print(f"skipping _seed refresh: only {free_gb:.1f} GB free (< {SEED_MIN_FREE_GB:.0f} GB guard)")
        return 0
    if warm_busy:
        print("_seed refresh already running")
        return 0

    if bg:
        art_dir = os.path.join(maps, "artifacts", "trainworld")
        log_dir = art_dir if os.path.isdir(art_dir) else seed_root
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "warm-seed.log")
        cmd = [sys.executable, os.path.abspath(__file__), "warm-seed"] + (["--force"] if force else [])
        out = open(log_path, "w", encoding="utf-8")
        # CREATE_NO_WINDOW, not DETACHED_PROCESS: avoids visible console windows on Windows (her 11-25).
        flags = (CREATE_NO_WINDOW | 0x200 | 0x01000000) if os.name == "nt" else 0
        kw = dict(cwd=maps, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, close_fds=True)
        try:
            if os.name == "nt":
                subprocess.Popen(cmd, creationflags=flags, **kw)
            else:
                subprocess.Popen(cmd, start_new_session=True, **kw)
        except OSError:
            if os.name == "nt":
                subprocess.Popen(cmd, creationflags=flags & ~0x01000000, **kw)
            else:
                raise
        finally:
            out.close()
        print(f"started background _seed warm-cache refresh for master {master_commit} (log: {log_path})")
        return 0

    if not _acquire_lock(warm_lock, "warm-seed", wait_sec=0.0):
        print("_seed refresh already running")
        return 0

    t0 = time.time()
    staging = os.path.join(seed_root, f"staging-{os.getpid()}")
    try:
        os.makedirs(seed_root, exist_ok=True)
        _cleanup_old_dirs(seed_root, "target.old-")
        _cleanup_old_dirs(seed_root, "staging-")

        if os.path.isdir(seed_dir) and shutil.which("robocopy"):
            marker = _register_reader(readers_dir, seed_lock, wait_sec=60.0)
            if marker is None:
                print("_seed is busy being swapped; skipping refresh", file=sys.stderr)
                return 1
            try:
                if os.path.isdir(seed_dir):
                    rc = subprocess.call(
                        ["robocopy", seed_dir, staging, "/E", "/MT:8", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/NC", "/NS"],
                        creationflags=CREATE_NO_WINDOW,
                    )
                    if rc >= 8:
                        shutil.rmtree(staging, ignore_errors=True)
                        os.makedirs(staging, exist_ok=True)
                else:
                    os.makedirs(staging, exist_ok=True)
            finally:
                _unregister_reader(marker)
        else:
            os.makedirs(staging, exist_ok=True)

        built_sim, built_commit = master_sim_info(maps)
        jobs = claim("rust-warm-seed")
        win_pin.tie()
        env = _cargo_env(jobs, target_dir=staging)
        sh = os.name == "nt"
        rc = 0
        try:
            warm_cmds = (
                ["cargo", "test", "--profile", "agent", "--lib", "--no-run"],
                ["cargo", "test", "--profile", "agent", "--features", "demand", "--lib", "--no-run"],
                ["cargo", "build", "--profile", "agent", "--target", "wasm32-unknown-unknown", "--lib"],
                ["cargo", "build", "--profile", "agent", "--target", "wasm32-unknown-unknown", "--lib",
                 "--no-default-features", "--features", "demand"],
            )
            for cmd in warm_cmds:
                rc = subprocess.call(cmd, cwd=main_sim, env=env, shell=sh, creationflags=CREATE_NO_WINDOW)
                if rc != 0:
                    print(f"warm-seed failed ({' '.join(cmd)}, exit {rc})", file=sys.stderr)
                    return rc
        finally:
            win_pin.untie()
            subprocess.run([sys.executable, MAPS_CORES, "release", "rust-warm-seed"],
                           capture_output=True, creationflags=CREATE_NO_WINDOW)

        if not _acquire_lock(seed_lock, "warm-seed-swap", wait_sec=60.0):
            print("could not acquire seed.lock to swap _seed/target", file=sys.stderr)
            return 1
        old_dir = os.path.join(seed_root, f"target.old-{os.getpid()}-{int(time.time())}")
        moved_old = False
        try:
            wait_end = time.time() + 120.0
            while _live_readers(readers_dir, exclude_pid=os.getpid()):
                if time.time() >= wait_end:
                    print("_seed readers still active after 120 s; skipping swap", file=sys.stderr)
                    return 1
                time.sleep(0.5)
            if os.path.isdir(seed_dir):
                os.rename(seed_dir, old_dir)
                moved_old = True
            try:
                os.rename(staging, seed_dir)
            except OSError:
                if moved_old:
                    try:
                        os.rename(old_dir, seed_dir)
                    except OSError:
                        pass
                raise
            meta = {"sim": built_sim, "commit": built_commit, "at": _iso_now(), "from": "warm-seed"}
            part = stamp_file + ".part"
            with open(part, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
                f.write("\n")
            os.replace(part, stamp_file)
        finally:
            _release_lock(seed_lock)

        if moved_old:
            shutil.rmtree(old_dir, ignore_errors=True)
        print(f"warmed _seed Rust cache for master {built_commit} in {round(time.time() - t0)} s")
        return 0
    finally:
        if os.path.exists(staging):
            shutil.rmtree(staging, ignore_errors=True)
        _release_lock(warm_lock)


def parse_global_args(argv):
    """Extract leading global options (--tree <name> or --tree=<name>) before the subcommand.
    Returns (tree_name_or_None, remaining_argv) or raises ValueError."""
    args = list(argv)
    tree_name = None
    while args:
        if args[0] == "--tree":
            if len(args) < 2 or not args[1] or args[1].startswith("-"):
                raise ValueError("--tree requires a worktree name")
            tree_name = args[1]
            args = args[2:]
        elif args[0].startswith("--tree="):
            val = args[0].split("=", 1)[1]
            if not val or val.startswith("-"):
                raise ValueError("--tree requires a worktree name")
            tree_name = val
            args = args[1:]
        else:
            break
    return tree_name, args


def resolve_tree_dir(tree_name, maps=None):
    """Resolve --tree <name> to <maps>/.tw-trees/<name> after validating name and .git presence."""
    if not tree_name or tree_name in (".", "..", "_seed") or not re.fullmatch(r"[\w.-]+", tree_name):
        raise ValueError(
            f"invalid --tree name {tree_name!r}: use a worktree name under .tw-trees/ (letters, digits, . _ - only)"
        )
    root = maps or str(twpaths.maps())
    target = os.path.join(root, ".tw-trees", tree_name)
    if not os.path.isdir(target) or not os.path.exists(os.path.join(target, ".git")):
        raise ValueError(f"worktree not found: {target}")
    return target


def set_tree(tree_path):
    """Point module-level TREE/SIM/APP/MAPS_CORES at tree_path (used by --tree <name>)."""
    global TREE, MAPS_CORES, SIM, APP
    TREE = os.path.abspath(tree_path)
    cores_path = os.path.join(TREE, "cores.py")
    MAPS_CORES = cores_path if os.path.isfile(cores_path) else os.path.join(str(twpaths.maps()), "cores.py")
    SIM = os.path.join(TREE, "trainworld", "sim")
    APP = os.path.join(TREE, "trainworld", "app")


def _build_binary(env, command, *args):
    build = subprocess.run([cargo_exe(env), command, "--profile", "agent", *args, "--message-format=json-render-diagnostics"],
                           cwd=SIM, env=env, check=True, stdout=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
    binary, = [msg["executable"] for msg in map(json.loads, build.stdout.splitlines()) if msg.get("executable")]
    return binary


def run_figures(env, args):
    env["TW_GAME_JSON"] = master_game_json()
    argv = figure_args(args)
    try:
        binary = _build_binary(env, "build", "--features", "demand", "--bin", "demand_mem")
    except subprocess.CalledProcessError as e:
        return e.returncode

    env["RAYON_NUM_THREADS"] = "1"
    sys.stdout.flush()
    # Named, or a windowless child prints nowhere when no console is attached.
    return subprocess.call([binary, *argv], cwd=SIM, env=env, stdout=sys.stdout, stderr=sys.stderr,
                           creationflags=CREATE_NO_WINDOW)


def main(argv=None):
    progress.line_buffered()
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        tree_name, args = parse_global_args(raw)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
    if not args or args[0] not in ("test", "check", "wasm", "landing-wasm", "cargo", "figures", "checked", "warm-seed", "sim-tree"):
        sys.exit(__doc__)
    if tree_name is not None:
        try:
            set_tree(resolve_tree_dir(tree_name))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
    cmd = args[0]
    rest = args[1:]
    if twpaths.worker_run():
        why = worker_main_refusal(cmd, rest, TREE if tree_name is not None else None)
        if why:
            print(f"refused in a worker run: {why}", file=sys.stderr)
            sys.exit(2)
    if cmd == "sim-tree":
        h = sim_tree()
        if not h:
            sys.exit(1)
        print(h)
        sys.exit(0)
    if os.environ.get(twpaths.SANDBOXED_RUN):
        # A sandboxed command cannot seed or claim cores. Surface the ledger diagnostic before either step.
        with _cores().Locked():
            pass
    win_pin.pin_self()
    if cmd == "checked":
        sys.exit(checked())
    if cmd == "warm-seed":
        sys.exit(warm_seed(rest))
    return _run(cmd, rest)


def _run(cmd, rest):
    with ExitStack() as cleanup:
        return _execute(cmd, rest, cleanup)


def _execute(cmd, rest, cleanup):
    landing = cmd == "landing-wasm"
    force_demand = False
    verbose = False
    cargo_args, harness = [], []
    tested_on = None
    if cmd == "test":
        diagnosis = twpaths.worker_diagnosis()
        force = "--force" in rest
        if force and twpaths.worker_run():
            print("--force is the orchestrator's; a worker reports the blocker instead", file=sys.stderr)
            sys.exit(2)
        try:
            next_rules = "--next" in rest
            opts = [a for a in rest if a not in ("--force", "--full", "--next")]
            force_demand, verbose, cargo_args, harness, test_env = parse_test_opts(opts)
            test_env["TW_NEXT_RULES"] = "1" if next_rules else "0"
            full = "--full" in rest
            changed = sim_changed_files()
            if full and changed and os.environ.get(twpaths.WORKER_REVIEW):
                raise ValueError('Full suite needs a review first. Report "Code written" and stop.')
            if not diagnosis:
                key, harness, full = test_plan(full, cargo_args, harness, changed)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
        # The log only counts completed runs. Protect the last diagnosis slot and the full run's input tree.
        if diagnosis or full:
            lock = _test_lock()
            if not _acquire_lock(lock, "diagnosis" if diagnosis else FULL_RUN, stale_sec=float("inf")):
                print("Not run: wait for the current Rust test to finish.", file=sys.stderr)
                sys.exit(3)
            cleanup.callback(_release_lock, lock)
        if diagnosis:
            key = run_key(harness)
            refusal = diagnosis_refusal(key, full, read_runs(runs_log()))
            if "--exact" not in harness:
                harness.append("--exact")
        else:
            if full and not next_rules:
                tested_on = sim_tree()
                if tested_on and (stamp_matches(TESTED, tested_on) if twpaths.worker_run() else master_tests.passed(tested_on)):
                    print("the full Rust tests (and the compile check before them) already passed on this sim/: not run again")
                    sys.exit(0)
            elif key == "(changed)":
                print("the tests of the modules this tree changed (the landing runs them all; --full here runs them all too)")
            _, refusal = rerun_gate(key, force)
        if refusal:
            log_run(runs_log(), key, None, 0.0, refused=True)
            print(refusal, file=sys.stderr)
            sys.exit(3)
        record = None if diagnosis else test_record()
        entries = read_runs(record) if record else []
        if record and not force:
            # the refusal is this run's answer and the worker's session goes on (T-5754)
            refusal = note_refusal(entries, notes_text())
            if refusal:
                append_record(record, {"t": time.time(), "at": _iso_now(), "key": key, "refused": True,
                                       "run": os.environ.get("TW_WORKER_RUN", "")})
                print(refusal, file=sys.stderr)
                sys.exit(3)
    elif landing:
        modules = set(rest)
        if not modules or not modules <= {"track", "demand"}:
            sys.exit("landing-wasm needs track, demand or both")
    elif cmd == "wasm":
        try:
            force_demand = parse_wasm_args(rest)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            sys.exit(2)
    if cmd == "test":
        if harness is None:
            print("no sim/src module changed against master: no test to run (--full runs them all)")
            sys.exit(0)
        features, skip_note = test_suite(force_demand or (full and not twpaths.worker_run()), changed)
    if cmd == "wasm" and not force_demand and wasm_current():
        print("WASM already built from this sim/")
        sys.exit(0)
    if not landing:
        with progress.Progress("preparing build folder"):
            seed_target(wasm=cmd == "wasm")
    if cmd == "check":
        sys.exit(compile_check(rest))
    if cmd == "test" and full and (rc := compile_check()):
        print("compile errors (above): no test was built or run", file=sys.stderr)
        if not next_rules and still_on(tested_on):
            master_tests.record(tested_on, ["it does not compile"])
        sys.exit(rc)
    name = f"landing-wasm-{os.getpid()}" if landing else rust_claim(TREE)
    with progress.Progress("waiting for cores"):
        granted = claim(name, landing=landing)
    jobs = granted or 1
    try:
        win_pin.tie()
        env = _cargo_env(jobs)
        sh = os.name == "nt"
        rc = 0
        if cmd == "test":
            env.update(test_env)
            if skip_note:
                print(skip_note)
            timing = TestTiming()
            log_path = os.path.join(SIM, "target", "agent-test.log")
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "w", encoding="utf-8", newline="\n") as log:
                timing.start()
                proc = run_cargo_captured(_test_cmd(features, jobs, cargo_args, harness), env, sh, log=log, echo=verbose,
                                          timing=timing)
                timing.finish()
            combined = proc.stdout or ""
            rc = proc.returncode
            if not verbose:
                summary = summarize_test_output(combined, rc)
                if summary:
                    print(summary)
                print(f"full output: {os.path.relpath(log_path, TREE)}")
            if rc and not full and not _TESTS_BEGAN.search(combined):   # not a test run: rerun limits and notes don't count it
                print("compile errors (above): no test was run", file=sys.stderr)
                sys.exit(rc)
            all_failed = sorted(set(_FAILED_TEST.findall(combined)))
            failed = all_failed[:20]
            times = {"compile_s": round(timing.compile_s, 2), "run_s": round(timing.run_s, 2)}
            log_run(runs_log(), key, rc, timing.compile_s + timing.run_s, failed, covers=run_covers(harness), **times)
            if record:
                rec = {"t": time.time(), "at": _iso_now(), "key": key, "exit": rc, "failed_n": len(all_failed),
                       "failed": all_failed[:100], "run": os.environ.get("TW_WORKER_RUN", ""), **times}
                text = notes_text()
                if text is not None:
                    rec["notes_reruns"] = len(rerun_sections(text))   # the next run asks for a section beyond these
                append_record(record, rec)
                ahead = note_refusal(entries + [rec], text)
                if ahead:
                    print("Note: " + ahead.replace("Not run: ", "", 1))
            if full and not next_rules and run_covers(harness) == [] and still_on(tested_on):   # --ignored and --exact run only some of the suite
                if rc == 0:
                    write_stamp(TESTED, tested_on)
                master_tests.record(tested_on, (all_failed or ["no test named"]) if rc else [])
        elif cmd == "wasm" or landing:
            stamp = os.path.join(APP, "src", "wasm", ".sim-tree")
            if landing:
                built_from = None
                script = "wasm:agent" if len(modules) == 2 else "wasm:agent:" + rest[0]
            else:
                started = time.time()
                built_from = sim_tree()   # before the build: sim/ edited while it runs leaves a stamp that no longer matches
                script, skip_note = wasm_script(force_demand, sim_changed_files(), demand_wasm_fresh())
                if skip_note:
                    print(skip_note)
                with contextlib.suppress(FileNotFoundError):
                    os.remove(stamp)   # a build that fails or is killed can leave one module of another sim/
            proc = run_cargo_captured(
                ["npm", "run", script, "--prefix", APP], env, sh,
                cwd=TREE, target="wasm32-unknown-unknown",
            )
            if proc.stdout:
                sys.stdout.write(proc.stdout)
                if not proc.stdout.endswith("\n"):
                    sys.stdout.write("\n")
            rc = proc.returncode
            if rc == 0 and built_from:
                with open(stamp, "w") as f:
                    f.write(built_from + "\n")
                os.utime(stamp, (started, started))   # an input written during the build is newer than the stamp
        elif cmd == "figures":
            rc = run_figures(env, rest)
        else:
            try:
                env["TW_GAME_JSON"] = master_game_json()
            except (OSError, subprocess.CalledProcessError):
                pass   # no master branch to read: the bins use the tree's own json
            rc = subprocess.call([cargo_exe(env)] + cargo_passthrough_args(rest), cwd=SIM, env=env)
    finally:
        win_pin.untie()
        if granted:
            subprocess.run([sys.executable, MAPS_CORES, "release", name], capture_output=True, creationflags=CREATE_NO_WINDOW)
    sys.exit(rc)


if __name__ == "__main__":
    main()
