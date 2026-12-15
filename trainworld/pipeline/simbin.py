"""The sim crate's binaries, run or built through cargo for the pipeline (T-1114).

`root` is the caller's tree root, taken at call time so a `world_run.py --root` step builds into
that tree. TW_SIM_DIR names a copy of sim/ to build from while the tree's own is mid-edit, with
TW_CARGO_TARGET_DIR a target of its own so the shared binaries are not overwritten.
"""
import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SIM_CACHE_KEEP = 2  # old content-keyed frozen sim copies kept alongside the current one (T-6175)
_SIM_INCLUDE = re.compile(r"""include_(?:str|bytes)!\(\s*"([^"]+)"\s*\)""")
_LEASES = {}  # resolved cache entry Path -> [(fd, lease_path), ...]
_LEASE_GUARD = threading.Lock()
_LEASE_SEQ = 0

# T-5050: cargo/rustc compile or manifest errors (never a compiled binary's own runtime panic or exit)
_COMPILE_ERR = re.compile(
    r"^(?:error\[E\d{4}\]:.*|error: could not compile `[^`]+`.*|error: failed to (?:parse|load) manifest\b.*)",
    re.MULTILINE,
)


def compile_error(text):
    """The first cargo/rustc compile error line in `text`, or None (T-5050)."""
    if not text:
        return None
    m = _COMPILE_ERR.search(text)
    return m.group(0).strip() if m else None


def _shared_lock():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import shared_lock
    return shared_lock


def _wait_landing(root, say=None):
    """Wait while a landing is merging in `root` (data/work/landing.lock), so sim/ is not copied mid-merge."""
    shared_lock = _shared_lock()
    lock = Path(root) / "data/work/landing.lock"
    said = False
    while shared_lock.lock_file_live(lock):
        if not said:
            (say or (lambda m: print(m, flush=True)))("    a landing is under way: waiting before copying sources")
            said = True
        time.sleep(5)


def beside(root, *copied):
    """Every top-level folder of `root` but the `copied` ones, to link beside a frozen copy: sim/ and app/ sources
    reach outside themselves (include_str! of app/ files, pipeline/longhaul.json, ../data), and a hand-kept list
    missed a folder twice (T-5604, T-5625). test_freeze_app checks every ../ path they reach lands in the copy."""
    return [p.name for p in sorted(Path(root).iterdir()) if p.is_dir() and p.name not in copied]


def link_into(root, top, names):
    """Junction each of `root`'s folders in `names` to the same place under `top`."""
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    for name in names:
        target = (Path(root) / name).resolve()
        if not target.exists():
            continue
        link = Path(top) / name
        if os.name == "nt":
            r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                               capture_output=True, text=True, creationflags=flags)
            if r.returncode:
                raise OSError(f"could not link {name} into the frozen copy: {r.stdout}{r.stderr}")
        else:
            os.symlink(target, link, target_is_directory=True)


def _is_link(p):
    st = os.lstat(p)
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def drop_linked(top):
    """Remove a frozen copy: the links in it and in its copied folders first (rmdir, never rmtree through them),
    then the rest. It finds them itself, so a folder added to or gone from the tree since the freeze is no matter."""
    if top is None:
        return
    top = Path(top)
    outer = list(top.iterdir()) if top.is_dir() else []
    for link in [p for p in [*outer, *(q for d in outer if not _is_link(d) and d.is_dir() for q in d.iterdir())] if _is_link(p)]:
        try:
            os.rmdir(link) if os.name == "nt" else os.unlink(link)
        except OSError:
            return  # never rmtree while a junction into the tree could still be live
    shutil.rmtree(top, ignore_errors=True)


def sim_hash(sim_dir):
    """T-6175: content hash of `sim_dir` (excluding target/ and pkg/) and any external files its .rs sources
    include via include_str!/include_bytes!, so a frozen copy and its cargo target are reused across
    jobs until sim/ or an included file changes."""
    sim_dir = Path(sim_dir).resolve()
    h = hashlib.sha256()
    ext = {}
    for top, dirs, files in os.walk(sim_dir):
        dirs[:] = sorted(d for d in dirs if d not in ("target", "pkg"))
        for f in sorted(files):
            if f in ("target", "pkg"):
                continue
            p = Path(top) / f
            rel = p.relative_to(sim_dir).as_posix()
            data = p.read_bytes()
            h.update(b"F\0" + rel.encode("utf-8") + b"\0" + str(len(data)).encode() + b"\0" + data + b"\0")
            if p.suffix == ".rs":
                for ref in _SIM_INCLUDE.findall(data.decode("utf-8", errors="ignore")):
                    cand = Path(os.path.normpath(p.parent / ref))
                    try:
                        cand.relative_to(sim_dir)
                    except ValueError:
                        if cand.is_file():
                            try:
                                erel = os.path.relpath(cand, sim_dir.parent).replace(os.sep, "/")
                            except ValueError:
                                erel = str(cand)
                            ext[erel] = cand
    for erel in sorted(ext):
        data = ext[erel].read_bytes()
        h.update(b"E\0" + erel.encode("utf-8") + b"\0" + str(len(data)).encode() + b"\0" + data + b"\0")
    return h.hexdigest()[:16]


def _acquire_lease(cache_dir, key, entry):
    global _LEASE_SEQ
    sl = _shared_lock()
    with _LEASE_GUARD:
        _LEASE_SEQ += 1
        seq = _LEASE_SEQ
    path = Path(cache_dir) / f".use-{key}-{os.getpid()}-{seq}.lock"
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT)
    if not sl._try(fd):
        os.close(fd)
        raise OSError(f"could not lease cache entry {key}")
    with _LEASE_GUARD:
        _LEASES.setdefault(Path(entry).resolve(), []).append((fd, path))


def _release_lease(entry):
    sl = _shared_lock()
    key = Path(entry).resolve()
    with _LEASE_GUARD:
        stack = _LEASES.get(key)
        item = stack.pop() if stack else None
        if stack is not None and not stack:
            _LEASES.pop(key, None)
    if item is None:
        return False
    fd, path = item
    try:
        sl._free(fd)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
    return True


def _key_in_use(cache_dir, key):
    sl = _shared_lock()
    for p in Path(cache_dir).glob(f".use-{key}-*.lock"):
        try:
            fd = os.open(str(p), os.O_RDWR)
        except FileNotFoundError:
            continue
        except PermissionError:
            return True
        except OSError:
            continue
        try:
            if not sl._try(fd):
                return True
            sl._free(fd)
        finally:
            os.close(fd)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def _prune_cache(cache_dir, keep_key, keep_old=SIM_CACHE_KEEP):
    sl = _shared_lock()
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return
    old = []
    for d in cache_dir.iterdir():
        if not d.is_dir():
            continue
        if d.name.startswith(".stage-"):
            pid_s = d.name.rsplit("-", 1)[-1]
            if pid_s.isdigit() and int(pid_s) != os.getpid() and not sl.pid_alive(int(pid_s)):
                drop_linked(d)
            continue
        if d.name.startswith(".") or d.name == keep_key:
            continue
        ready = d / ".ready"
        try:
            mt = ready.stat().st_mtime if ready.is_file() else 0.0
        except OSError:
            mt = 0.0
        old.append((mt, d))
    old.sort(key=lambda item: item[0], reverse=True)
    for _, d in old[keep_old:]:
        if not _key_in_use(cache_dir, d.name):
            drop_linked(d)


def _cache_dir(root, kind):
    """Keep frozen sources outside `root` (and outside `data/`), so junctions back to
    `root/data` never create a directory loop or enter nightly backups."""
    tag = hashlib.sha256(str(Path(root).resolve()).lower().encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"tw-{kind}-cache" / tag


def sim_cache_dir(root):
    return _cache_dir(root, "sim")


def _stage(root, cache_dir, folders, links, ignore, say):
    global _LEASE_SEQ
    sl = _shared_lock()
    lock = Path(root).resolve() / "data/work/landing.lock"
    cache_dir.mkdir(parents=True, exist_ok=True)
    while True:
        _wait_landing(root, say=say)
        with _LEASE_GUARD:
            _LEASE_SEQ += 1
            seq = _LEASE_SEQ
        stage = cache_dir / f".stage-{seq}-{os.getpid()}"
        if stage.exists():
            drop_linked(stage)
        try:
            for folder in folders:
                shutil.copytree(root / folder, stage / folder, ignore=ignore)
            link_into(root, stage, links)
            if sl.lock_file_live(lock):
                drop_linked(stage)
                continue
            return stage
        except BaseException:
            drop_linked(stage)
            raise


def freeze_sim(root, say=None, keep_old=SIM_CACHE_KEEP):
    """T-5050, T-6175: ensure a content-keyed frozen copy of `root/sim` (without target/ and pkg/) under
    `sim_cache_dir(root)/<key>` (outside `root` and `data/`) with every other folder of `root` linked beside it,
    so jobs with the same sim/ reuse the copy and its cargo target dir (`top / "target"`). Stages first and
    hashes the staged copy so a mid-edit sim/ is never miskeyed. Keeps `keep_old` older keys and deletes older
    unused ones. Returns (top, sim_dir), or (None, None) when root has no sim/Cargo.toml."""
    root = Path(root).resolve()
    if not (root / "sim" / "Cargo.toml").exists():
        return None, None
    entry = _freeze(root, sim_cache_dir(root), ("sim",), "sim/Cargo.toml",
                    shutil.ignore_patterns("target", "pkg"), lambda stage: sim_hash(stage / "sim"), say, keep_old)
    return entry, entry / "sim"


def _freeze(root, cache_dir, folders, marker, ignore, digest, say, keep_old=SIM_CACHE_KEEP):
    sl = _shared_lock()
    links = [n for n in beside(root, *folders) if n != "target"]
    stage = _stage(root, cache_dir, folders, links, ignore, say)
    try:
        key = digest(stage)
        entry = cache_dir / key
        with sl.held("sim-cache", f"freeze {', '.join(folders)} {key}", root=root, say=say or (lambda m: print(m, flush=True))):
            ready = entry / ".ready"
            if ready.is_file() and (entry / marker).is_file():
                drop_linked(stage)
                stage = None
                missing = [n for n in links if not os.path.lexists(entry / n)]
                if missing:
                    link_into(root, entry, missing)
                try:
                    os.utime(ready, None)
                except OSError:
                    pass
            else:
                if entry.exists():
                    drop_linked(entry)
                (stage / ".ready").write_text(key + "\n", encoding="utf-8")
                os.rename(stage, entry)
                stage = None
            _prune_cache(cache_dir, key, keep_old=keep_old)
            _acquire_lease(cache_dir, key, entry)
    except BaseException:
        if stage is not None:
            drop_linked(stage)
        raise
    return entry


@contextlib.contextmanager
def frozen_code(root, say=None):
    from run_commit import OUTPUTS

    root = Path(root).resolve()
    folders = ("pipeline", "checks")
    outputs = {root / name for name in OUTPUTS}

    def ignore(directory, names):
        return [n for n in names if n == "__pycache__" or Path(directory) / n in outputs]

    def digest(stage):
        h = hashlib.sha256()
        for folder in folders:
            for p in sorted((stage / folder).rglob("*")):
                if p.is_file():
                    h.update(p.relative_to(stage).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()[:16]

    entry = _freeze(root, _cache_dir(root, "code"), folders, "pipeline/world_run.py", ignore, digest, say)
    try:
        yield entry
    finally:
        _release_lease(entry)


def freeze_app(root):
    """T-2298, T-5534: copy `root/app` (without node_modules and dist) and sim/save-levels, which saveLevel() reads
    beside its WASM, into a temp folder with node_modules and every other folder of `root` linked beside them. Returns
    the folder (drop_linked removes it). The caller waits out landings and WASM rebuilds first (shared_lock.wait_app)."""
    root = Path(root).resolve()
    top = Path(tempfile.mkdtemp(prefix="tw-frozen-"))
    try:
        shutil.copytree(root / "app", top / "app", ignore=shutil.ignore_patterns("node_modules", "dist"))
        shutil.copytree(root / "sim" / "save-levels", top / "sim" / "save-levels")
        link_into(root, top, ["app/node_modules", *beside(root, "app", "sim")])
    except BaseException:
        drop_linked(top)
        raise
    return top


def drop_frozen_sim(top):
    """Release this process's lease on a cached frozen sim copy (leaving the copy cached for reuse); removes
    non-cached legacy copies directly."""
    if top is None:
        return
    if _release_lease(top):
        return
    if Path(top).parent.parent.name != "tw-sim-cache":
        drop_linked(top)


@contextlib.contextmanager
def frozen_sim(root, say=None):
    """Context manager for `freeze_sim` / `drop_frozen_sim`. Yields `sim_dir` (or None)."""
    top, sim = freeze_sim(root, say=say)
    try:
        yield sim
    finally:
        drop_frozen_sim(top)


def env(root, jobs="2"):
    e = dict(os.environ)
    e["PATH"] = os.path.join(os.path.expanduser("~"), ".cargo", "bin") + os.pathsep + e.get("PATH", "")
    e.setdefault("CARGO_BUILD_JOBS", jobs)
    # its own target dir, so the pipeline never waits on (or blocks) the app's wasm builds; under
    # the root, not WORK, so a scratch build that points WORK elsewhere still shares the compiled crate
    e["CARGO_TARGET_DIR"] = os.environ.get("TW_CARGO_TARGET_DIR", os.path.join(root, "data", "work", "target"))
    return e


def _cargo(e):
    cargo = shutil.which("cargo", path=e["PATH"])  # Windows does not search env's PATH itself
    if not cargo:
        raise FileNotFoundError("cargo not found: install Rust (rustup) or put ~/.cargo/bin on PATH")
    return cargo


def _build_key(sim, exe, messages, args, e, started):
    # Cargo's combined dep-info gives the files, but only rustc's per-target files
    # say which build-script environment values the code actually read.
    try:
        first = exe.with_suffix(".d").read_text(encoding="utf-8").splitlines()[0]
        deps = re.split(r"(?<!\\) ", first.split(": ", 1)[1].strip())
        files = {Path(os.path.normpath(d.replace("\\ ", " "))) for d in deps}
        if not files or not all(p.is_absolute() for p in files):
            return None
        files.update(sim / n for n in ("Cargo.toml", "Cargo.lock", ".cargo/config.toml"))
        flags = {k: v for k, v in e.items()
                 if k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS",
                          "CARGO_BUILD_TARGET", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER")
                 or k.startswith("CARGO_PROFILE_")
                 or (k.startswith("CARGO_TARGET_") and k.endswith("_RUSTFLAGS"))}
        rustc = e.get("RUSTC") or shutil.which("rustc", path=e["PATH"])
        if not rustc:
            return None
        compiler = subprocess.check_output([rustc, "-vV"], env=e, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        h = hashlib.sha256(compiler)
        scripts = [(m["cfgs"], m["linked_libs"], m["linked_paths"]) for m in messages
                   if m["reason"] == "build-script-executed"]
        h.update(json.dumps([args, flags, sorted(scripts)], sort_keys=True).encode())
        info = {exe.parent / "deps" / (exe.stem.replace("-", "_") + ".d")}
        for m in messages:
            if m["reason"] != "compiler-artifact" or Path(m["manifest_path"]) != sim / "Cargo.toml":
                continue
            for filename in m["filenames"]:
                p = Path(filename)
                if p.suffix == ".rlib":
                    info.add(exe.parent / "deps" / (p.stem.removeprefix("lib") + ".d"))
        for dep in sorted(info):
            lines = dep.read_text(encoding="utf-8").splitlines()
            if not lines or ": " not in lines[0]:
                return None
            for line in lines:
                if line.startswith("# env-dep:"):
                    h.update(line.encode() + b"\0")
        # Frozen copies live at different paths. A concurrent edit could otherwise
        # associate a new source's key with an executable built from its old bytes.
        for p in sorted(files, key=lambda p: os.path.relpath(p, sim)):
            if p.is_dir():
                continue
            if p == sim / ".cargo/config.toml" and not p.exists():
                continue
            h.update(os.path.relpath(p, sim).encode() + b"\0")
            h.update(hashlib.sha256(p.read_bytes()).digest())
            if p.stat().st_mtime_ns >= started:
                return None
        return h.hexdigest()
    except (OSError, IndexError, ValueError, subprocess.CalledProcessError):
        return None


def build(root, name, *, sim=None, target=None, jobs="3", log=None, features="demand"):
    """Return the executable and its input key (None forbids reuse). Build failures raise."""
    sim = Path(sim or os.environ.get("TW_SIM_DIR") or Path(root) / "sim").resolve()
    e = env(root, str(jobs))
    if target:
        e["CARGO_TARGET_DIR"] = str(target)
    if "track-api" in {f.strip() for f in features.split(",")}:
        # Track and demand-only builds emit the library under one file name; keep them in separate target dirs.
        e["CARGO_TARGET_DIR"] = os.path.join(e["CARGO_TARGET_DIR"], "track")
    args = ["build", "--quiet", "--release", "--no-default-features", "--features", features, "--bin", name, "--message-format=json-render-diagnostics"]
    with contextlib.ExitStack() as stack:
        err = None
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            err = stack.enter_context(open(log, "w", encoding="utf-8"))
        started = time.time_ns()
        result = subprocess.run([_cargo(e), *args, "--manifest-path", str(sim / "Cargo.toml")],
                                env=e, stdout=subprocess.PIPE, stderr=err, check=True, text=True, encoding="utf-8",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        messages = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        artifact = next(m for m in messages if m.get("executable") and m["target"]["name"] == name)
        path = Path(artifact["executable"])
        if err:
            print(f"{name} {'fresh' if artifact['fresh'] else 'built'} from {sim}", file=err)
        return path, _build_key(sim, path, messages, args, e, started)


def exe(root, name, jobs="3", features="demand"):
    return build(root, name, jobs=jobs, features=features)[0]


def run(root, name, args, **kw):
    """Run the built binary with the caller's subprocess options."""
    kw.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return subprocess.run([exe(root, name, jobs="2"), *args], env=env(root), check=True, **kw)


def vs_head(sim, tree):
    """T-775: each file where the sim copy `sim` is not HEAD's sim/ of the tree `tree` ("<path> <how>", saying when the
    tree's own sim/ has the copy's version: a change not yet committed); raises OSError when git cannot list HEAD."""
    import hashlib
    sim = Path(sim)
    out = subprocess.run(["git", "-C", str(tree), "ls-tree", "-r", "HEAD", "sim"], capture_output=True, text=True)
    if out.returncode != 0:
        raise OSError(f"git ls-tree failed: {out.stderr.strip()[:200]}")

    def blob(data):
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    head = {ln.split("\t", 1)[1]: ln.split("\t", 1)[0].split()[2] for ln in out.stdout.splitlines()}
    diff = []
    for rel, sha in head.items():
        p = sim / rel[len("sim/"):]
        if not p.exists():
            diff.append((rel, "missing in the copy"))
        elif sha not in (blob(d := p.read_bytes()), blob(d.replace(b"\r\n", b"\n"))):
            diff.append((rel, "differs"))
    for top, dirs, files in os.walk(sim):
        if Path(top) == sim:
            dirs[:] = [d for d in dirs if d not in ("target", "pkg")]  # build output
        diff += [(rel, "not in HEAD") for f in files for rel in ["sim/" + (Path(top) / f).relative_to(sim).as_posix()] if rel not in head]
    out = []
    for rel, what in diff:
        t, c = Path(tree) / rel, sim / rel[len("sim/"):]
        same = t.exists() and c.exists() and t.read_bytes() == c.read_bytes()
        out.append(f"{rel} {what}{' (as in the tree: not committed yet)' if same else ''}")
    return out


CODE = ("pipeline", "sim", "app", "checks", "tools")
WHY_MIN = 40  # a retry of an unchanged failure names its diagnosis or task (rebuildq --why, world_run --retry-unchanged)


def code_on(root):
    """HEAD's files under `root`'s CODE folders, less the files runs write (run_commit.OUTPUTS: every run would count)."""
    import run_commit
    r = subprocess.run(["git", "ls-tree", "-r", "HEAD", "--", *CODE], cwd=root, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return "\n".join(ln for ln in r.stdout.splitlines() if ln.split("\t")[-1] not in run_commit.OUTPUTS)


def ran_on(root, *entries, code=None):
    """T-5719: a stamp of what a try ran on, so a failure is never retried unchanged: the code (code_on, now unless the
    try's start gives it) and `entries` (a queue job, plan rows) less their own outcome (status, run). A landing, a
    gate_relax or a changed --rows changes it."""
    import hashlib
    import json
    out = [{k: v for k, v in e.items() if k not in ("status", "run")} for e in entries]
    text = (code_on(root) if code is None else code) + "\n" + json.dumps(out, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def row_inputs(row):
    """T-5931: a stamp of a plan row's own build inputs (less status, run, gate_relax, order and hold_reason)."""
    return ran_on(None, {k: v for k, v in row.items() if k not in ("gate_relax", "order", "hold_reason")}, code="")


def unchanged(root, rec, *entries, code=None):
    """Whether a failure's record (`rec`, its ran_on kept) ran on what `entries` and the code are now."""
    return bool((rec or {}).get("ran_on")) and rec["ran_on"] == ran_on(root, *entries, code=code)


def why_given(why, flag):
    """`why` (None when not given), or SystemExit when it is under WHY_MIN characters."""
    if why is not None and len(why.strip()) < WHY_MIN:
        raise SystemExit(f"{flag} takes the diagnosis or T-id, {WHY_MIN} characters or more (got {len(why.strip())})")
    return why
