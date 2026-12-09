"""The sim crate's binaries, run or built through cargo for the pipeline (T-1114).

`root` is the caller's tree root, taken at call time so a `world_run.py --root` step builds into
that tree. TW_SIM_DIR names a copy of sim/ to build from while the tree's own is mid-edit, with
TW_CARGO_TARGET_DIR a target of its own so the shared binaries are not overwritten.
"""
import contextlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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


def _wait_landing(root, say=None):
    """Wait while a landing is merging in `root` (data/work/landing.lock), so sim/ is not copied mid-merge."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import shared_lock
    lock = Path(root) / "data/work/landing.lock"
    said = False
    while shared_lock.lock_file_live(lock):
        if not said:
            (say or (lambda m: print(m, flush=True)))("    a landing is under way: waiting before copying sim/")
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


def freeze_sim(root, say=None):
    """T-5050: copy `root/sim` (without target/ and pkg/) into a temp folder with every other folder of
    `root` linked beside it, so a data run builds from the sim it started with even if landings change or
    break the main tree's sim/ mid-run. Returns (top, sim_dir), or (None, None) when root has no
    sim/Cargo.toml."""
    root = Path(root).resolve()
    src = root / "sim"
    if not (src / "Cargo.toml").exists():
        return None, None
    _wait_landing(root, say=say)
    top = Path(tempfile.mkdtemp(prefix="tw-frozen-sim-"))
    try:
        shutil.copytree(src, top / "sim", ignore=shutil.ignore_patterns("target", "pkg"))
        link_into(root, top, beside(root, "sim"))
    except BaseException:
        drop_frozen_sim(top)
        raise
    return top, top / "sim"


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
        sys.exit("cargo not found: install Rust (rustup) or put ~/.cargo/bin on PATH")
    return cargo


def _manifest(root):
    return os.path.join(os.environ.get("TW_SIM_DIR", os.path.join(root, "sim")), "Cargo.toml")


def run(root, name, args, **kw):
    """`cargo run` the binary `name` with `args`; `kw` goes to subprocess.run (check is always on)."""
    e = env(root)
    return subprocess.run([_cargo(e), "run", "--quiet", "--release", "--features", "demand", "--bin", name,
                           "--manifest-path", _manifest(root), "--", *args], env=e, check=True, **kw)


def _read_files(root, name):
    """The files cargo's dep-info says the last build of binary `name` read (its sources, Cargo.toml and
    Cargo.lock, build.rs, the json a source includes), as paths relative to the sim folder; None when
    there is no dep-info (the binary was not built from this target folder)."""
    import re
    e = env(root)
    dep = Path(e["CARGO_TARGET_DIR"]) / "release" / (name + ".d")
    sim = os.path.normpath(os.path.dirname(_manifest(root)))
    try:
        first = dep.read_text(encoding="utf-8").splitlines()[0]
        out = set()
        # "target: dep dep ...", a space inside a path escaped with a backslash
        for d in re.split(r"(?<!\\) ", first.split(": ", 1)[1].strip()):
            p = os.path.normpath(d.replace("\\ ", " "))
            if os.path.isfile(p):  # a folder entry (src) is not a file
                out.add(os.path.relpath(p, sim).replace(os.sep, "/"))
        return sorted(out) or None
    except (OSError, IndexError, ValueError):
        return None


def source_sha(root, name):
    """A sha1 of the sources binary `name` is built from, the same for every copy of the same code:
    two builds of one source differ in their bytes (T-1976). Only the files that build read count (not
    the other binaries, the tests, the wasm glue), found from cargo's dep-info after the build; every
    .rs of the crate and its manifests where there is none (T-2095)."""
    import hashlib
    sim = Path(_manifest(root)).parent
    names = _read_files(root, name)
    if names is None:
        names = sorted({p.relative_to(sim).as_posix() for p in [sim / "Cargo.toml", sim / "Cargo.lock", *(sim / "src").rglob("*.rs")]})
    h = hashlib.sha1()
    for n in names:
        p = sim / n
        if p.is_file():
            h.update(n.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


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


def exe(root, name, jobs="3"):
    """The binary `name`'s path, built first if its code changed."""
    e = env(root, jobs)
    subprocess.run([_cargo(e), "build", "--quiet", "--release", "--features", "demand", "--bin", name,
                    "--manifest-path", _manifest(root)], env=e, check=True)
    return Path(e["CARGO_TARGET_DIR"]) / "release" / (name + (".exe" if os.name == "nt" else ""))
