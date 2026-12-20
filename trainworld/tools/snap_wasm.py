"""The full (shipped profile) build of the two WASM modules, at the same time: 8800, perf_bench, edit_bench and publish.

    python trainworld/tools/snap_wasm.py [--if-light] <track target dir> <demand target dir> [<app dir>]
    python trainworld/tools/snap_wasm.py prebuild

T-5762: landings build the main tree's WASM light (`npm run wasm:agent`). A full build here writes app/src/wasm/full.json,
the hashes of the sim inputs and both modules. The folder counts as full only while they match.
--if-light accepts a matching local build or a copy from the shared full build store.
prebuild fills that store from master on spare cores, without touching the main checkout's bindings.

The build is of the sim/ beside <app dir> (trainworld/app of the tree to build); with no <app dir> that is the current folder, so run
it from trainworld/app. Given one, it works from any folder.

Same wasm-pack commands as app/package.json (wasm:track, wasm:demand), then the market's corridor file (T-4199) as wasm:demand makes it. Each module's compile is one rustc process on
one core (one codegen unit, LTO), and the two share a Cargo target dir only by taking turns, so each gets its own.
A demand target dir that does not exist yet starts as a copy of the track one (its dependencies are built already).
The modules share the granted cores. Exit 1 if either failed.
"""

from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
sys.path.append(str(Path(_TOOLS_DIR).parent / "pipeline"))
from progress import Progress  # noqa: E402
import shared_lock  # noqa: E402
import twpaths  # noqa: E402
import win_pin  # noqa: E402

TREE = os.path.dirname(os.path.dirname(_TOOLS_DIR))
CORES_PY = os.path.join(TREE, "cores.py")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CLAIM_WANT = 4
CLAIM_MIN = 2

TRACK = ["wasm-pack", "build", "../sim", "--target", "web", "--profile", "wasm",
         "--out-dir", "../app/src/wasm/track", "--out-name", "sim"]
DEMAND = ["wasm-pack", "build", "../sim", "--target", "web", "--profile", "wasm",
          "--out-dir", "../app/src/wasm/demand", "--out-name", "sim", "--", "--no-default-features", "--features", "demand"]


MARK = os.path.join("src", "wasm", "full.json")
INPUTS = ("sim/build.rs", "sim/Cargo.toml", "sim/Cargo.lock", "sim/.cargo/config.toml",
          "sim/src", "sim/save-levels", "app/src/game/maxVehicles.json",
          "app/src/game/countryIncome.json", "pipeline/longhaul.json")


def source_hash(sim):
    h = hashlib.sha256()
    for name in INPUTS:
        root = sim.parent / name
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        for path in files:
            h.update(path.relative_to(sim.parent).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes().replace(b"\r", b"")).digest())
    return h.hexdigest()


def build_key(sim):
    versions = [subprocess.check_output(cmd, cwd=sim, env=_mod_env("", 1), text=True,
                                        shell=(os.name == "nt"), creationflags=CREATE_NO_WINDOW).strip()
                for cmd in (["rustc", "-vV"], ["wasm-pack", "-V"])]
    return hashlib.sha256(json.dumps([source_hash(sim), versions, TRACK, DEMAND]).encode()).hexdigest()


def module_hashes(app_dir):
    return {m: hashlib.sha256((Path(app_dir) / "src/wasm" / m / "sim_bg.wasm").read_bytes()).hexdigest()
            for m in ("track", "demand")}


def built_full(app_dir, source):
    try:
        mark = json.loads((Path(app_dir) / MARK).read_text(encoding="utf-8"))
        return mark == dict(source=source, **module_hashes(app_dir))
    except (OSError, ValueError):
        return False


@contextmanager
def build_lock(key, wait=True):
    root = twpaths.wasm_store()
    lock = root / (key + ".lock")
    # Serialize stale-owner takeover with pruning. A runner can live across many landings.
    with Progress(f"waiting for WASM {key}") as progress:
        while True:
            with shared_lock.held("index", root=root):
                if not shared_lock.lock_file_live(lock, limit_s=float("inf")):
                    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
                    break
            if not wait:
                yield False
                return
            if not progress.label:
                progress.note("another build owns this key")
            time.sleep(1)
    try:
        yield True
    finally:
        with shared_lock.held("index", root=root):
            lock.unlink(missing_ok=True)


def copy_build(src, dest):
    for module in ("track", "demand"):
        folder = Path(MARK).parent / module
        if (dest / folder).exists():
            shutil.rmtree(dest / folder)
        shutil.copytree(src / folder, dest / folder)
    shutil.copyfile(src / MARK, dest / MARK)


def take(app, key):
    entry = twpaths.wasm_store() / key
    if not built_full(entry, key):
        return False
    copy_build(entry, app)
    return built_full(app, key)


def put(app, key):
    root = twpaths.wasm_store()
    entry = root / key
    if built_full(entry, key):
        return
    part = entry.with_suffix(".part")
    for path in (part, entry):
        if path.exists():
            shutil.rmtree(path)
    copy_build(app, part)
    if not built_full(part, key):
        sys.exit("WASM changed while copying to the store")
    with shared_lock.held("index", root=root):
        shared_lock.publish_dir(part, entry)
        entries = [p for p in root.iterdir() if re.fullmatch("[0-9a-f]{64}", p.name) and p.is_dir()]
        for old in sorted(entries, key=lambda p: p.stat().st_mtime_ns, reverse=True)[8:]:
            if not shared_lock.lock_file_live(old.with_suffix(".lock"), limit_s=float("inf")):
                shutil.rmtree(old, ignore_errors=True)


def check_track_exports(sim, app_dir):
    root = sim / "src/track/wasm"
    expected = set()
    for path in [root.with_suffix(".rs"), *root.rglob("*.rs")]:
        rust = path.read_text(encoding="utf-8")
        expected.update(re.findall(r"(?m)^#\[wasm_bindgen\]\s+pub fn (\w+)", rust))
        # Only public methods inside a bindgen impl cross the boundary. Other impls
        # on the same type also expose native and test helpers.
        for cls, body in re.findall(r"(?ms)^#\[wasm_bindgen\]\s+impl (\w+) \{(.*?)^}", rust):
            for ctor, name in re.findall(r"(?m)^ +(#\[wasm_bindgen\(constructor\)\]\s+)?pub fn (\w+)", body):
                expected.add(cls + "." + ("constructor" if ctor else name))
    path = Path(app_dir) / "src/wasm/track/sim.d.ts"
    dts = path.read_text(encoding="utf-8")
    actual = set(re.findall(r"(?m)^export function (\w+)\(", dts))
    for cls, body in re.findall(r"(?ms)^export class (\w+) \{(.*?)^}", dts):
        actual.update(cls + "." + name for name in re.findall(r"(?m)^ +(?:static )?(\w+)\(", body))
    missing = expected - actual
    if missing:
        sys.exit(f"{path} missing track exports from {root}: {', '.join(sorted(missing))}")


def split_jobs(granted):
    """Split claimed cores across track and demand wasm-pack builds so their sum never exceeds granted."""
    g = max(1, int(granted))
    if g == 1:
        return True, 1, 1
    return False, (g + 1) // 2, g // 2


def claim_cores(want=CLAIM_WANT, low=CLAIM_MIN, spare=False):
    """Claim cores via cores.py unless TW_CORES is already set by a caller (snap8800, snaptrack, perf_bench)."""
    if not spare and os.environ.get("TW_CORES"):
        try:
            return max(1, int(os.environ["TW_CORES"])), None
        except ValueError:
            pass
    name = "snap-wasm-prebuild" if spare else f"snap-wasm-{os.getpid()}"
    r = subprocess.run(
        [sys.executable, CORES_PY, "claim", str(want), name, "--pid", str(os.getpid()),
         "--min", str(low), *(["--timeout", "0"] if spare else []), "snap WASM build"],
        stdout=subprocess.PIPE,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if spare and r.returncode == 2:
        return 0, None
    if r.returncode:
        sys.exit("no cores from the ledger (see above); not building WASM")
    last = (r.stdout.strip().splitlines() or ["2"])[-1]
    try:
        granted = max(1, min(want, int(last.split()[0])))
    except ValueError:
        granted = 2
    return granted, name


def release_cores(name):
    if not name:
        return
    subprocess.run(
        [sys.executable, CORES_PY, "release", name],
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
    )


def _mod_env(tgt, jobs):
    s = str(max(1, int(jobs)))
    # freeze.py and edit_bench call this from shells that may lack it
    path = os.pathsep.join([os.path.join(os.path.expanduser("~"), ".cargo", "bin"), os.environ.get("PATH", "")])
    return dict(os.environ, CARGO_TARGET_DIR=tgt, CARGO_BUILD_JOBS=s, BINARYEN_CORES=s, RAYON_NUM_THREADS=s, PATH=path)


def seed_target(src, dest):
    if dest.exists() or not src or not os.path.isdir(src):
        return
    try:
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("prebuild", twpaths.wasm_store().name))
    except FileExistsError:
        return
    except OSError as e:
        # A partial copy would be trusted next time.
        shutil.rmtree(dest, ignore_errors=True)
        print(f"could not seed {dest} ({str(e)[:200]}); building it cold")


def compile_modules(app, track_dir, demand_dir, granted):
    seed_target(os.environ.get("TW_WASM_SEED"), track_dir)
    seed_target(track_dir, demand_dir)
    sequential, track_jobs, demand_jobs = split_jobs(granted)
    specs = (("track", TRACK, track_dir, track_jobs), ("demand", DEMAND, demand_dir, demand_jobs))
    # Cargo trusts mtimes in a shared target even across trees.
    for root in ("build.rs", "src/lib.rs"):
        os.utime(app.parent / "sim" / root)
    with Progress("full WASM", len(specs)) as progress, ExitStack() as stack:
        runs = []
        for name, cmd, tgt, jobs in specs:
            log = stack.enter_context(tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace"))
            child = stack.enter_context(subprocess.Popen(
                cmd, cwd=app, env=_mod_env(str(tgt), jobs), stdout=log, stderr=subprocess.STDOUT,
                shell=(os.name == "nt"), creationflags=CREATE_NO_WINDOW))
            runs.append((name, child, log))
            if sequential:
                child.wait()
        for name, child, log in runs:
            rc = child.wait()
            log.seek(0)
            progress.step(f"{name} exit {rc}")
            print(log.read(), flush=True)
        if any(child.returncode for _, child, _ in runs):
            sys.exit(1)


def build(app, track_dir, demand_dir, key, spare=False):
    granted, claim_name = claim_cores(spare=spare)
    if not granted:
        return False
    try:
        if claim_name:
            win_pin.pin_claimed(granted)
        compile_modules(app, track_dir, demand_dir, granted)
        verify(app, key)
        shared_lock.write_atomic(app / MARK, json.dumps(dict(source=key, **module_hashes(app))))
        put(app, key)
        return True
    finally:
        if claim_name:
            win_pin.release_claimed()
            release_cores(claim_name)


def verify(app, key):
    sim = app.parent / "sim"
    check_track_exports(sim, app)
    if build_key(sim) != key:
        sys.exit(f"{sim} inputs changed during the WASM build")


def prebuild():
    work = twpaths.wasm_store().parent / "prebuild"
    src = work / "src"
    with build_lock("runner", wait=False) as owner:
        if not owner:
            return
        previous = None
        while True:
            commit = subprocess.check_output(["git", "rev-parse", "master"], cwd=twpaths.maps(),
                                             text=True, creationflags=CREATE_NO_WINDOW).strip()
            if commit == previous:
                return
            previous = commit
            if src.exists():
                shutil.rmtree(src)
            src.mkdir(parents=True)
            with tempfile.TemporaryFile() as archive:
                subprocess.run(["git", "archive", "--format=zip", f"{commit}:trainworld", *INPUTS],
                               cwd=twpaths.maps(), stdout=archive, check=True, creationflags=CREATE_NO_WINDOW)
                with zipfile.ZipFile(archive) as files:
                    files.extractall(src)
            key = build_key(src / "sim")
            with build_lock(key):
                if built_full(twpaths.wasm_store() / key, key):
                    continue
                if not build(src / "app", work / "track", work / "demand", key, spare=True):
                    return


def main():
    win_pin.pin_self()
    # wasm-pack prints emoji; a stdout redirected to a log on Windows is cp1252 and would raise on them.
    sys.stdout.reconfigure(errors="replace")
    if sys.argv[1:] == ["prebuild"]:
        return prebuild()
    if_light = "--if-light" in sys.argv
    argv = [a for a in sys.argv[1:] if a != "--if-light"]
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    app = Path(argv[2] if len(argv) == 3 else os.getcwd()).resolve()
    sim = app.parent / "sim"
    if not (sim / "Cargo.toml").is_file():
        sys.exit(f"no sim/Cargo.toml beside {app}: give the tree's trainworld/app folder as the third argument, or run from it")
    key = build_key(sim)
    with build_lock(key):
        local = if_light and built_full(app, key)
        if local or (if_light and take(app, key)):
            verify(app, key)
            print(f"{app}'s WASM is a full build already" if local else f"full WASM from the store for {key}", flush=True)
        else:
            build(app, Path(argv[0]).resolve(), Path(argv[1]).resolve(), key)
    subprocess.run(["node", "../tools/corridor_file.mjs"], cwd=app, creationflags=CREATE_NO_WINDOW)


if __name__ == "__main__":
    main()
