"""The full (shipped profile) build of the two WASM modules, at the same time: 8800, perf_bench, edit_bench and publish.

    python trainworld/tools/snap_wasm.py [--if-light] <track target dir> <demand target dir> [<app dir>]

T-5762: landings build the main tree's WASM light (`npm run wasm:agent`). A full build here writes app/src/wasm/full.json,
the hashes of the sim inputs and both modules. The folder counts as full only while they match.
--if-light builds only when they don't.

The build is of the sim/ beside <app dir> (trainworld/app of the tree to build); with no <app dir> that is the current folder, so run
it from trainworld/app. Given one, it works from any folder.

Same wasm-pack commands as app/package.json (wasm:track, wasm:demand), then the market's corridor file (T-4199) as wasm:demand makes it. Each module's compile is one rustc process on
one core (one codegen unit, LTO), and the two share a Cargo target dir only by taking turns, so each gets its own.
A demand target dir that does not exist yet starts as a copy of the track one (its dependencies are built already).
CARGO_BUILD_JOBS stays 2 each. Output is printed per module when both are done; exit 1 if either failed.
"""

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

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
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


def source_hash(sim):
    files = [sim / name for name in ("build.rs", "Cargo.toml", "Cargo.lock", ".cargo/config.toml")]
    for folder in ("src", "save-levels"):
        files.extend(sorted(p for p in (sim / folder).rglob("*") if p.is_file()))
    # These inputs are compiled into the modules by include! and include_str!.
    files.extend(sim.parent / name for name in (
        "app/src/game/maxVehicles.json", "app/src/game/countryIncome.json", "pipeline/longhaul.json"))
    h = hashlib.sha256()
    for path in files:
        h.update(path.relative_to(sim.parent).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def module_hashes(app_dir):
    return {m: hashlib.sha256((Path(app_dir) / "src/wasm" / m / "sim_bg.wasm").read_bytes()).hexdigest()
            for m in ("track", "demand")}


def built_full(app_dir, source):
    try:
        mark = json.loads((Path(app_dir) / MARK).read_text(encoding="utf-8"))
        return mark == dict(source=source, **module_hashes(app_dir))
    except (OSError, ValueError):
        return False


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


def claim_cores(want=CLAIM_WANT, low=CLAIM_MIN):
    """Claim cores via cores.py unless TW_CORES is already set by a caller (snap8800, snaptrack, perf_bench)."""
    if os.environ.get("TW_CORES"):
        try:
            return max(1, int(os.environ["TW_CORES"])), None
        except ValueError:
            pass
    name = f"snap-wasm-{os.getpid()}"
    r = subprocess.run(
        [sys.executable, CORES_PY, "claim", str(want), name, "--pid", str(os.getpid()),
         "--min", str(low), "snap WASM build"],
        stdout=subprocess.PIPE,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )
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


def main():
    win_pin.pin_self()
    # wasm-pack prints emoji; a stdout redirected to a log on Windows is cp1252 and would raise on them.
    sys.stdout.reconfigure(errors="replace")
    if_light = "--if-light" in sys.argv
    argv = [a for a in sys.argv[1:] if a != "--if-light"]
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    track_dir, demand_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    app_dir = os.path.abspath(argv[2] if len(argv) == 3 else os.getcwd())
    if not os.path.isfile(os.path.join(app_dir, "..", "sim", "Cargo.toml")):
        sys.exit(f"no sim/Cargo.toml beside {app_dir}: give the tree's trainworld/app folder as the third argument, or run from it")
    sim = Path(app_dir).parent / "sim"
    source = source_hash(sim)
    if if_light and built_full(app_dir, source):
        check_track_exports(sim, app_dir)
        print(f"{app_dir}'s WASM is a full build already")
        return
    os.chdir(app_dir)  # the commands below and ../tools/corridor_file.mjs are relative to it
    if not os.path.isdir(demand_dir) and os.path.isdir(track_dir):
        t = time.time()
        try:
            shutil.copytree(track_dir, demand_dir)
            print(f"demand target dir seeded from the track one in {time.time() - t:.0f} s")
        except (shutil.Error, OSError) as e:
            # a half copy would be trusted next time: start the demand dir empty instead (a cold, slower build)
            shutil.rmtree(demand_dir, ignore_errors=True)
            print(f"could not seed the demand target dir ({str(e)[:200]}); building it cold")
    granted, claim_name = claim_cores()
    if claim_name:
        win_pin.pin_claimed(granted)
    sequential, track_jobs, demand_jobs = split_jobs(granted)
    specs = (("track", TRACK, track_dir, track_jobs), ("demand", DEMAND, demand_dir, demand_jobs))
    t0 = time.time()
    ok = True
    try:
        # Cargo trusts mtimes in a shared target even across trees. Invalidate both
        # the build script and the library (one crate root for both feature sets).
        for root in (sim / "build.rs", sim / "src/lib.rs"):
            os.utime(root)
        if sequential:
            for name, cmd, tgt, j in specs:
                log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
                p = subprocess.Popen(cmd, env=_mod_env(tgt, j), stdout=log, stderr=subprocess.STDOUT,
                                     shell=(os.name == "nt"), creationflags=CREATE_NO_WINDOW)
                rc = p.wait()
                log.seek(0)
                print(f"===== wasm {name}: exit {rc} =====")
                print(log.read())
                log.close()
                ok = ok and rc == 0
        else:
            runs = []
            for name, cmd, tgt, j in specs:
                log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
                p = subprocess.Popen(cmd, env=_mod_env(tgt, j), stdout=log, stderr=subprocess.STDOUT,
                                     shell=(os.name == "nt"), creationflags=CREATE_NO_WINDOW)
                runs.append((name, p, log))
            for name, p, log in runs:
                rc = p.wait()
                log.seek(0)
                print(f"===== wasm {name}: exit {rc} =====")
                print(log.read())
                log.close()
                ok = ok and rc == 0
        print(f"wasm built in {time.time() - t0:.0f} s ({'ok' if ok else 'FAILED'})", flush=True)
        if ok:
            check_track_exports(sim, app_dir)
            if source_hash(sim) != source:
                sys.exit(f"{sim} inputs changed during the WASM build")
            with open(MARK, "w", encoding="utf-8") as f:
                json.dump(dict(source=source, **module_hashes(app_dir)), f)
            # T-4199: the market's corridor file, as wasm:demand makes it (a failure only warns)
            subprocess.run(["node", "../tools/corridor_file.mjs"], creationflags=CREATE_NO_WINDOW)
    finally:
        if claim_name:
            win_pin.release_claimed()
            release_cores(claim_name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
