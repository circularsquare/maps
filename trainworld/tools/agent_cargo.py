"""Agents' fast Rust builds (T-3664): the `agent` cargo profile (sim/Cargo.toml: no LTO, incremental), with the
cores claimed in the ledger for the run and released after.

    python trainworld/tools/agent_cargo.py test    both suites: cargo test --profile agent, then with --features demand --lib
    python trainworld/tools/agent_cargo.py wasm    the tree's two WASM modules (npm run wasm:agent); stamps app/src/wasm/.sim-tree
                                                   with the sim/ they came from, so agent-tree.mjs knows when they are stale
    python trainworld/tools/agent_cargo.py check   cargo check of everything the two suites and the two WASM modules compile (T-4996):
                                                   no code generation, so seconds after the first run; landing runs it when sim/ changed
    python trainworld/tools/agent_cargo.py cargo <args>    any other cargo command, run from trainworld/sim

Run from anywhere; it works on the tree this file is in. Never ships: landing, 8800 and deploy use release/wasm.

A tree made by agent-tree.mjs has no Rust build folder yet (T-4672): the first run here copies the warm one kept from an earlier
tree (.tw-trees/_seed/target) into the tree's trainworld/sim/target, so the first build recompiles only the sim crate. Each tree
builds in its own folder; they are never shared (see agent-tree.mjs for why). TW_NO_SEED=1 skips the copy.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the tree's root
MAPS_CORES = os.path.join(TREE, "cores.py")   # finds the shared ledger itself from a worktree
SIM = os.path.join(TREE, "trainworld", "sim")
APP = os.path.join(TREE, "trainworld", "app")
WANT = 3
# What `check` compiles: the track module's features with every target (lib, tests, bins), then the demand module's, then the
# demand features with every target (the suites' second run, and the pipeline's bins).
CHECKS = (["--all-targets"], ["--all-targets", "--features", "demand"], ["--lib", "--no-default-features", "--features", "demand"])


def seed_target():
    """Copies the warm Rust target into a tree that has built nothing yet (a main-tree run, or a tree with its own, is left alone)."""
    trees = os.path.dirname(TREE)
    seed = os.path.join(trees, "_seed", "target")
    tgt = os.path.join(SIM, "target")
    if os.path.basename(trees) != ".tw-trees" or os.environ.get("TW_NO_SEED") or not os.path.isdir(seed):
        return
    if any(os.path.exists(os.path.join(tgt, *p)) for p in (("agent",), ("wasm32-unknown-unknown", "agent"))):
        return
    if not shutil.which("robocopy"):
        return
    t0 = time.time()
    rc = subprocess.call(["robocopy", seed, tgt, "/E", "/MT:8", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/NC", "/NS"])
    if rc >= 8:
        print("the warm Rust cache could not be copied; building from nothing (several minutes)", file=sys.stderr)
    else:
        print(f"warm Rust cache copied in {round(time.time() - t0)} s")


def sim_tree():
    """The git hash sim/ would have if committed as it is now (what agent-tree.mjs compares with the sim/ it lands on), or None."""
    tmp = tempfile.mkdtemp(prefix="simtree-")
    env = dict(os.environ, GIT_INDEX_FILE=os.path.join(tmp, "index"))
    try:
        for args in (["read-tree", "HEAD"], ["add", "-A", "--", "trainworld/sim"]):
            subprocess.run(["git", "-C", TREE] + args, env=env, check=True, capture_output=True)
        out = subprocess.run(["git", "-C", TREE, "write-tree", "--prefix=trainworld/sim"], env=env, check=True,
                             capture_output=True, text=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def claim(name):
    r = subprocess.run([sys.executable, MAPS_CORES, "claim", str(WANT), name, "--pid", str(os.getpid()),
                        "--min", "2", "Rust build"], stdout=subprocess.PIPE, text=True)   # stderr: the waiting line
    if r.returncode:
        sys.exit("no cores from the ledger (see above); not building")
    last = (r.stdout.strip().splitlines() or ["1"])[-1]
    try:
        return max(1, min(WANT, int(last.split()[0])))
    except ValueError:
        return 1


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("test", "check", "wasm", "cargo"):
        sys.exit(__doc__)
    name = "rust-" + os.path.basename(TREE)
    seed_target()
    jobs = claim(name)
    # wasm-pack's wasm-opt otherwise takes every core, outside the claim (7 cores seen 11-21).
    env = dict(os.environ, CARGO_BUILD_JOBS=str(jobs), BINARYEN_CORES=str(jobs))
    cargo_bin = os.path.join(os.environ.get("USERPROFILE", ""), ".cargo", "bin")
    env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    sh = os.name == "nt"
    rc = 0
    try:
        if sys.argv[1] == "test":
            for extra in ([], ["--features", "demand", "--lib"]):
                rc = subprocess.call(["cargo", "test", "--profile", "agent"] + extra, cwd=SIM, env=env, shell=sh)
                if rc:
                    break
        elif sys.argv[1] == "check":
            for extra in CHECKS:
                rc = subprocess.call(["cargo", "check", "--profile", "agent"] + extra + sys.argv[2:], cwd=SIM, env=env, shell=sh)
                if rc:
                    break
        elif sys.argv[1] == "wasm":
            built_from = sim_tree()   # before the build: sim/ edited while it runs leaves a stamp that no longer matches
            rc = subprocess.call(["npm", "run", "wasm:agent", "--prefix", APP], env=env, shell=sh)
            if rc == 0 and built_from:
                with open(os.path.join(APP, "src", "wasm", ".sim-tree"), "w") as f:
                    f.write(built_from + "\n")
        else:
            rc = subprocess.call(["cargo"] + sys.argv[2:], cwd=SIM, env=env, shell=sh)
    finally:
        subprocess.run([sys.executable, MAPS_CORES, "release", name], capture_output=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
