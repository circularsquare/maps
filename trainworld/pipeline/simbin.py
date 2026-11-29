"""The sim crate's binaries, run or built through cargo for the pipeline (T-1114).

`root` is the caller's tree root, taken at call time so a `world_run.py --root` step builds into
that tree. TW_SIM_DIR names a copy of sim/ to build from while the tree's own is mid-edit, with
TW_CARGO_TARGET_DIR a target of its own so the shared binaries are not overwritten.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path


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


def exe(root, name, jobs="3"):
    """The binary `name`'s path, built first if its code changed."""
    e = env(root, jobs)
    subprocess.run([_cargo(e), "build", "--quiet", "--release", "--features", "demand", "--bin", name,
                    "--manifest-path", _manifest(root)], env=e, check=True)
    return Path(e["CARGO_TARGET_DIR"]) / "release" / (name + (".exe" if os.name == "nt" else ""))
