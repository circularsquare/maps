"""Rebuild 8800 at a commit: runs checks/snapbuild.cmd (or snapbuild-frozen.cmd with a freeze) from the maps root,
then writes the new build id to notes/board-live.json (tasks.py set --build). While it builds it holds
trainworld/data/work/snapbuild.lock ({pid, since}): the build hard-links data/packs into dist, so a pack writer
(tools/rebuildq.py) does not start meanwhile. A second build refuses while the first one's owner lives (T-4760).
With no freeze given (and without --live), snap8800 builds on the newest freeze in data/frozen whose game json
(freeze.GAME) equals the commit's (T-5896: master's game json is synced from the newest freeze, while live data/packs
may hold an in-progress, stopped or faulted run). If freezes exist and none matches, nothing is built and the message
says so (sync master with run_commit.py sync, name a freeze, or pass --live).

A commit whose sim/ has not passed the full Rust tests is refused (tools/master_tests.py).
A named freeze whose registry lacks a zone the commit ships (and its zone-successors.json does not name) is refused too.

T-5435: the build bundles the commit's registry.json and market-rows.json over the packs it links (the freeze's or
live data/packs), so a build whose zones those packs do not fit (pack_integrity.py) is refused, naming the zones.

T-5436: a successful build then asks checks/load-invariants.mjs whether its load invariants are due on it
(T-5478: and checks/walk.mjs whether a camera walk is).

Usage: venv\Scripts\python.exe trainworld/tools/ops/snap8800.py <commit> [<freeze> | --live] [--log <file>]
"""
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

MAPS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rebuildq  # noqa: E402  (also puts pipeline/ on the path)
import freeze  # noqa: E402
import master_tests  # noqa: E402
import pack_integrity  # noqa: E402
import shared_lock  # noqa: E402
import win_pin  # noqa: E402

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CLAIM_NAME = "snap8800"
CLAIM_WANT = 8
CLAIM_MIN = 2


def claim_cores(want=CLAIM_WANT, low=CLAIM_MIN, name=CLAIM_NAME):
    """Claim cores via cores.py unless TW_CORES is already set by a caller. Returns (granted, claimed_here)."""
    if os.environ.get("TW_CORES"):
        try:
            return max(1, int(os.environ["TW_CORES"])), False
        except ValueError:
            pass
    r = subprocess.run(
        [sys.executable, str(MAPS / "cores.py"), "claim", str(want), name, "--pid", str(os.getpid()),
         "--min", str(low), "8800 build"],
        cwd=str(MAPS),
        stdout=subprocess.PIPE,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if r.returncode:
        print("no cores from the ledger; 8800 build not started", file=sys.stderr)
        return None, False
    last = (r.stdout.strip().splitlines() or ["2"])[-1]
    try:
        return max(1, min(want, int(last.split()[0]))), True
    except ValueError:
        return 2, True


def release_cores(name=CLAIM_NAME):
    subprocess.run(
        [sys.executable, str(MAPS / "cores.py"), "release", name],
        cwd=str(MAPS),
        capture_output=True,
        creationflags=CREATE_NO_WINDOW,
    )


def build_env(granted):
    per_mod = max(1, int(granted) // 2)
    return dict(
        os.environ,
        TW_CORES=str(int(granted)),
        CARGO_BUILD_JOBS=str(per_mod),
        BINARYEN_CORES=str(per_mod),
        RAYON_NUM_THREADS=str(int(granted)),
    )


def take_lock(lock):
    """The build lock, made only when free: a live owner's refuses; a dead or 45-minute-old one is taken over."""
    body = json.dumps({"pid": os.getpid(), "since": datetime.datetime.now().isoformat(timespec="seconds")})
    for _ in range(3):
        try:
            with open(lock, "x", encoding="utf-8") as f:
                f.write(body)
            return None
        except FileExistsError:
            if shared_lock.lock_file_live(lock):
                try:
                    return json.loads(lock.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return {"pid": "?"}
            lock.unlink(missing_ok=True)
    return {"pid": "?"}


def unlike(frozen, commit):
    """The game json files (freeze.GAME) in which a freeze differs from the commit's committed copies."""
    off = []
    for g in freeze.GAME:
        mine = frozen / "game" / g
        if not mine.is_file():
            continue
        r = subprocess.run(["git", "-C", str(MAPS), "show", f"{commit}:trainworld/app/src/game/{g}"], capture_output=True)
        if r.returncode or r.stdout.replace(b"\r\n", b"\n") != mine.read_bytes().replace(b"\r\n", b"\n"):
            off.append(g)
    return off


def main(argv):
    win_pin.pin_self()
    log = None
    if "--log" in argv:
        i = argv.index("--log")
        log = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    live = "--live" in argv
    argv = [a for a in argv if a != "--live"]
    if not argv or len(argv) > 2 or (live and len(argv) > 1):
        print(__doc__)
        return 2
    if untested := master_tests.refusal(argv[0], MAPS):
        print(f"8800 not rebuilt: {untested}")
        return 1
    if len(argv) == 1 and not live:
        owner = rebuildq.run_owns_packs()
        fs = freeze.freezes(MAPS / "trainworld")
        match = next((p for p in fs if not unlike(p, argv[0])), None)
        if match is not None:
            argv = [argv[0], match.name]
            print(f"building with freeze {match.name} (its game json matches {argv[0][:9]})")
        elif owner or fs:
            prefix = f"{owner}; " if owner else ""
            if not fs:
                print(f"{prefix}data/frozen has no freeze: 8800 not rebuilt (name a freeze, --live, or wait for the run)")
            else:
                off = unlike(fs[0], argv[0])
                print(f"{prefix}no freeze in data/frozen matches {argv[0][:9]}'s game json (newest {fs[0].name} differs in "
                      f"{', '.join(off)}): 8800 not rebuilt. Sync master (venv\\Scripts\\python.exe "
                      f"trainworld/pipeline/run_commit.py sync), name a freeze, or pass --live")
            return 1
    frozen_path = None
    if len(argv) == 2:  # a named freeze: its registry must not lack a zone the commit ships (T-4767)
        frozen_path = freeze.pick(MAPS / "trainworld", argv[1])
        reg = json.loads((frozen_path / "game/registry.json").read_text(encoding="utf-8"))
        table = freeze.git_json(MAPS / "trainworld", argv[0], "app/src/game/zone-successors.json") or {}
        problem = freeze.lacks_message(freeze.unshipped({c["id"] for c in reg["cities"]}, MAPS / "trainworld", argv[0], table),
                                       f"freeze {argv[1]}'s registry", f"{argv[0][:9]}")
        if problem:
            print(f"8800 not rebuilt: {problem}; or name another freeze, or --live")
            return 1
    packs = frozen_path / "packs" if frozen_path else MAPS / "trainworld" / "data" / "packs"
    man = json.loads((frozen_path / "manifest.json").read_text(encoding="utf-8")) if frozen_path else {}
    # C (T-5897): trust manifest pack_fit when the commit's game json equals the freeze's; run pack_integrity otherwise
    if not (frozen_path and man.get("pack_fit") is True and not unlike(frozen_path, argv[0])):
        reg, rows = pack_integrity.load_game(argv[0], repo=MAPS / "trainworld")
        fit = pack_integrity.check(reg, rows, packs, packs / "market-drives.bin")
        if not fit.ok():
            print(f"{argv[0][:9]}'s registry.json and market-rows.json do not fit {packs}: {fit.short()}")
            print("\n".join(fit.lines()))
            print("8800 not rebuilt: sync master (venv\\Scripts\\python.exe trainworld/pipeline/run_commit.py sync), "
                  "name a freeze that fits, or pass --live")
            return 1
    script = "snapbuild.cmd" if len(argv) == 1 else "snapbuild-frozen.cmd"
    cmd = ["cmd", "/c", str(Path("trainworld") / "checks" / script), *argv]
    lock = MAPS / "trainworld" / "data" / "work" / "snapbuild.lock"
    held = take_lock(lock)
    if held:
        print(f"another 8800 build holds {lock} (pid {held.get('pid')}, since {held.get('since')}): not started")
        return 1
    out = None
    claimed = False
    try:
        granted, claimed = claim_cores()
        if granted is None:
            return 2
        if claimed:
            win_pin.pin_claimed(granted)
        env = build_env(granted)
        out = open(log, "w", encoding="utf-8", errors="replace") if log else None
        # CREATE_NO_WINDOW: started from a console-less parent, cmd would otherwise open a window on her screen
        rc = subprocess.run(cmd, cwd=str(MAPS), env=env, stdout=out, stderr=subprocess.STDOUT if out else None,
                            creationflags=CREATE_NO_WINDOW).returncode
    finally:
        if claimed:
            win_pin.release_claimed()
            release_cores()
        lock.unlink(missing_ok=True)
        if out:
            out.close()
    if log:
        print(Path(log).read_text(encoding="utf-8", errors="replace")[-300:])
    if rc == 0:
        # the board's Builds row shows what 8800 runs
        subprocess.run([sys.executable, str(MAPS / "trainworld" / "tools" / "tasks.py"), "set", "--build", f"8800={argv[0][:8]}"],
                       cwd=str(MAPS))
        # T-5436: the load invariants on this build, at most once per 4 h and only when workers, loading or demand changed;
        # whatever happens to it, the build stands
        try:
            subprocess.run(["node", str(MAPS / "trainworld" / "checks" / "load-invariants.mjs"), "due", argv[0]],
                           cwd=str(MAPS), creationflags=CREATE_NO_WINDOW, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"load invariants: not asked ({e})")
        # T-5478: the camera walk on this build, started hidden when track, map or UI code changed; the build stands whatever happens
        try:
            subprocess.run(["node", str(MAPS / "trainworld" / "checks" / "walk.mjs"), "due", argv[0]],
                           cwd=str(MAPS), creationflags=CREATE_NO_WINDOW, timeout=120)
        except (OSError, subprocess.SubprocessError) as e:
            print(f"walk: not asked ({e})")
    # the old build, renamed by snapbuild.cmd: deleted here, since a delete started before release_claimed is cut short when
    # this process ends, and deploy.py refuses a .tw-snap with a leftover folder in it
    for trash in (MAPS / ".tw-snap" / "trainworld" / "app").glob("dist-trash-*"):
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(trash)], cwd=str(MAPS), creationflags=CREATE_NO_WINDOW)
    print(f"exit {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
