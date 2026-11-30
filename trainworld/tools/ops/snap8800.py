"""Rebuild 8800 at a commit: runs checks/snapbuild.cmd (or snapbuild-frozen.cmd with a freeze) from the maps root,
then writes the new build id to notes/board-live.json (tasks.py set --build). While it builds it holds
trainworld/data/work/snapbuild.lock ({pid, since}): the build hard-links data/packs into dist, so a pack writer
(tools/rebuildq.py) does not start meanwhile. A second build refuses while the first one's owner lives (T-4760).
With no freeze given while a world run, light pass or freeze owns data/packs (rebuildq's rule), the newest freeze in
data/frozen is used when its game json (freeze.GAME) is the commit's, so its packs fit the build's registry (Gemini's
point 5, T-4760); when it is older, nothing is built and the message says so: name a freeze, or --live for the live packs.

A named freeze whose registry lacks a zone the commit ships (and its zone-successors.json does not name) is refused too.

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
import shared_lock  # noqa: E402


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
    if len(argv) == 1 and not live:
        owner = rebuildq.run_owns_packs()
        if owner:
            fs = freeze.freezes(MAPS / "trainworld")
            if not fs:
                print(f"{owner}, and data/frozen has no freeze: 8800 not rebuilt (name a freeze, --live, or wait for the run)")
                return 1
            off = unlike(fs[0], argv[0])
            if off:
                print(f"{owner}; the newest freeze, {fs[0].name}, has other {', '.join(off)} than {argv[0][:9]}, so its packs would not "
                      f"fit the build's registry: 8800 not rebuilt. Name a freeze that fits, --live for the live packs, or wait for the run")
                return 1
            argv = [argv[0], fs[0].name]
            print(f"{owner}: building with the newest freeze, {fs[0].name} (its game json is {argv[0][:9]}'s)")
    if len(argv) == 2:  # a named freeze: its registry must not lack a zone the commit ships (T-4767)
        reg = json.loads((freeze.pick(MAPS / "trainworld", argv[1]) / "game/registry.json").read_text(encoding="utf-8"))
        table = freeze.git_json(MAPS / "trainworld", argv[0], "app/src/game/zone-successors.json") or {}
        problem = freeze.lacks_message(freeze.unshipped({c["id"] for c in reg["cities"]}, MAPS / "trainworld", argv[0], table),
                                       f"freeze {argv[1]}'s registry", f"{argv[0][:9]}")
        if problem:
            print(f"8800 not rebuilt: {problem}; or name another freeze, or --live")
            return 1
    script = "snapbuild.cmd" if len(argv) == 1 else "snapbuild-frozen.cmd"
    cmd = ["cmd", "/c", str(Path("trainworld") / "checks" / script), *argv]
    lock = MAPS / "trainworld" / "data" / "work" / "snapbuild.lock"
    held = take_lock(lock)
    if held:
        print(f"another 8800 build holds {lock} (pid {held.get('pid')}, since {held.get('since')}): not started")
        return 1
    out = open(log, "w", encoding="utf-8", errors="replace") if log else None
    try:
        # CREATE_NO_WINDOW: started from a console-less parent, cmd would otherwise open a window on her screen
        rc = subprocess.run(cmd, cwd=str(MAPS), stdout=out, stderr=subprocess.STDOUT if out else None,
                            creationflags=0x08000000).returncode
    finally:
        lock.unlink(missing_ok=True)
        if out:
            out.close()
    if log:
        print(Path(log).read_text(encoding="utf-8", errors="replace")[-300:])
    if rc == 0:
        # the board's Builds row shows what 8800 runs
        subprocess.run([sys.executable, str(MAPS / "trainworld" / "tools" / "tasks.py"), "set", "--build", f"8800={argv[0][:8]}"],
                       cwd=str(MAPS))
    print(f"exit {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
