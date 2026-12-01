"""T-928: the published data's last good state, frozen, so a publish never waits for a batch.

    python -I pipeline/freeze.py [--label L] [--force] [--root DIR]   freeze the data now
    python -I pipeline/freeze.py list [--root DIR]                    the freezes, newest first
    python -I pipeline/freeze.py check [stamp] [--root DIR]           every frozen file still as frozen
    python -I pipeline/freeze.py build [stamp] [--tree DIR] [--out DIR] [--root DIR]
                                                                      the tree's app built on the freeze

A freeze is `data/frozen/<stamp>/`: `packs/` holds hard links to every file a production build
copies from data/packs (vite.config.ts: each registered zone's five files,
outlines.json, realms.geojson, market-drives.bin, real/*.save, realgraph/*.rgr and its index.json, place-index/), `game/` copies of the four data
files the app bundles (registry.json, market-rows.json, zone-aliases.json, zone-names.json), and
`manifest.json` each file's size and modified time. A hard link keeps a file as it was because every
pipeline writer replaces a file (a .part renamed over it) and none rewrites one in place; `check`
would show a writer that did. Links need the volume data/packs is on (NTFS: no space, seconds).

The runner freezes at the end of every run whose join ended clean, holding the packs lock
(`--locked`), after committing the game json it wrote (run_commit.py, T-4760), so a freeze matches a commit. By hand, a freeze takes the packs and registry locks, waits for gates under way and
refuses while a run is live, unless --force. The newest KEEP freezes stay. A registered zone
missing a file stops the freeze (it would not be a good state), and so does a registry that lacks a zone
HEAD's registry ships and zone-successors.json does not name (T-4767: a zone being rebuilt is out of the
registry on purpose until it gates, and a freeze taken then would publish saves naming it into nothing).
`--force` freezes anyway; `build` has no override.

`build`: in the tree (default maps/.tw-snap, the snapshot of a commit) the freeze's four game files
are laid over the tree's for the build only (`git checkout` puts the tree's back), and the market's
corridor file made for them and the freeze's drives (T-4199, the tree's own put back after), then Vite builds
with TW_PACKS=<freeze>/packs into --out (default artifacts/trainworld/publish/<stamp>/dist), which
gets `frozen.json` naming the freeze and the tree; `tools/deploy.py --dist <out>` publishes that.
The tree's wasm must be built already (its last `npm run build` made it). A build refuses a freeze whose
registry lacks a zone the tree's HEAD ships and the tree's zone-successors.json does not name.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import shared_lock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT.parent
KEEP = 3
GAME = ("registry.json", "market-rows.json", "zone-aliases.json", "zone-names.json")
ZONE_FILES = (".json", ".bin", ".boundary.geojson", ".places.json", ".market.json")


def frozen_dir(root):
    return Path(root) / "data" / "frozen"


def build_files(root):
    """Every data/packs file a production build copies (vite.config.ts), relative; and the
    registered zones' files that are missing."""
    packs = Path(root) / "data/packs"
    reg = shared_lock.read_json(Path(root) / "app/src/game/registry.json")
    want = [c["id"] + x for c in reg["cities"] for x in ZONE_FILES] + ["outlines.json"]
    have = [f for f in want if (packs / f).is_file()]
    if (packs / "realms.geojson").is_file():  # T-975: optional, as the app shows every zone without it
        have.append("realms.geojson")
    if (packs / "market-drives.bin").is_file():  # T-2054: optional, as the market takes the drive rule without it
        have.append("market-drives.bin")
    missing = [f for f in want if f not in have]
    for sub, ok in (("real", lambda n: n.endswith(".save")), ("realgraph", lambda n: n.endswith(".rgr") or n == "index.json"), ("outlines", lambda n: n.endswith(".json"))):
        if (packs / sub).is_dir():
            have += [f"{sub}/{n}" for n in sorted(os.listdir(packs / sub)) if ok(n)]
    index = packs / "place-index"  # T-4004: optional, as search then finds near towns only
    if (index / "index.json").is_file():
        have.append("place-index/index.json")
        have += [f"place-index/{t.name}/{n}" for t in sorted(index.iterdir()) if t.is_dir() for n in sorted(os.listdir(t))]
    return have, missing


def git_json(repo, rev, rel):
    """rel (from `repo`) as committed at rev, parsed; None when git cannot show it."""
    r = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:./{rel}"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else None


def unshipped(have, repo, rev="HEAD", table=None):
    """T-4767: the zone ids rev's registry ships that `have` (a registry's ids) lacks and the successor table does
    not name (a removal with an entry is deliberate: saves follow it). `repo` is a trainworld folder; the table
    defaults to its working zone-successors.json, so running zone_successors.py clears a refusal before any commit.
    None when rev's registry cannot be read: the callers refuse then, as a check that skips itself checks nothing."""
    shipped = git_json(repo, rev, "app/src/game/registry.json")
    if shipped is None:
        return None
    if table is None:
        f = Path(repo) / "app/src/game/zone-successors.json"
        table = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    return sorted(c["id"] for c in shipped["cities"] if c["id"] not in have and c["id"] not in table)


def lacks_message(lost, what, rev):
    if lost is None:
        return f"{what}: {rev}'s registry cannot be read through git, so a zone it ships could be missing"
    if not lost:
        return None
    return (f"{what} lacks {len(lost)} zone{'s' if len(lost) > 1 else ''} {rev}'s registry ships and zone-successors.json does not name: "
            f"{' '.join(lost[:12])}{' ...' if len(lost) > 12 else ''}. A zone being rebuilt is out of the registry on purpose "
            f"until its gate puts it back: wait for that, then freeze again. If dropping it is intended, run "
            f"python pipeline/zone_successors.py first")


def live_runs(root):
    """Runs alive now (their batch locks held), by name."""
    locks = Path(root) / "data/work/world_run/locks"
    return [p.stem for p in locks.glob("batch-*.lock") if shared_lock.is_held(p.stem, root)] if locks.is_dir() else []


def freeze(root=ROOT, label="", force=False, locked=False):
    root = Path(root)
    if not locked:
        runs = live_runs(root)
        if runs and not force:
            sys.exit(f"not frozen: {', '.join(runs)} live (a run's rows may be registered and not yet joined); --force to freeze anyway")
        with shared_lock.held("packs", "freeze.py", root=root):
            locks = root / "data/work/world_run/locks"
            while any(shared_lock.is_held(p.stem, root) for p in locks.glob("gate-*.lock")):
                time.sleep(5)  # a gate under way registers packs it may yet park
            with shared_lock.held("registry", "freeze.py", root=root):
                return _freeze(root, label, force)
    with shared_lock.held("registry", "freeze.py", root=root):
        return _freeze(root, label, force)


def _freeze(root, label, force):
    t0 = time.time()
    files, missing = build_files(root)
    have = {c["id"] for c in shared_lock.read_json(root / "app/src/game/registry.json")["cities"]}
    problem = lacks_message(unshipped(have, root), "not frozen: registry.json", "HEAD")
    if problem and not force:
        sys.exit(problem + "; --force freezes anyway")
    if problem:
        print(f"forced: {problem}", flush=True)
    if missing and not force:
        sys.exit(f"not frozen: {len(missing)} files the build copies are missing: {', '.join(missing[:8])}")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = frozen_dir(root)
    tmp = base / f"{stamp}.part"
    (tmp / "packs").mkdir(parents=True)
    (tmp / "game").mkdir()
    packs = root / "data/packs"
    man = {"stamp": stamp, "label": label, "made": datetime.datetime.now().isoformat(timespec="seconds"),
           "missing": missing, "files": {}}
    for rel in files:
        src, dst = packs / rel, tmp / "packs" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
        st = dst.stat()
        man["files"]["packs/" + rel] = [st.st_size, st.st_mtime_ns]
    for g in GAME:
        src = root / "app/src/game" / g
        if src.exists():
            shutil.copy2(src, tmp / "game" / g)
            st = (tmp / "game" / g).stat()
            man["files"]["game/" + g] = [st.st_size, st.st_mtime_ns]
    man["zones"] = len(json.loads((tmp / "game/registry.json").read_text(encoding="utf-8"))["cities"])
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(tmp, base / stamp)
    gone = []
    for old in sorted((p for p in base.iterdir() if p.is_dir() and not p.name.endswith(".part")), reverse=True)[KEEP:]:
        shutil.rmtree(old)
        gone.append(old.name)
    print(f"froze {len(files)} pack files and {sum(1 for k in man['files'] if k.startswith('game/'))} game files of "
          f"{man['zones']} zones as {base / stamp} in {time.time() - t0:.1f} s"
          f"{'; ' + str(len(missing)) + ' missing' if missing else ''}{'; removed ' + ' '.join(gone) if gone else ''}", flush=True)
    return base / stamp


def freezes(root=ROOT):
    base = frozen_dir(root)
    return sorted((p for p in base.iterdir() if p.is_dir() and not p.name.endswith(".part")), reverse=True) if base.is_dir() else []


def pick(root, stamp=None):
    fs = freezes(root)
    if not fs:
        sys.exit(f"no freezes in {frozen_dir(root)}")
    if stamp is None:
        return fs[0]
    for p in fs:
        if p.name == stamp:
            return p
    sys.exit(f"no freeze {stamp} in {frozen_dir(root)}")


def check(path):
    """[problems]: frozen files changed or gone since the freeze."""
    man = json.loads((Path(path) / "manifest.json").read_text(encoding="utf-8"))
    bad = []
    for rel, (size, mt) in man["files"].items():
        p = Path(path) / rel
        if not p.exists():
            bad.append(f"{rel} gone")
            continue
        st = p.stat()
        if st.st_size != size or st.st_mtime_ns != mt:
            bad.append(f"{rel} changed (a writer rewrote the file in place, so the live file changed too)")
    return bad


def build(path, tree, out):
    """The tree's app built on the freeze's data, into `out`."""
    path, tree, out = Path(path), Path(tree), Path(out)
    app = tree / "trainworld/app"
    bad = check(path)
    if bad:
        sys.exit(f"freeze {path.name} is not as frozen: {'; '.join(bad[:5])}")
    frozen_reg = json.loads((path / "game/registry.json").read_text(encoding="utf-8"))
    problem = lacks_message(unshipped({c["id"] for c in frozen_reg["cities"]}, tree / "trainworld"),
                            f"freeze {path.name}'s registry", "the tree's HEAD")
    if problem:
        sys.exit(f"no build: {problem}")
    rels = [f"trainworld/app/src/game/{g}" for g in GAME if (path / "game" / g).exists()]
    dirty = subprocess.run(["git", "-C", str(tree), "status", "--porcelain", "--", *rels], capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"{tree} has changes in the game data files, which a build on a freeze replaces for a while:\n{dirty}")
    if tree.resolve() == MAPS.resolve():  # the main tree's WASM is rebuilt after a sim/ landing (T-4881)
        shared_lock.wait_app(ROOT)
    vite = app / "node_modules/vite/bin/vite.js"
    if not vite.exists() or not (app / "src/wasm/track").is_dir():
        sys.exit(f"{app} lacks node_modules or its wasm: run its `npm run build` once first")
    commit = subprocess.run(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    corridors = app / "src/game/market-corridors.bin"
    own = corridors.read_bytes() if corridors.is_file() else None
    try:
        for g in GAME:
            if (path / "game" / g).exists():
                shutil.copyfile(path / "game" / g, app / "src/game" / g)
        # T-4199: the market's corridor file for the freeze's rows and drives (the tree's own put back after)
        # (a publish's file that browsers refuse keeps the right figures but loses the speed, with nothing to show it:
        # a stale fareBits.json, missing drives or a failed script stop the build here)
        drives = path / "packs/market-drives.bin"
        if not drives.is_file():
            sys.exit(f"{drives} is missing: the corridor file needs the freeze's routed drives")
        made = subprocess.run(["node", str(tree / "trainworld/tools/corridor_file.mjs"), "--strict", "--need-drives"], cwd=str(app),
                              env=dict(os.environ, TW_MARKET_DRIVES=str(drives)),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if made.returncode or not corridors.is_file() or corridors.stat().st_mtime < t0:
            sys.exit(f"corridor_file.mjs failed ({made.returncode}); no build on a file browsers would refuse")
        file_bytes = corridors.read_bytes()
        p = subprocess.run(["node", str(vite), "build", "--outDir", str(out), "--emptyOutDir"], cwd=str(app),
                           env=dict(os.environ, TW_PACKS=str(path / "packs")))
    finally:
        subprocess.run(["git", "-C", str(tree), "checkout", "--", *rels], check=True)
        if own is None:
            corridors.unlink(missing_ok=True)
        else:
            corridors.write_bytes(own)
    if p.returncode:
        sys.exit(f"vite build failed ({p.returncode})")
    sha = hashlib.sha256(file_bytes).hexdigest()
    if not any(hashlib.sha256(a.read_bytes()).hexdigest() == sha for a in (out / "assets").glob("market-corridors*.bin")):
        sys.exit("the build holds no copy of the corridor file made for it (assets/market-corridors*.bin)")
    bad = check(path)
    if bad:
        sys.exit(f"freeze {path.name} changed during the build: {'; '.join(bad[:5])}")
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    (out / "frozen.json").write_text(json.dumps({"task": "T-928", "freeze": str(path), "stamp": man["stamp"], "label": man["label"],
                                                 "zones": man["zones"], "tree": str(tree), "app": str(app), "commit": commit,
                                                 "corridors": {"sha256": sha, "world": file_bytes[8:16].hex(), "drives": file_bytes[16:24].hex(), "src": file_bytes[24:32].hex()},
                                                 "built": datetime.datetime.now().isoformat(timespec="seconds")}, indent=1), encoding="utf-8")
    print(f"built {commit} of {tree} on freeze {man['stamp']} ({man['label'] or 'no label'}, {man['zones']} zones) into {out} "
          f"in {time.time() - t0:.0f} s", flush=True)


def main(argv):
    def opt(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    root = Path(opt("--root", ROOT)).resolve()
    valued = {i for i, a in enumerate(argv) if i and argv[i - 1] in ("--root", "--label", "--tree", "--out")}
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in valued]
    cmd = pos[0] if pos else "freeze"
    if cmd == "freeze":
        freeze(root, opt("--label", ""), "--force" in argv, "--locked" in argv)
    elif cmd == "list":
        for p in freezes(root):
            man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            print(f"{p.name}  {man['label'] or '-':24} {man['zones']} zones, {len(man['files'])} files{'  ' + str(len(check(p))) + ' changed' if check(p) else ''}")
    elif cmd == "check":
        p = pick(root, pos[1] if len(pos) > 1 else None)
        bad = check(p)
        print(f"{p.name}: " + ("as frozen" if not bad else f"{len(bad)} changed: " + "; ".join(bad[:10])))
        sys.exit(1 if bad else 0)
    elif cmd == "build":
        p = pick(root, pos[1] if len(pos) > 1 else None)
        build(p, Path(opt("--tree", MAPS / ".tw-snap")), Path(opt("--out", MAPS / "artifacts/trainworld/publish" / p.name / "dist")))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
