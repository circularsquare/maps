"""T-928: the published data's last good state, frozen, so a publish never waits for a batch.

    python -I pipeline/freeze.py [--label L] [--force] [--root DIR]   freeze the data now
    python -I pipeline/freeze.py list [--root DIR]                    the freezes, newest first, what each carries,
                                                                      published channels, publishable or why not
    python -I pipeline/freeze.py uploaded <stamp> <prefix> [--root DIR] record a data upload from this freeze
    python -I pipeline/freeze.py keep <stamp> "<why>" | --off [--root DIR]
                                                                      mark a freeze kept (rotation skips it) or clear it
    python -I pipeline/freeze.py check [stamp] [--root DIR]           every frozen file still as frozen
    python -I pipeline/freeze.py moved [stamp] [--root DIR]           refresh the comparison with the latest publish
    python -I pipeline/freeze.py build [stamp] [--check] [--tree DIR] [--out DIR] [--root DIR]
                                                                      the tree's app built on the freeze
    python -I pipeline/freeze.py shipped [--root DIR]                 ids once shipped the registry lacks: pending, lost (json)
    python -I pipeline/freeze.py seed-shipped [--root DIR]            (re)write pipeline/zones_shipped.json from HEAD and
                                                                      every freeze, keeping the ids it holds

A freeze is `data/frozen/<stamp>/`: `packs/` holds hard links to every file a production build
copies from data/packs (vite.config.ts: each registered zone's five files,
outlines.json, realms.geojson, market-drives.bin, market-zones.bin, real/*.save, *.names.json and *.regions.json, realgraph/*.rgr and its index.json, place-index/), `game/` copies of the data
files the app bundles (`GAME`; country-arcs.json and the shares in attractions.json are made here from the freeze's own
files, and the checkout's attractions.json gets its shares from here), and
`manifest.json` each file's size and modified time. A hard link keeps a file as it was because every
pipeline writer replaces a file (a .part renamed over it) and none rewrites one in place; `check`
would show a writer that did. Links need the volume data/packs is on (NTFS: no space, seconds).

The runner freezes at the end of every run whose join ended clean, holding the packs lock
(`--locked`), then syncs master's game json from the freeze's copies (run_commit.py sync, T-5896), so master matches the newest freeze. By hand, a freeze takes the packs and registry locks, waits for gates under way and
refuses while a run is live, unless --force. The newest KEEP freezes stay, plus the newest publishable one,
any marked kept and those whose uploads the committed live or beta page serves. A registered zone
missing a file stops the freeze (it would not be a good state). So does a registry lacking a zone ever shipped
(T-5705, `classify`) whose successor chain (zone-successors.json) ends neither at a registered zone or an entry of
none (resolved) nor at a plan row being rebuilt (pending): such a zone is lost. A pending zone is carried: the freeze
stays the working state, and `carried/` holds the zone's five files (hard links from the newest freeze holding them,
its `packs/` or `carried/`) and `carried/entries.json` its game json entries, the manifest `carried` {id: name, country, status, since,
files}; nothing carried enters a build. Ever shipped (`baseline`) is pipeline/zones_shipped.json (in git, written by
every run commit) with HEAD's registry and the newest freeze's, its carried zones included. `--force` freezes past
lost zones or missing files; a publish build has no override.

A freeze is publishable (manifest `publishable`, `publishable_at()` the rule, T-5705 A1) only when, judged against the
world as it was when it was made, it lacks no zone once shipped (its manifest records `carried`, `dropped` by --force and
`unchecked`; a freeze made before that record gets it from classify as of the last commit before it), lacks no file the
build copies, has no fit hold and holds the intercity drive table (market-drives.bin): publish builds and tools/deploy.py refuse any other,
naming the zones. `list` shows which are.

`build`: in the tree (default maps/.tw-snap, the snapshot of a commit) the freeze's game files
are laid over the tree's for the build only (after it, done or failed, those HEAD has are checked out and those it
lacks deleted), and the market's
corridor file made for them and the freeze's drives (T-4199, the tree's own put back after), then Vite builds
with TW_PACKS=<freeze>/packs into --out (default artifacts/trainworld/publish/<stamp>/dist), which
gets `frozen.json` naming the freeze and the tree; `tools/deploy.py --dist <out>` publishes that.
The tree's wasm is built full first unless it is already (tools/snap_wasm.py --if-light). A publish build carries the
freeze's real network starts converted to the tree's save format, from `starts/` beside <out> (realnet.py resave, T-6338;
the freeze keeps its own), and stops if converting changes a line, its stops or trains. It refuses a freeze whose
registry lacks a zone the tree's HEAD ships and the tree's zone-successors.json does not name.
`build --check` skips both publish gates, links packs under artifacts/trainworld/riders/<stamp>/dist by default
and marks frozen.json so deploy refuses the result. It tells vite.config.ts (TW_CHECK_BUILD) to build an older
freeze whose outlines lack the map's clear shapes, which a publish build refuses.
A publish build is made with hidden source maps and leaves none in <out>: its scripts and their maps are kept under
artifacts/trainworld/release-maps/<build id>/ (the newest KEPT_BUILDS), for tools/error_line.mjs.
"""
import contextlib
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).parent))
import checkout  # noqa: E402
import attraction_shares  # noqa: E402
import country_arcs  # noqa: E402
import fit_board  # noqa: E402
import shared_lock  # noqa: E402
import progress  # noqa: E402  tools/, which shared_lock puts on the path

ROOT = Path(__file__).resolve().parents[1]
MAPS = checkout.MAPS
WEBSITE = MAPS.parent / "website"
SITE_DIR = "trainsworld"
CHANNELS = {"live": SITE_DIR, "beta": f"{SITE_DIR}/beta"}
KEEP = 3
MOVED_BAR = 0.2
CARRIED_GAME = ("registry.json", "market-rows.json", "zone-aliases.json", "zone-names.json", "zone-shown.json")
# T-5897 (S1): one list of every app/src/game file the pipeline writes; frozen, synced to master, and overlaid on builds.
GAME = (*CARRIED_GAME, attraction_shares.NAME, country_arcs.NAME, "local-splits.json", "realms.json", "start-difficulty.json", "zone-successors.json")
ZONE_FILES = (".json", ".bin", ".boundary.geojson", ".places.json", ".market.json")
SHIPPED = "pipeline/zones_shipped.json"
STEP_TAIL = 30
RELEASE_MAPS = "artifacts/trainworld/release-maps"
KEPT_BUILDS = 15  # about 30 MB each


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
    # T-2054: optional, as the market takes the drive rule without them; `pack_fit` refuses one without the other
    have += [f for f in ("market-drives.bin", "market-zones.bin") if (packs / f).is_file()]
    missing = [f for f in want if f not in have]
    for sub, ok in (("real", lambda n: n.endswith((".save", ".names.json", ".regions.json"))), ("realgraph", lambda n: n.endswith(".rgr") or n == "index.json"), ("outlines", lambda n: n.endswith(".json"))):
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


def shipped_row(c):
    return {"name": c.get("name", ""), "center": c.get("center") or [c["origin"]["lon"], c["origin"]["lat"]]}


def read_shipped(root):
    f = Path(root) / SHIPPED
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def write_shipped(root, rows):
    """One id a line, so a commit's diff shows the ids it adds and drops."""
    f = Path(root) / SHIPPED
    tmp = f.with_suffix(".part")
    body = ",\n".join(f" {json.dumps(z)}: {json.dumps(rows[z], ensure_ascii=False)}" for z in sorted(rows))
    tmp.write_text("{\n" + body + "\n}\n", encoding="utf-8")
    os.replace(tmp, f)


def registry_rows(regs):
    """id -> shipped_row, the first registry naming an id giving its row."""
    out = {}
    for reg in regs:
        for c in reg["cities"]:
            out.setdefault(c["id"], shipped_row(c))
    return out


def baseline(root):
    """T-5705, T-5896: id -> {name, center} of every zone ever shipped: pipeline/zones_shipped.json (in git: it remembers
    an id a freeze dropped mid-rebuild) and the newest freeze's registry with its carried zones (master equals the newest
    freeze via run_commit.sync). None when zones_shipped.json cannot be read: the callers refuse then, as a check that
    skips itself checks nothing."""
    rows = read_shipped(root)
    if rows is None:
        return None
    fs = freezes(root)
    return {**rows, **registry_rows([freeze_cities(p) for p in fs[:1]])}


def freeze_cities(path):
    """A freeze's registry with its carried zones' entries, as a registry."""
    return {"cities": list(game_entries(path, ("registry.json",))["registry.json"].values())}


def game_entries(path, files=CARRIED_GAME):
    """{game file: {zone id: entry}} of the freeze at `path`, its carried zones' entries included."""
    out = {}
    for g in files:
        f = Path(path) / "game" / g
        got = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        out[g] = {c["id"]: c for c in got.get("cities", [])} if g == "registry.json" else got
    f = Path(path) / "carried/entries.json"
    carried = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    return {g: {**out[g], **carried.get(g, {})} for g in files}


def pack_fit(path):
    """T-5897 (S1): pack_integrity.check on a freeze directory's own game/ and packs/ (including its drives table's two files)."""
    ops = str(ROOT / "tools/ops")
    if ops not in sys.path:
        sys.path.insert(0, ops)
    import pack_integrity
    path = Path(path)
    reg = json.loads((path / "game/registry.json").read_text(encoding="utf-8"))
    rows_f = path / "game/market-rows.json"
    rows = json.loads(rows_f.read_text(encoding="utf-8")) if rows_f.is_file() else {}
    return pack_integrity.check(reg, rows, path / "packs", path / "packs/market-drives.bin")


def fit_ok(path):
    """T-5897 (S1): (ok, lines) for a freeze's pack fit. Trusts manifest `pack_fit` when present (written at freeze
    time; freeze.check catches any later mutation), falling back to pack_fit() only for older manifests."""
    path = Path(path)
    man = read_manifest(path)
    if "pack_fit" in man:
        return bool(man["pack_fit"]), list(man.get("pack_mismatch") or [])
    fit = pack_fit(path)
    return fit.ok(), fit.lines()


def seed_shipped(root):
    """The one-time seed of zones_shipped.json, and its rebuild if it is ever lost: HEAD's registry and every freeze's."""
    regs = [git_json(root, "HEAD", "app/src/game/registry.json")] + [freeze_cities(p) for p in freezes(root)]
    if regs[0] is None:
        sys.exit("HEAD's registry cannot be read through git")
    rows = {**(read_shipped(root) or {}), **registry_rows(regs)}
    write_shipped(root, rows)
    return rows


def tracked(root, rel, rev, empty):
    """rel (from root) in the working tree, or as committed at rev; `empty` when it is not there."""
    if rev is not None:
        got = git_json(root, rev, rel)
        return empty if got is None else got
    f = Path(root) / rel
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else empty


def plan_rows(root, rev=None):
    return {r["id"]: r for r in tracked(root, "pipeline/world_plan.json", rev, {"metros": []})["metros"]}


def rebuilding(root, rev=None):
    """Plan rows a gate will register (with units, not shipped): planned, held, built, gated or parked."""
    return {z for z, r in plan_rows(root, rev).items() if r.get("units") and r.get("status") != "shipped"}


def classify(have, root, base, rev=None):
    """T-5705: (pending, lost), the ids of the baseline `base` that `have` (a registry's ids) lacks, each followed through
    zone-successors.json as saveFile's zoneNow does. Ending at a registered zone or an entry of none: resolved (in
    neither list). Ending at a row being rebuilt (`rebuilding`): pending, as its gate puts it back. Anything else (a
    shipped row the registry lacks, no row and no entry, a loop): lost. None when the baseline could not be read.
    Plan and successors are the working tree's, or as committed at `rev`."""
    if base is None:
        return None
    table, rows = successor_table(root, rev), rebuilding(root, rev)
    pending, lost = [], []
    for zid in sorted(set(base) - set(have)):
        z, looped = chain_end(zid, have, table)
        if z is not None and z not in have:
            (pending if z in rows and not looped else lost).append(zid)
    return pending, lost


def successor_table(root, rev=None):
    return tracked(root, "app/src/game/zone-successors.json", rev, {})


def chain_end(z, have, table):
    """(where z's successor chain stops: a registered id, None, or an id with no entry; whether it looped)."""
    seen = set()
    while z is not None and z not in have and z in table and z not in seen:
        seen.add(z)
        z = table[z]
    return z, z in seen


def shipped_message(lost, what, base):
    """Why `what` refuses on the lost ids of `base` (classify's second list; None: the baseline could not be read), in
    words; None when nothing refuses it."""
    if lost is None:
        return f"{what}: {SHIPPED} or HEAD's registry cannot be read, so a zone once shipped could be missing"
    if not lost:
        return None
    named = ", ".join(f"{base[z]['name']} ({z})" for z in lost[:12]) + (" ..." if len(lost) > 12 else "")
    return (f"{what} lacks {len(lost)} zone{'s' if len(lost) > 1 else ''} once shipped that no successor or plan row being "
            f"rebuilt accounts for: {named}. If dropping them is meant, run python pipeline/zone_successors.py")


def zone_states(got, root, base, rev=None):
    """id -> {name, country, status} of classify's (pending, lost), the shape a freeze's manifest `carried` holds:
    status and country are those of the plan row the id's successor chain ends at (itself when it has no entry), status
    `lost` for a lost id."""
    plan, table = plan_rows(root, rev), successor_table(root, rev)
    pending, lost = got
    ends = {z: plan.get(chain_end(z, set(), table)[0], {}) for z in pending + lost}
    return {z: {"name": base[z]["name"] or z, "country": ends[z].get("iso2", ""),
                "status": "lost" if z in lost else ends[z].get("status", "rebuilding")} for z in pending + lost}


def lacking_record(got, root, base, rev=None):
    """T-5705: what a freeze lacks and does not carry (classify's `got` on its registry, less what it carries), as its
    manifest records it at freeze time: `dropped` (zone_states of those ids) and `unchecked` (the baseline could not be
    read)."""
    return {"dropped": zone_states(got, root, base, rev) if got else {}, "unchecked": got is None}


VERBS = {"parked": ("is parked", "are parked"), "lost": ("is gone with no successor", "are gone with no successor")}


def zones_in_words(rows):
    """zone_states rows as phrases by state and country: "Tashkent and 35 more in UZ are being rebuilt"."""
    groups = {}
    for z in sorted(rows, key=lambda z: (rows[z]["name"], z)):
        r = rows[z]
        verb = VERBS.get(r["status"], ("is being rebuilt", "are being rebuilt"))
        groups.setdefault((verb, r.get("country") or ""), []).append(r["name"])
    return [f"{names[0]}{' and ' + str(len(names) - 1) + ' more' if len(names) > 1 else ''}{' in ' + cc if cc else ''} "
            f"{verb[len(names) > 1]}" for (verb, cc), names in groups.items()]


def publishable(man, cities):
    """T-5705 A1: why a freeze may not be published, in plain words ([] when it may), from what its manifest recorded at
    freeze time: it lacks a zone once shipped (`carried`: kept only so commits, freezes and 8800 keep moving; `dropped`
    by --force; `unchecked`: the baseline could not be read), has a fit hold, lacks a build file, or has no intercity drive
    table. `cities` is the freeze's registry, naming a zone that lacks files."""
    why = zones_in_words({**(man.get("carried") or {}), **(man.get("dropped") or {})})
    for cc, reasons in man.get("fit_held", {}).items():
        why.append(f"{cc} held by the fit board (http://localhost:8800/twfit/): {', '.join(reasons)}")
    if man.get("unchecked"):
        why.append(shipped_message(None, "its registry", None))
    names, lacks, other = {c["id"]: c for c in cities}, {}, []
    for f in man["missing"]:
        z = next((f[:-len(x)] for x in ZONE_FILES if f.endswith(x) and f[:-len(x)] in names), None)
        if z is None:
            other.append(f)
        else:
            lacks.setdefault(z, []).append(f)
    why += [f"{names[z].get('name') or z}{' in ' + names[z]['country'] if names[z].get('country') else ''} lacks "
            f"{', '.join(fs)}" for z, fs in lacks.items()]
    why += [f"{f} is missing" for f in other]
    if man.get("forced_live"):
        why.append("frozen with --force while a run was live")
    if man.get("pack_mismatch"):
        why.extend(man["pack_mismatch"])
    if "packs/market-drives.bin" not in man["files"]:
        why.append("it has no intercity drive table (market-drives.bin)")
    return why


def publishable_at(path):
    """publishable() of the freeze at `path` (data/frozen/<stamp> of a trainworld root). A freeze made before freezes
    recorded what they lack (no `dropped`) gets that record now, as of its own time: classify against the last commit
    before it was made (its zones_shipped.json, registry, plan and successors) with its own registry, so a forced one
    is still caught and a zone shipped after it is not held against it."""
    path = Path(path)
    man = read_manifest(path)
    cities = json.loads((path / "game/registry.json").read_text(encoding="utf-8"))["cities"]
    if "dropped" not in man:
        root = path.parents[2]
        rev = git(root, "log", "-1", "--format=%H", f"--until={man['made']}") or None
        head = git_json(root, rev, "app/src/game/registry.json") if rev else None
        base = None if head is None else {**(git_json(root, rev, SHIPPED) or {}), **registry_rows([head, {"cities": cities}])}
        man = {**man, **lacking_record(classify({c["id"] for c in cities}, root, base, rev), root, base, rev)}
    return publishable(man, cities)


def git(repo, *args, check=False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if check and r.returncode:
        sys.exit(f"git {args[0]} failed in {repo}: {r.stderr.strip()}")
    return r.stdout.strip() if r.returncode == 0 else ""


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


def wait_gates(root):
    """Under packs, wait for gates that were already registering or parking packs."""
    locks = Path(root) / "data/work/world_run/locks"
    said = False
    while busy := [p.stem for p in locks.glob("gate-*.lock") if shared_lock.is_held(p.stem, root)]:
        if not said:
            print(f"    waiting for gates under way: {' '.join(busy)}", flush=True)
            said = True
        time.sleep(5)


def freeze(root=ROOT, label="", force=False, locked=False, *, sim=None, target=None):
    root = Path(root)
    with contextlib.ExitStack() as hold:
        runs = [] if locked else live_runs(root)
        if runs and not force:
            sys.exit(f"not frozen: {', '.join(runs)} live (a run's rows may be registered and not yet joined); --force to freeze anyway")
        if not locked:
            hold.enter_context(shared_lock.held("packs", "freeze.py", root=root))
            wait_gates(root)
        hold.enter_context(shared_lock.held("registry", "freeze.py", root=root))
        fit_held = (fit_board.held_words(fit_board.records(root)) if runs else
                    fit_board.measure_stale(root, sim=sim, target=target))
        return _freeze(root, label, force, bool(runs), fit_held)


def _freeze(root, label, force, forced_live, fit_held):
    t0 = time.time()
    files, missing = build_files(root)
    have = {c["id"] for c in shared_lock.read_json(root / "app/src/game/registry.json")["cities"]}
    base = baseline(root)
    got = classify(have, root, base)
    pending, lost = got or ([], None)
    problem = shipped_message(lost, "not frozen: registry.json", base)
    if problem and not force:
        sys.exit(problem + "; --force freezes anyway")
    if problem:
        print(f"forced: {problem}", flush=True)
    if missing and not force:
        sys.exit(f"not frozen: {len(missing)} files the build copies are missing: {', '.join(missing[:8])}")
    now = datetime.datetime.now()
    stamp, made = now.strftime("%Y%m%d-%H%M%S"), now.isoformat(timespec="seconds")
    tmp = frozen_dir(root) / f"{stamp}.part"
    (tmp / "packs").mkdir(parents=True)
    (tmp / "game").mkdir()
    packs = root / "data/packs"
    man = {"stamp": stamp, "label": label, "made": made, "missing": missing, "forced_live": forced_live, "fit_held": fit_held,
           **lacking_record(got and ([], lost), root, base), "files": {}}
    man["carried"] = carry(tmp, pending, zone_states((pending, []), root, base), freezes(root), man)
    for rel in files:
        src, dst = packs / rel, tmp / "packs" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
        st = dst.stat()
        man["files"]["packs/" + rel] = [st.st_size, st.st_mtime_ns]
    for g in GAME:
        src = root / "app/src/game" / g
        if g != country_arcs.NAME and src.exists():
            shutil.copy2(src, tmp / "game" / g)
    sights = tmp / "game" / attraction_shares.NAME
    listed = sights.stat().st_mtime_ns if sights.exists() else None
    # T-8511, T-8614: made from the freeze's own files, so an older copy never comes along
    try:
        country_arcs.write(tmp / "game", tmp / "packs", tmp / "game", Path(root) / country_arcs.HOTELS)
        if listed:
            attraction_shares.write(sights, tmp / "packs", tmp / "game/registry.json", root / "pipeline", missing)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    for g in GAME:
        if (tmp / "game" / g).exists():
            st = (tmp / "game" / g).stat()
            man["files"]["game/" + g] = [st.st_size, st.st_mtime_ns]
    # T-5897 (S1): a freeze's game files must fit its own packs and drives table
    fit = pack_fit(tmp)
    man["pack_fit"] = fit.ok()
    man["pack_mismatch"] = fit.lines()
    if not fit.ok():
        if not force:
            shutil.rmtree(tmp, ignore_errors=True)
            sys.exit(f"not frozen: game json does not fit its packs ({fit.short()}):\n" + "\n".join(fit.lines()) +
                     "\nRetry the same solve or rebuild to finish the market step (--force freezes anyway)")
        print(f"forced: pack integrity mismatch: {'; '.join(fit.lines())}", flush=True)
    cities = json.loads((tmp / "game/registry.json").read_text(encoding="utf-8"))["cities"]
    why = publishable(man, cities)
    man["zones"], man["publishable"] = len(cities), not why
    line = record_moves(tmp, man)
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    shared_lock.publish_dir(tmp, frozen_dir(root) / stamp)
    # The checkout's list gets its shares too, unless a new list came in meanwhile (its writer takes no lock).
    mine = root / "app/src/game" / attraction_shares.NAME
    if listed and mine.exists() and mine.stat().st_mtime_ns == listed:
        shared_lock.write_atomic(mine, (frozen_dir(root) / stamp / "game" / attraction_shares.NAME).read_bytes())
    gone = []
    # A manifest update must not race removal or recreate an already rotated directory.
    with manifest_lock(root):
        for old in rotated(freezes(root)):
            shutil.rmtree(old)
            gone.append(old.name)
    print(f"froze {len(files)} pack files and {sum(1 for k in man['files'] if k.startswith('game/'))} game files of "
          f"{man['zones']} zones as {frozen_dir(root) / stamp} in {time.time() - t0:.1f} s; {carried_line(man) or 'carried none'}"
          f"{'; not publishable: ' + '; '.join(why[:6]) if why else ''}{'; removed ' + ' '.join(gone) if gone else ''}; {line}", flush=True)
    print("RESULT " + json.dumps({"carried": carried_line(man), "moved": line, "changes": has_moves(man["moved"])}), flush=True)
    return frozen_dir(root) / stamp


def carry(part, pending, states, fs, man):
    """T-5705 S3: the manifest `carried` of the pending ids, their five files hard-linked into <part>/carried/ from the
    newest freeze of `fs` holding each (its packs/ or carried/; a link outlives that freeze's rotation, as builds replace
    data/packs files meanwhile) and their game json entries in carried/entries.json; the links go into man["files"]. An
    id in no freeze was never published, so it is carried as a record only (`files` false)."""
    (part / "carried").mkdir()
    olds = [read_manifest(p).get("carried") or {} for p in fs]
    every = [game_entries(p) for p in fs] if pending else []
    out, entries = {}, {g: {} for g in CARRIED_GAME}
    for z in pending:
        srcs = [next((s for p in fs for s in (p / "packs" / (z + x), p / "carried" / (z + x)) if s.is_file()), None)
                for x in ZONE_FILES]
        for s in filter(None, srcs):
            os.link(s, part / "carried" / s.name)
            st = (part / "carried" / s.name).stat()
            man["files"]["carried/" + s.name] = [st.st_size, st.st_mtime_ns]
        out[z] = {**states[z], "since": next((o[z]["since"] for o in olds if z in o), man["made"]), "files": all(srcs)}
        for g in CARRIED_GAME:
            got = next((e[g][z] for e in every if z in e[g]), None)
            if got is not None:
                entries[g][z] = got
    (part / "carried/entries.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    return out


def served(website=None):
    """Data prefixes from committed pages only. A staged publish still serves the previous upload."""
    website = WEBSITE if website is None else Path(website)
    pages = {}
    if not os.path.isdir(website):
        return pages
    for channel, folder in CHANNELS.items():
        try:
            html = git(website, "show", f"HEAD:{folder}/index.html")
        except OSError:
            continue
        meta = re.search(r'name="tw-data"\s+content="([^"]+)"', html)
        if meta:
            pages[channel] = meta[1].rstrip("/").rsplit("/", 1)[-1]
    return pages


def published(root=ROOT):
    """Channels newest prefix first, the first with a freeze, and any warning about a missing baseline."""
    def date_key(item):
        prefix = item[1]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}[a-z]?", prefix):
            return ""
        try:
            datetime.date.fromisoformat(prefix[:10])
        except ValueError:
            return ""
        return prefix

    pages = served()
    uploads = {}
    if pages:
        for path in freezes(root):
            for prefix in read_manifest(path).get("uploaded", []):
                uploads.setdefault(prefix, path)
    channels = {name: (prefix, uploads.get(prefix))
                for name, prefix in sorted(pages.items(), key=date_key, reverse=True)}
    missing = []
    for name, (prefix, path) in channels.items():
        if path:
            warning = (f"{missing[0]} has no freeze on disk; compared with {name}'s {prefix} (freeze {path.name})"
                       if missing else "")
            return channels, path, warning
        missing.append(f"{name}'s {prefix}")
    why = "no freeze uploaded " + " or ".join(missing) if missing else "no published page could be read"
    return channels, None, f"no published freeze to compare with ({why})"


def zone_file(files, z, suffix):
    return next((rel for rel in (f"packs/{z}{suffix}", f"carried/{z}{suffix}") if rel in files), None)


def changed_zones(old, new):
    """Zone ids whose five frozen file entries differ, including additions and retirements."""
    def entries(path):
        files = read_manifest(path)["files"]
        return {z: [files.get(zone_file(files, z, x)) for x in ZONE_FILES]
                for z in game_entries(path, ("registry.json",))["registry.json"]}

    before, after = entries(old), entries(new)
    return {z for z in before.keys() | after.keys() if before.get(z) != after.get(z)}


class ZoneFigures(NamedTuple):
    key: tuple
    header: Optional[str]
    trips: tuple

    def values(self, path, skip=False):
        if skip:
            return self.trips
        data = shared_lock.read_json(path / self.header).get("totals", {}) if self.header else {}
        return data.get("pop"), data.get("jobs"), *self.trips


def zone_figures(path, man):
    entries = game_entries(path, ("registry.json", "market-rows.json"))
    rows = entries["market-rows.json"]
    incoming = defaultdict(float)
    outgoing = {}
    for z, row in rows.items():
        place = row["place"]
        total = sum(n for dest, n in row.get("near", []) if dest != place)
        for dest, n in row.get("commute", []):
            if dest != place:
                total += n
                incoming[dest] += n
        if "near" in row and "commute" in row:
            outgoing[z] = total

    figures = {}
    for z, city in {**man.get("carried", {}), **entries["registry.json"]}.items():
        other = outgoing[z] + incoming[rows[z]["place"]] if z in outgoing else None
        header = zone_file(man["files"], z, ".json")
        if man.get("carried", {}).get(z, {}).get("files") is False:
            header = None
        key = (city.get("country") or "-", city.get("name") or z, z)
        figures[z] = ZoneFigures(key, header, (city.get("localTrips"), other))
    return figures


def figure(n):
    if n is None:
        return "-"
    return f"{n:,.2f}".rstrip("0").rstrip(".") if abs(n) >= 0.01 else f"{n:.3g}"


def movement(old, new):
    if old is None or new is None:
        return "-", False
    if old == new:
        return "same", False
    delta = (new - old) / old if old else None
    change = ""
    if delta is not None:
        percent = f"{delta:+.1%}".replace(".0%", "%")
        change = " (0%)" if percent in ("-0%", "+0%") else f" ({percent})"
    return f"{figure(old)} -> {figure(new)}{change}", delta is None or abs(delta) > MOVED_BAR


def moved(path, man):
    channels, old, warning = published(path.parents[2])
    if old is None:
        return {"against": None, "why": warning}, {}
    channel, prefix = next((name, prefix) for name, (prefix, p) in channels.items() if p == old)
    report = {"warning": warning} if warning else {}
    report.update(against=old.name, channel=channel, prefix=prefix)
    before = read_manifest(old)
    previous, current = zone_figures(old, before), zone_figures(path, man)
    table = tracked(path, "game/zone-successors.json", None, {})
    groups = defaultdict(list)
    changes, added, retired = [], [], []
    for z, zone in previous.items():
        end, _ = chain_end(z, current, table)
        if end in current:
            groups[end].append(z)
        else:
            why = "no successor" if z not in table or end is None else f"successor {end} not in this freeze"
            retired.append((zone.key, figure(zone.values(old)[0]), why))

    for z, zone in current.items():
        group = groups[z]
        if not group:
            added.append((zone.key, *map(figure, zone.values(path))))
            continue
        # A surviving id can absorb other zones even if its own header is unchanged.
        skip = (group == [z] and zone.header and previous[z].header
                and before["files"][previous[z].header] == man["files"][zone.header])
        old_rows = [previous[i].values(old, skip) for i in group]
        new = zone.values(path, skip)
        cells = [movement(None if None in col else sum(col), n) for col, n in zip(zip(*old_rows), new)]
        if any(flag for _, flag in cells):
            labels = ["same", "same"] if skip else []
            changes.append((zone.key, *labels, *(label for label, _ in cells)))
    tables = {"moved": changes, "added": added, "retired": retired}
    report.update({name: len(rows) for name, rows in tables.items()})
    return report, tables


def has_moves(report):
    return any(report.get(k) for k in ("moved", "added", "retired"))


def moved_line(man, path):
    report = man["moved"]
    if "error" in report:
        return f"moved: not worked out ({report['error']})"
    if "why" in report:
        return f"moved: {report['why']}"
    warning = report["warning"] + "; " if report.get("warning") else ""
    since = f"over {MOVED_BAR:.0%} since {report['channel']} {report['prefix']}"
    if not has_moves(report):
        return f"{warning}moved: nothing {since}"
    count = report["moved"]
    return (f"{warning}moved: {count} zone{'s' if count != 1 else ''} {since} (freeze {report['against']}), "
            f"{report['added']} added, {report['retired']} retired: {path / 'moved.md'}")


def moved_md(man, line, tables):
    report = man["moved"]
    lines = [line, "", f"# Zones that moved since {report['channel']} {report['prefix']}"]
    columns = ["people", "jobs", "trips within the zone", "trips to other zones"]
    for name, title in (("moved", f"Moved more than {MOVED_BAR:.0%}"), ("added", "Added"), ("retired", "Retired")):
        fields = ["country", "zone"] + (["people", "reason"] if name == "retired" else columns)
        lines.extend(["", f"## {title}", "", " | ".join(fields), " | ".join(["---"] * len(fields))])
        for (country, city, z), *cells in sorted(tables[name]):
            zone = f"{city} ({z})".replace("|", r"\|")
            lines.append(" | ".join([country, zone, *cells]))
        if name == "moved":
            lines.extend(["", "A zone split in two shows here as one piece against the whole, and the other piece under Added."])
    return "\n".join(lines) + "\n"


def record_moves(path, man):
    target = path / "moved.md"
    final = path.with_suffix("")
    try:
        man["moved"], tables = moved(path, man)
        line = moved_line(man, final)
        if has_moves(man["moved"]):
            shared_lock.write_atomic(target, moved_md(man, line, tables))
            return line
    except Exception as exc:  # A failed comparison must never prevent a freeze.
        man["moved"] = {"error": str(exc)}
    try:
        target.unlink(missing_ok=True)
    except OSError as exc:
        man["moved"] = {"error": str(exc)}
    return moved_line(man, final)


def rotated(fs):
    """Keep a publishable fallback through rebuilds, release holds through deploy and served uploads thereafter."""
    publishable = next((p for p in fs if not publishable_at(p)), None)
    prefixes = set(served().values())
    remove = []
    for p in fs[KEEP:]:
        man = read_manifest(p)
        uploaded = man.get("uploaded", [])
        if uploaded and (not prefixes or not prefixes.isdisjoint(uploaded)):
            continue
        if p != publishable and not man.get("kept"):
            remove.append(p)
    return remove


def read_manifest(path):
    return shared_lock.read_json(Path(path) / "manifest.json")


def manifest_lock(root):
    return shared_lock.held("freeze-manifest", "freeze.py", root=root)


@contextlib.contextmanager
def edit_manifest(path):
    """Serialize changes to independent fields so a release hold cannot overwrite an upload."""
    path = Path(path)
    with manifest_lock(path.parents[2]):
        man = read_manifest(path)
        yield man
        shared_lock.write_atomic(path / "manifest.json", json.dumps(man, indent=1))


def mark_uploaded(path, prefix):
    prefix = prefix.strip().strip("/")
    if not prefix:
        raise ValueError("uploaded needs a nonempty data prefix")
    with edit_manifest(path) as man:
        uploads = man.setdefault("uploaded", [])
        if prefix not in uploads:
            uploads.append(prefix)
    return prefix


def keep(root, stamp, why):
    """Mark the freeze `stamp` kept for `why` (rotation skips it), or clear the mark when `why` is None. The mark is
    stored in the freeze's own manifest so it goes with the freeze; manifest.json is not in its own `files`."""
    if why is not None and not why.strip():
        sys.exit("keep needs a why: freeze.py keep <stamp> \"<why>\"")
    with edit_manifest(pick(root, stamp)) as man:
        if why is None:
            man.pop("kept", None)
        else:
            man["kept"] = {"why": why.strip(), "since": datetime.datetime.now().isoformat(timespec="seconds")}
    return man.get("kept")


def run_notes(result):
    if not isinstance(result, dict):
        return
    if result.get("carried"):  # Run.end judges this run's own rows.
        yield f"frozen, {result['carried']}: not publishable until they ship (freeze.py list)"
    if result.get("changes"):
        yield f"frozen, {result['moved']}"


def carried_line(man):
    """"carried N (oldest D days)" of a manifest; "" when it carries nothing."""
    c = man.get("carried") or {}
    if not c:
        return ""
    since = min(datetime.datetime.fromisoformat(r["since"]) for r in c.values())
    return f"carried {len(c)} (oldest {(datetime.datetime.fromisoformat(man['made']) - since).days} days)"


def freezes(root=ROOT):
    base = frozen_dir(root)
    return sorted((p for p in base.iterdir() if p.is_dir() and not p.name.endswith(".part")), reverse=True) if base.is_dir() else []


def newest_summary(root=ROOT):
    """One-line summary of the newest freeze under `root`, or None if there are none."""
    fs = freezes(root)
    if not fs:
        return None
    p = fs[0]
    try:
        man = read_manifest(p)
        why = publishable_at(p)
        pub = "not publishable: " + "; ".join(why[:2]) if why else "publishable"
        label = f" ({man['label']})" if man.get("label") else ""
        carried = f", {carried_line(man)}" if man.get("carried") else ""
        return f"{p.name}{label}: {man['zones']} zones{carried}, {pub}"
    except (OSError, ValueError, KeyError, TypeError):
        return p.name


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
    man = read_manifest(path)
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


def run_step(name, cmd, *, note="", failed=None, **kwargs):
    """Run a build step with captured merged output, exiting with its name and output tail on failure."""
    r = progress.run_child(cmd, echo=True, **kwargs)
    if failed(r) if failed else r.returncode:
        tail = "\n".join((r.stdout or "").rstrip().splitlines()[-STEP_TAIL:])
        suffix = f"; {note}" if note else ""
        detail = f"\n{tail}" if tail else ""
        sys.exit(f"{name} failed ({r.returncode}){suffix}{detail}")
    return r


def keep_maps(out, commit, stamp, store):
    """The build's scripts and their maps (less the source text, which git has) into store/<build id>. Keeps the newest
    KEPT_BUILDS of the folders this wrote."""
    folder = store / json.loads((out / "build.json").read_text(encoding="utf-8"))["build"]
    (folder / "assets").mkdir(parents=True, exist_ok=True)
    for path in (out / "assets").glob("*.map"):
        script = path.with_suffix("")
        code = script.read_bytes()
        if f"sourceMappingURL={path.name}".encode() in code:
            sys.exit(f"no build: {script.name} names its map, which is not published")
        data = json.loads(path.read_text(encoding="utf-8"))
        data.pop("sourcesContent", None)
        (folder / "assets" / path.name).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        (folder / "assets" / script.name).write_bytes(code)
    (folder / "release.json").write_text(json.dumps(
        {"commit": commit, "freeze": stamp, "built": datetime.datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    # a build id is its time in base 36
    kept = sorted((p.parent for p in store.glob("*/release.json")), key=lambda p: int(p.name, 36))
    for old in kept[:-KEPT_BUILDS]:
        shutil.rmtree(old)


def build(path, tree, out, *, for_check=False):
    """The tree's app built on the freeze's data, into `out`."""
    path, tree, out = Path(path).resolve(), Path(tree).resolve(), Path(out).resolve()
    app = tree / "trainworld/app"
    bad = check(path)
    if bad:
        sys.exit(f"freeze {path.name} is not as frozen: {'; '.join(bad[:5])}")
    env = dict(os.environ, TW_PACKS=str(path / "packs"), TW_LINK_PACKS="1")
    if for_check:
        env["TW_CHECK_BUILD"] = str(out)  # vite.config.ts lets an older freeze's map-only gaps through
    else:
        why = publishable_at(path)
        if why:
            sys.exit(f"no build: freeze {path.name} is not publishable: {'; '.join(why[:12])}. Build the newest publishable "
                     f"one (freeze.py list)")
        frozen_reg = json.loads((path / "game/registry.json").read_text(encoding="utf-8"))
        problem = lacks_message(unshipped({c["id"] for c in frozen_reg["cities"]}, tree / "trainworld"),
                                f"freeze {path.name}'s registry", "the tree's HEAD")
        if problem:
            sys.exit(f"no build: {problem}")
    rels = [f"trainworld/app/src/game/{g}" for g in GAME if (path / "game" / g).exists()]
    dirty = git(tree, "status", "--porcelain", "--", *rels, check=True)
    if dirty:
        sys.exit(f"{tree} has changes in the game data files, which a build on a freeze replaces for a while:\n{dirty}")
    if tree == MAPS.resolve():  # the main tree's WASM is rebuilt after a sim/ landing (T-4881)
        shared_lock.wait_app(ROOT)
    vite = app / "node_modules/vite/bin/vite.js"
    if not vite.exists():
        sys.exit(f"{app} lacks node_modules: run its `npm install` first")
    # T-5762: a landing's WASM build is light; a publish ships the full one (a snapbuild's bindings already are)
    run_step("snap_wasm.py", [sys.executable, str(tree / "trainworld/tools/snap_wasm.py"), "--if-light",
                              str(MAPS / ".tw-snap-target"), str(MAPS / ".tw-snap-target-demand"), str(app)],
             note="the full WASM build failed; no build")
    if not for_check:
        # A start is repaired on every new game unless it is in the build's own format, which a freeze can't know.
        starts = out.parent / "starts"
        if starts.exists():
            shutil.rmtree(starts)  # Vite copies every start in it, an earlier run's too
        run_step("realnet.py resave", [sys.executable, str(tree / "trainworld/pipeline/realnet.py"), "resave",
                                       str(path / "packs/real"), str(starts)],
                 note="a real network start did not convert to the same lines, stops and trains; no build")
        env["TW_PACKS_REAL"] = str(starts)
    commit = git(tree, "rev-parse", "--short", "HEAD")
    # an older commit lacks the newer game files, and git refuses a whole checkout that names one
    held = git(tree, "ls-tree", "--name-only", "HEAD", "--", *rels, check=True).splitlines()
    t0 = time.time()
    corridors = app / "src/game/market-corridors.bin"
    own = corridors.read_bytes() if corridors.is_file() else None
    marker = {"check": True} if for_check else {}
    metadata = out / "frozen.json"
    try:
        for rel in rels:
            shutil.copyfile(path / "game" / Path(rel).name, tree / rel)
        # T-4199: the market's corridor file for the freeze's rows and drives (the tree's own put back after)
        # (a publish's file that browsers refuse keeps the right figures but loses the speed, with nothing to show it:
        # a stale fareBits.json, missing drives or a failed script stop the build here)
        drives = path / "packs/market-drives.bin"
        if not drives.is_file():
            sys.exit(f"{drives} is missing: the corridor file needs the freeze's routed drives")
        run_step("corridor_file.mjs", ["node", str(tree / "trainworld/tools/corridor_file.mjs"), "--strict", "--need-drives"],
                 note="no build on a file browsers would refuse",
                 failed=lambda r: r.returncode or not corridors.is_file() or corridors.stat().st_mtime < t0,
                 cwd=str(app), env=dict(os.environ, TW_MARKET_DRIVES=str(drives)))
        file_bytes = corridors.read_bytes()
        try:
            run_step("vite build", ["node", str(vite), "build", "--outDir", str(out), "--emptyOutDir",
                                    *([] if for_check else ["--sourcemap", "hidden"])], cwd=str(app), env=env)
            if not for_check:
                keep_maps(out, commit, read_manifest(path)["stamp"], MAPS / RELEASE_MAPS)
        finally:
            # no map is ever part of a build, a failed one included: deploy.py publishes the folder whole
            for m in out.rglob("*.map"):
                m.unlink()
            # Vite empties outDir. Even a failed build or validation must leave a check dist undeployable.
            if marker and out.is_dir():
                metadata.write_text(json.dumps(marker), encoding="utf-8")
    finally:
        # Every step runs, and a failed build still ends on its own error.
        left = []
        for step in (
            lambda: held and run_step("git checkout", ["git", "-C", str(tree), "checkout", "--", *held]),
            *(lambda rel=rel: (tree / rel).unlink(missing_ok=True) for rel in rels if rel not in held),
            lambda: corridors.unlink(missing_ok=True) if own is None else corridors.write_bytes(own),
        ):
            try:
                step()
            except (Exception, SystemExit) as e:
                left.append(str(e))
                print(f"not put back in {tree}: {e}", file=sys.stderr, flush=True)
    if left:
        sys.exit(f"{tree} was not put back: {'; '.join(left)}")
    sha = hashlib.sha256(file_bytes).hexdigest()
    if not any(hashlib.sha256(a.read_bytes()).hexdigest() == sha for a in (out / "assets").glob("market-corridors*.bin")):
        sys.exit("the build holds no copy of the corridor file made for it (assets/market-corridors*.bin)")
    bad = check(path)
    if bad:
        sys.exit(f"freeze {path.name} changed during the build: {'; '.join(bad[:5])}")
    man = read_manifest(path)
    metadata.write_text(json.dumps({
        "task": "T-928", "freeze": str(path), "stamp": man["stamp"], "label": man["label"], **marker,
        "zones": man["zones"], "tree": str(tree), "app": str(app), "commit": commit,
        "corridors": {"sha256": sha, "world": file_bytes[8:16].hex(), "drives": file_bytes[16:24].hex(), "src": file_bytes[24:32].hex()},
        "built": datetime.datetime.now().isoformat(timespec="seconds"),
    }, indent=1), encoding="utf-8")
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
        freeze(root, opt("--label", ""), "--force" in argv, "--locked" in argv,
               sim=os.environ.get("TW_SIM_DIR"), target=os.environ.get("TW_CARGO_TARGET_DIR"))
    elif cmd == "list":
        channels, _, _ = published(root)
        for p in freezes(root):
            man, why, bad = read_manifest(p), publishable_at(p), check(p)
            labels = [f"{name} {prefix}" for name, (prefix, path) in channels.items() if path == p]
            count = man.get("moved", {}).get("moved", 0)
            print(f"{p.name}  {man['label'] or '-':24} {man['zones']} zones, {len(man['files'])} files, "
                  f"{carried_line(man) + ', ' if man.get('carried') else ''}"
                  f"{'not publishable: ' + '; '.join(why[:3]) if why else 'publishable'}{'  ' + str(len(bad)) + ' changed' if bad else ''}"
                  f"{'  kept: ' + man['kept']['why'] if man.get('kept') else ''}"
                  f"{'  published (' + ', '.join(labels) + ')' if labels else ''}"
                  f"{f', moved {count}' if count else ''}")
    elif cmd == "moved":
        path = pick(root, pos[1] if len(pos) > 1 else None).resolve()
        with edit_manifest(path) as man:
            line = record_moves(path, man)
        print(line)
    elif cmd == "uploaded":
        if len(pos) != 3:
            sys.exit("freeze.py uploaded <stamp> <prefix>")
        try:
            prefix = mark_uploaded(pick(root, pos[1]), pos[2])
        except ValueError as e:
            sys.exit(str(e))
        print(f"{pos[1]}: uploaded {prefix}")
    elif cmd == "keep":
        if len(pos) < 2 or not ("--off" in argv or len(pos) == 3):
            sys.exit('freeze.py keep <stamp> "<why>"   or   freeze.py keep <stamp> --off')
        kept = keep(root, pos[1], None if "--off" in argv else pos[2])
        print(f"{pos[1]}: " + (f"kept ({kept['why']})" if kept else "no longer kept"))
    elif cmd == "shipped":
        base = baseline(root)
        got = classify({c["id"] for c in shared_lock.read_json(root / "app/src/game/registry.json")["cities"]}, root, base)
        if got is None:
            sys.exit(shipped_message(None, "shipped", base))
        print(json.dumps({"shipped": len(base), "pending": got[0], "lost": got[1]}))
    elif cmd == "seed-shipped":
        print(f"{len(seed_shipped(root))} zones in {root / SHIPPED}")
    elif cmd == "check":
        p = pick(root, pos[1] if len(pos) > 1 else None)
        bad = check(p)
        print(f"{p.name}: " + ("as frozen" if not bad else f"{len(bad)} changed: " + "; ".join(bad[:10])))
        sys.exit(1 if bad else 0)
    elif cmd == "game-files":
        print(json.dumps([f"trainworld/app/src/game/{g}" for g in GAME]))
    elif cmd == "build":
        p = pick(root, pos[1] if len(pos) > 1 else None)
        for_check = "--check" in argv
        folder = "riders" if for_check else "publish"
        out = Path(opt("--out", MAPS / "artifacts/trainworld" / folder / p.name / "dist"))
        build(p, Path(opt("--tree", MAPS / ".tw-snap")), out, for_check=for_check)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
