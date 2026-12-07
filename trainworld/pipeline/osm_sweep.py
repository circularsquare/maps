"""Deletes the OSM build downloads (the .osm.pbf and the caches read from it) of every Geofabrik extract whose
world plan rows are all shipped. The country outline (.admin.fgb) stays. world_run.py runs it after a run and
as `world_run.py sweep-osm [--dry-run]`.

An extract is kept while any of these holds:
  - a plan row using it is not shipped (planned, parked, held, built, gated, claimed),
  - a queued rebuild-queue job that has not ended clean names a row using it (by row id or country code
    anywhere in its command), or runs world_run.py with no row named (then it could be any),
  - a run holds the extract's lock now.
A download that is missing is fetched again by world_run.py's downloads() (and routes.py's download()), so a
later rebuild of a row costs a download, nothing else."""
import json
import os
import re
from pathlib import Path

CACHES = (".points.fgb", ".stations.fgb", ".areas.fgb", ".water.fgb", ".piers.fgb", ".ways2.npz")
DOWNLOADS = (".osm.pbf",) + CACHES


def stem(osm, extract):
    return str(Path(osm) / extract.replace("/", "_"))


def queued_rows(rows, jobs, state):
    """(row ids that jobs yet to end clean may build, True when some job might build any row)."""
    ids = {r["id"] for r in rows}
    iso = {}
    for r in rows:
        iso.setdefault((r.get("iso2") or "").upper(), set()).add(r["id"])
    named, anything = set(), False
    for j in jobs:
        if (state.get(j["id"]) or {}).get("status") == "done":
            continue
        toks = [t for c in j.get("cmd", []) for t in re.split(r"[,\s]+", str(c)) if t]
        named |= {t for t in toks if t in ids}
        for t in toks:
            if t.isupper() and t in iso:
                named |= iso[t]
        cmd = [str(c) for c in j.get("cmd", [])]
        runs = any(c.endswith("world_run.py") and cmd[i + 1:i + 2] == ["run"] for i, c in enumerate(cmd))
        if runs and not any(t in ("--rows", "--countries") for t in toks):
            anything = True
    return named, anything


def deletable(rows, jobs, state, osm, held=lambda e: False):
    """{extract: [(file name, bytes)]} for each extract with downloads on disk that the rules above let go."""
    named, anything = queued_rows(rows, jobs, state)
    by_ex = {}
    for r in rows:
        for e in r.get("extracts", []):
            by_ex.setdefault(e, []).append(r)
    out = {}
    for e, rs in sorted(by_ex.items()):
        files = [(Path(stem(osm, e) + c).name, Path(stem(osm, e) + c).stat().st_size)
                 for c in DOWNLOADS if Path(stem(osm, e) + c).exists()]
        if not files or anything:
            continue
        if any(r["status"] != "shipped" or r["id"] in named for r in rs) or held(e):
            continue
        out[e] = files
    return out


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def sweep(rows, main_tw, osm, held=lambda e: False, go=False, say=print):
    """List (go False) or delete what `deletable` allows; `main_tw` is the main tree's trainworld folder, which
    holds the queue (notes/rebuildq.json) and its state. Returns the total bytes."""
    jobs = read(Path(main_tw) / "notes/rebuildq.json").get("jobs", [])
    state = read(Path(main_tw) / "data/work/rebuildq/state.json").get("jobs", {})
    total = 0
    for e, files in deletable(rows, jobs, state, osm, held).items():
        size = sum(b for _, b in files)
        total += size
        say(f"  {'deleted' if go else 'would delete'} {e}: {', '.join(f'{n} {b / 1e6:.0f} MB' for n, b in files)}")
        if go:
            for n, _ in files:
                try:
                    os.unlink(Path(osm) / n)
                except OSError as x:
                    say(f"    {n}: {x}")
    say(f"  {'deleted' if go else 'would delete'} {total / 1e9:.2f} GB in all")
    return total


def remove(osm, extracts, made):
    """A run's own clean-up: each extract's .osm.pbf and the caches the run made (`made`, by extract); the names
    and sizes of what went."""
    gone = []
    for e in extracts:
        for c in [".osm.pbf"] + made.get(e, []):
            p = Path(stem(osm, e) + c)
            if p.exists():
                mb = p.stat().st_size / 1e6
                p.unlink()
                gone.append(f"{p.name} {mb:.0f} MB")
    return gone


def run(rows, tw, osm, go):
    """`sweep` for the trainworld folder `tw` (a worktree's queue is the main tree's), skipping extracts a run holds."""
    import shared_lock
    main = tw.parents[2] / "trainworld" if tw.parent.parent.name == ".tw-trees" else tw
    print(f"OSM downloads of fully shipped extracts{'' if go else ' (dry run)'}:", flush=True)
    return sweep(rows, main, osm, lambda e: shared_lock.is_held("extract-" + e.replace("/", "_"), root=tw), go)
