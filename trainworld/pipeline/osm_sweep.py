"""Deletes the OSM build downloads (the .osm.pbf and the caches read from it) of every Geofabrik extract whose
world plan rows are all shipped. The country outline (.admin.fgb) stays. Runs automatically after a batch
or separately as python -I pipeline/osm_sweep.py [--dry-run].

An extract is kept while any of these holds:
  - a plan row using it is not shipped (planned, parked, held, built, gated, claimed),
  - an unfinished job names that row or its selection cannot be resolved,
  - a run holds the extract's lock now.
A download that is missing is fetched again by world_run.py's downloads() (and routes.py's download()), so a
later rebuild of a row costs a download, nothing else."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuild  # noqa: E402
import shared_lock  # noqa: E402

CACHES = (".points.fgb", ".stations.fgb", ".areas.fgb", ".water.fgb", ".piers.fgb", ".ways2.npz")
DOWNLOADS = (".osm.pbf",) + CACHES
KEEP_MAX = 15e9  # the OSM downloads kept on disk at once, every extract's together (Anita 12-08, raised 12-10); a bigger run is split
CACHE_RATIO = 1.2  # an extract's caches against its .osm.pbf (Russia's ten: 1.18)


def on_disk(osm):
    """{file stem (extract with / as _): bytes of its downloads on disk}."""
    out = {}
    for p in Path(osm).glob("*"):
        suf = next((d for d in DOWNLOADS if p.name.endswith(d)), None)
        if suf and p.is_file():
            out[p.name[:-len(suf)]] = out.get(p.name[:-len(suf)], 0) + p.stat().st_size
    return out


def over_cap(osm, mine, theirs, pbf_size):
    """None, or why downloading the extracts `mine` (a run's to read) would take the downloads kept on disk past
    KEEP_MAX, with `theirs` (other live runs' still to read) counted too. An extract with every cache on disk is as it
    is; one without is counted at its .osm.pbf (on disk, else `pbf_size(extract)`, None when unknown) times 1 +
    CACHE_RATIO, or what it has on disk when that is more."""
    disk, est = on_disk(osm), {}
    for e in sorted(set(mine) | set(theirs)):
        s = stem(osm, e)
        if all(Path(s + c).exists() for c in CACHES):
            est[e] = disk.get(Path(s).name, 0)
        else:
            pbf = Path(s + ".osm.pbf").stat().st_size if Path(s + ".osm.pbf").exists() else pbf_size(e)
            est[e] = None if pbf is None else max(disk.get(Path(s).name, 0), pbf * (1 + CACHE_RATIO))
    rest = sum(b for n, b in disk.items() if n not in {Path(stem(osm, e)).name for e in est})
    total = rest + sum(v or 0 for v in est.values())
    if total <= KEEP_MAX and None not in est.values():
        return None

    def gb(v):
        return "size unknown (Geofabrik did not answer)" if v is None else f"{v / 1e9:.2f} GB"
    return (f"the OSM downloads kept on disk would come to {total / 1e9:.1f} GB, over the {KEEP_MAX / 1e9:.0f} GB cap: "
            f"this run's extracts {', '.join(f'{e} {gb(est[e])}' for e in sorted(mine))}"
            + (f"; other live runs' {', '.join(f'{e} {gb(est[e])}' for e in sorted(set(theirs) - set(mine)))}" if set(theirs) - set(mine) else "")
            + f"; other extracts already on disk {rest / 1e9:.2f} GB (osm_sweep.py deletes fully shipped ones). "
            "Split the run by region to use fewer extracts.")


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
        if (state.get(j["id"]) or {}).get("status") == "done" or j.get("folded_into"):
            continue
        named |= {r for r in j.get("rows", []) if r in ids}
        cmd = [str(c) for c in j.get("cmd", [])]
        args = next((cmd[i + 1:] for i, c in enumerate(cmd) if c.endswith("world_run.py")), [])
        if args and args[0] in rebuild.KINDS:
            try:
                opts = rebuild.parse_kind(args[0], args[1:])
                named.update(rebuild.places(args[0], opts["names"], Path(opts["root"] or rebuild.REAL), rows))
            except (SystemExit, OSError, ValueError, KeyError):
                anything = True
            continue
        toks = [t for c in j.get("cmd", []) for t in re.split(r"[,\s]+", str(c)) if t]
        named |= {t for t in toks if t in ids}
        for t in toks:
            if t.isupper() and t in iso:
                named |= iso[t]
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


def queue(main_tw):
    """(jobs, state) of the rebuild queue in the main tree's trainworld folder `main_tw`, less the job this process runs
    for (REBUILDQ_JOB, set by tools/rebuildq.py): its own run is ending, so its command names nothing still to build."""
    own = os.environ.get("REBUILDQ_JOB")
    jobs = [j for j in read(Path(main_tw) / "notes/rebuildq.json").get("jobs", []) if not own or j.get("id") != own]
    return jobs, read(Path(main_tw) / "data/work/rebuildq/state.json").get("jobs", {})


def _done_building(r, packs=None):
    """Whether `r` no longer needs its extract's downloads to finish: shipped, or parked and not needing a build
    (gate_record.needs_build when `packs` is given, T-5931)."""
    if r["status"] == "shipped":
        return True
    if r["status"] != "parked":
        return False
    if packs is not None:
        import gate_record
        return not gate_record.needs_build(r, packs)
    return bool((r.get("run") or {}).get("built_sha"))


def finished(run_rows, rows, main_tw, busy=lambda r: False, packs=None):
    """T-5888, T-5931: the extracts of a run's rows (`run_rows`: every row it was asked for, as the plan has them now)
    whose rows of the run all no longer need to build (shipped, or parked with pack and inputs intact), unless a queue
    job yet to end clean may build a row using the extract or a row using it is claimed by another live run
    (`busy(row)`). A run's downloads stay on disk until then, so a run stopped or faulted, and the next one, read them
    again instead of downloading."""
    named, anything = queued_rows(rows, *queue(main_tw))
    if anything:
        return []
    mine, users = {}, {}
    for r in run_rows:
        for e in r.get("extracts", []):
            mine.setdefault(e, []).append(r)
    for r in rows:
        for e in r.get("extracts", []):
            users.setdefault(e, []).append(r)
    return sorted(e for e, rs in mine.items() if all(_done_building(r, packs) for r in rs)
                  and not any(u["id"] in named or busy(u) for u in users.get(e, [])))


def main_tree(tw):
    """The main tree's trainworld folder, for `tw` (a worktree's queue is the main tree's)."""
    return tw.parents[2] / "trainworld" if tw.parent.parent.name == ".tw-trees" else tw


def sweep(rows, main_tw, osm, held=lambda e: False, go=False, say=print):
    """List (go False) or delete what `deletable` allows; `main_tw` is the main tree's trainworld folder, which
    holds the queue (notes/rebuildq.json) and its state. Returns the total bytes."""
    jobs, state = queue(main_tw)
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
    main = main_tree(tw)
    print(f"OSM downloads of fully shipped extracts{'' if go else ' (dry run)'}:", flush=True)
    return sweep(rows, main, osm, lambda e: shared_lock.is_held("extract-" + e.replace("/", "_"), root=tw), go)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tw = rebuild.REAL
    rows = rebuild.build_rows(shared_lock.read_json(tw / "pipeline/world_plan.json"))
    run(rows, tw, tw / "data/raw/osm", go=not args.dry_run)
