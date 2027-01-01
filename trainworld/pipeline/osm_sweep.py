"""Deletes the OSM build downloads (the .osm.pbf and the caches read from it) of every Geofabrik extract nothing may
still build from. The country outline (.admin.fgb) stays. Runs automatically after a batch or separately as
python -I pipeline/osm_sweep.py [--dry-run].

An extract's downloads stay while any of these holds (a run's own clean-up asks the same, through `free` and `take`):
  - a plan row using it may still build (gate_record.needs_build),
  - an unfinished job other than a solve (which reads no extract) names such a row, or its selection cannot be resolved,
  - a live run claims such a row, or holds the extract's lock now.
So downloads on disk that no plan row uses go. One that is missing is fetched again by world_run.py's downloads() (and
routes.py's download()), so a later rebuild of a row costs a download, nothing else."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_record  # noqa: E402
import rebuild  # noqa: E402
import shared_lock  # noqa: E402

CACHES = (".points.fgb", ".stations.fgb", ".areas.fgb", ".water.fgb", ".piers.fgb", ".ways2.npz")
DOWNLOADS = (".osm.pbf",) + CACHES
KEEP_MAX = 15e9  # the OSM downloads kept on disk at once, every extract's together (Anita 12-08, raised 12-10); a bigger run is split
CACHE_RATIO = 1.2  # an extract's caches against its .osm.pbf (Russia's ten: 1.18)


def on_disk(osm):
    """{file stem (`slug` of the extract): [(file name, bytes)] of its downloads on disk}."""
    out = {}
    for p in sorted(Path(osm).glob("*")):
        suf = next((d for d in DOWNLOADS if p.name.endswith(d)), None)
        if suf and p.is_file():
            out.setdefault(p.name[:-len(suf)], []).append((p.name, p.stat().st_size))
    return out


def over_cap(osm, mine, theirs, pbf_size):
    """None, or why downloading the extracts `mine` (a run's to read) would take the downloads kept on disk past
    KEEP_MAX, with `theirs` (other live runs' still to read) counted too. An extract with every cache on disk is as it
    is; one without is counted at its .osm.pbf (on disk, else `pbf_size(extract)`, None when unknown) times 1 +
    CACHE_RATIO, or what it has on disk when that is more."""
    disk, est = {s: sum(b for _, b in files) for s, files in on_disk(osm).items()}, {}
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
            + f"; other extracts already on disk {rest / 1e9:.2f} GB (osm_sweep.py deletes those nothing may still build from). "
            "Split the run by region to use fewer extracts.")


def slug(extract):
    return extract.replace("/", "_")


def stem(osm, extract):
    return str(Path(osm) / slug(extract))


def queued_rows(rows, jobs, state):
    """(row ids that jobs yet to end clean may build, True when some job might build any row). A solve builds none."""
    ids = {r["id"] for r in rows}
    iso = {}
    for r in rows:
        iso.setdefault((r.get("iso2") or "").upper(), set()).add(r["id"])
    named, anything = set(), False
    for j in jobs:
        if (state.get(j["id"]) or {}).get("status") == "done" or j.get("folded_into"):
            continue
        cmd = [str(c) for c in j.get("cmd", [])]
        args = next((cmd[i + 1:] for i, c in enumerate(cmd) if c.endswith("world_run.py")), [])
        if args[:1] == ["solve"]:
            continue
        named |= {r for r in j.get("rows", []) if r in ids}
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


def users(rows):
    """{file stem: the rows using its extract}."""
    out = {}
    for r in rows:
        for e in r.get("extracts", []):
            out.setdefault(slug(e), []).append(r)
    return out


def free(building, using, named, packs, busy):
    """Whether an extract's downloads may go: no row of `building` may still build from it, and no row of `using` is
    named by a queued job (`named`) or claimed by a live run (`busy(row)`)."""
    return not any(gate_record.needs_build(r, packs) for r in building) and not any(r["id"] in named or busy(r) for r in using)


def deletable(rows, jobs, state, osm, packs, busy=lambda r: False):
    """{file stem: [(file name, bytes)]} for each extract with downloads on disk that is `free`."""
    named, anything = queued_rows(rows, jobs, state)
    if anything:
        return {}
    by = users(rows)
    return {s: files for s, files in on_disk(osm).items()
            if free(by.get(s, []), by.get(s, []), named, packs, busy)}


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


def finished(run_rows, rows, main_tw, packs, busy=lambda r: False):
    """T-5888, T-5931: the extracts of a run's rows (`run_rows`: every row it was asked for, as the plan has them now)
    that are `free`, of the rows that may still build counting only the run's own. A run's downloads stay on disk until
    then, so a run stopped or faulted, and the next one, read them again instead of downloading."""
    named, anything = queued_rows(rows, *queue(main_tw))
    if anything:
        return []
    mine, by = users(run_rows), users(rows)
    return sorted(e for e in {e for r in run_rows for e in r.get("extracts", [])}
                  if free(mine[slug(e)], by.get(slug(e), []), named, packs, busy))


def main_tree(tw):
    """The main tree's trainworld folder, for `tw` (a worktree's queue is the main tree's)."""
    return tw.parents[2] / "trainworld" if tw.parent.parent.name == ".tw-trees" else tw


def lock_name(extract):
    return "extract-" + slug(extract)


def take(judge, delete, root, what):
    """`delete(e)` each extract `judge()` lets go, holding its lock in the tree `root`; one a run holds is passed over.
    `judge` reads the plan and the queue afresh and is asked again under the lock, so a run that started meanwhile
    keeps its files."""
    for e in list(judge()):
        if shared_lock.is_held(lock_name(e), root):
            continue
        with shared_lock.held(lock_name(e), what, root=root):
            if e in judge():
                delete(e)


def sweep(rows, tw, osm, go, say=print):
    """List (go False) or delete what `deletable` allows and no run holds, for the trainworld folder `tw`; `rows()` reads
    its plan rows. Returns the total bytes."""
    did, sizes = "deleted" if go else "would delete", []

    def judge():
        return deletable(rows(), *queue(main_tree(tw)), osm, tw / "data/packs", lambda r: rebuild.live_claim(r, tw))

    def tell(s, files):
        sizes.extend(b for _, b in files)
        say(f"  {did} {s}: {', '.join(f'{n} {b / 1e6:.0f} MB' for n, b in files)}")

    def delete(s):
        gone = []
        for n, b in on_disk(osm)[s]:
            try:
                os.unlink(Path(osm) / n)
                gone.append((n, b))
            except OSError as x:
                say(f"    {n}: {x}")
        tell(s, gone)

    say(f"OSM downloads nothing may still build from{'' if go else ' (dry run)'}:")
    if go:
        take(judge, delete, tw, "the OSM sweep")
    else:
        for s, files in judge().items():
            if not shared_lock.is_held(lock_name(s), tw):
                tell(s, files)
    say(f"  {did} {sum(sizes) / 1e9:.2f} GB in all")
    return sum(sizes)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tw = rebuild.REAL
    sweep(lambda: rebuild.build_rows(shared_lock.read_json(tw / "pipeline/world_plan.json")), tw, tw / "data/raw/osm",
          go=not args.dry_run)
