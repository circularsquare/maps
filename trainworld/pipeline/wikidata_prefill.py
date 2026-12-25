"""T-3244: fill the Wikidata caches a light pass reads, 200 ids a query, before the pass, so its
workers find every answer on disk instead of asking one pack at a time (429s at 10 workers).

    python pipeline/wikidata_prefill.py [--into DIR] [--no-airports]

- University and college ids from registered packs' education caches: their student counts
  (tier0.wikidata_students), then their parents (tier0.wikidata_parents), as tier0.education_osm
  asks, and the counted institutions' labels (tier0.wikidata_labels); then the world table of
  institutions (campus_pools.py build, T-3273).
- The IATA codes of every pack's airport audit (data/work/<id>.airports.audit.json):
  enrich_airports.fill_wikidata_boardings.
Ids already cached are not asked again, so a rerun after more campus answers costs only the new ones.
`--into DIR`: read and write the four cache files and pools.json in DIR instead (copied there from
the real ones first if absent), for a proof.
"""
import glob
import json
import os
import shutil
import sys
import time

import build_city as b
import campus_pools
import enrich_airports as air
import tier0

CHUNK = 2000  # ids a call, so a failure keeps what came before (each call writes the cache once)


def campus_ids(sites):
    return sorted(set(sites.wikidata) - {""})


def airport_codes():
    codes = set()
    for p in glob.glob(os.path.join(b.WORK, "*.airports.audit.json")):
        with open(p, encoding="utf-8") as f:
            rows = json.load(f)
        if isinstance(rows, list):  # tier 0's; the US hand packs' (enrich_airports.main) are a dict and use FAA figures
            codes |= {a.get("iata") for a in rows if a.get("iata")}
    return sorted(codes)


def main(args):
    if "--into" in args:
        d = os.path.abspath(args[args.index("--into") + 1])
        os.makedirs(d, exist_ok=True)
        for src in (tier0.raw("wikidata_students.json"), tier0.raw("wikidata_parents.json"),
                    tier0.raw("wikidata_labels.json"), os.path.join(b.WORK, air.BOARDINGS_CACHE)):
            if os.path.exists(src) and not os.path.exists(os.path.join(d, os.path.basename(src))):
                shutil.copyfile(src, os.path.join(d, os.path.basename(src)))
        real_raw = tier0.raw
        tier0.raw = lambda *p: os.path.join(d, *p) if p and p[0].startswith("wikidata_") else real_raw(*p)
        air._cache_path = lambda: os.path.join(d, air.BOARDINGS_CACHE)
    t0 = time.time()
    sites = campus_pools.world_sites()
    ids = campus_ids(sites)
    print(f"{len(ids):,} university and college ids, {time.time() - t0:.0f} s to list", flush=True)
    counts = {}
    for i in range(0, len(ids), CHUNK):
        counts.update(tier0.wikidata_students(ids[i:i + CHUNK]))
        print(f"  students: {min(i + CHUNK, len(ids)):,}/{len(ids):,}, {time.time() - t0:.0f} s", flush=True)
    # every id's, the counted ones' too: campus_pools takes a counted member's count off its parents' (T-3273)
    parents = {}
    for i in range(0, len(ids), CHUNK):
        parents.update(tier0.wikidata_parents(ids[i:i + CHUNK]))
        print(f"  parents: {min(i + CHUNK, len(ids)):,}/{len(ids):,}, {time.time() - t0:.0f} s", flush=True)
    # the institutions' labels: campus_pools finds their untagged campuses and their open universities
    inst = sorted({q for q in ids if counts.get(q, (None,))[0]} | {p for v in parents.values() for p in v})
    for i in range(0, len(inst), CHUNK):
        tier0.wikidata_labels(inst[i:i + CHUNK])
        print(f"  labels: {min(i + CHUNK, len(inst)):,}/{len(inst):,}, {time.time() - t0:.0f} s", flush=True)
    campus_pools.main(["build"] + (["--into", d] if "--into" in args else []), sites=sites)
    if "--no-airports" not in args:
        codes = airport_codes()
        got = air.fill_wikidata_boardings(codes)
        print(f"  airports: {len(codes):,} codes, {sum(1 for v in got.values() if v[0]):,} with a figure, {time.time() - t0:.0f} s",
              flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
