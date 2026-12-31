"""T-8558: the regions whose goals give double or triple achievement points, in app/src/game/big-regions.json.

The list is fixed in the game, since a world update moves a region's trips both ways and players keep the points they
were given: a region here only ever moves up. An id the registry has dropped passes its place to its successor, so run
this after zone_successors.py. The sizes a region has to pass are the file's own `overMillions`.

    python pipeline/big_regions.py          write the list
    python pipeline/big_regions.py --dry    print, write nothing
"""
import argparse
import json
from pathlib import Path

import freeze
import shared_lock

GAME = Path(__file__).resolve().parent.parent / "app/src/game"
OUT = GAME / "big-regions.json"
TIERS = ("double", "triple")  # smaller first


def ranks(lists):
    return {zid: rank for rank, tier in enumerate(TIERS, 1) for zid in lists[tier]["regions"]}


def refreshed(old, cities, successors):
    trips = {c["id"]: c.get("localTrips", 0) for c in cities}
    rank = {}
    for was, r in ranks(old).items():
        zid = freeze.chain_end(was, trips, successors)[0]
        if zid in trips:
            rank[zid] = max(r, rank.get(zid, 0))
    for r, tier in enumerate(TIERS, 1):
        for zid, t in trips.items():
            if t > old[tier]["overMillions"] * 1e6:
                rank[zid] = max(r, rank.get(zid, 0))
    return {tier: {"overMillions": old[tier]["overMillions"], "regions": sorted(z for z in rank if rank[z] == r)}
            for r, tier in enumerate(TIERS, 1)}


def read(name):
    return json.loads((GAME / name).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    old = read(OUT.name)
    new = refreshed(old, read("registry.json")["cities"], read("zone-successors.json"))
    was, has = ranks(old), ranks(new)
    changed = sorted(z for z in was.keys() | has.keys() if was.get(z) != has.get(z))
    for zid in changed:
        print(f"{zid}: {TIERS[was[zid] - 1] if zid in was else 'single'} -> {TIERS[has[zid] - 1] if zid in has else 'gone'}")
    print(f"RESULT {len(changed)} changed, " + ", ".join(f"{len(new[t]['regions'])} {t}" for t in TIERS))
    if changed and not a.dry:
        text = "{\n" + ",\n".join(f' "{t}": {json.dumps(new[t])}' for t in TIERS) + "\n}\n"
        shared_lock.write_atomic(OUT, text.encode("utf-8"))


if __name__ == "__main__":
    main()
