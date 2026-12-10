"""For refused snaps on given lines: how far along the stop node's own track (another variant's
run) until that track shares a node with this variant's path.

    python probe_join.py <cc> <line id> ...
"""
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NORI = Path(r"C:\Users\anita\projects\maps\noritetsu")
sys.path.insert(0, str(NORI))
os.chdir(NORI)
import build_model as bm  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cc, want = sys.argv[1], set(sys.argv[2:])
log = lambda m: None
ways, rels, stops, cid, cx, cy = bm.load(cc, log)
coords = bm.Coords(cid, cx, cy)
stations, resolved = bm.build_stations(stops, rels, coords, log, cc)
groups, routes = bm.group_lines(rels, log)

for lid, mtags, rids in groups:
    if lid not in want:
        continue
    print(f"== {lid} {mtags.get('name')}")
    station_nodes = defaultdict(set)
    for rid in rids:
        for ref in bm.stop_members(routes[rid][1]):
            st = resolved.get(ref)
            if st is not None:
                station_nodes[st].add(ref)
    allruns = {rid: bm.assemble(routes[rid][1], ways, coords) for rid in rids}
    node_xy = {n: coords.get(n) for ns in station_nodes.values() for n in ns}
    track = bm.track_at(allruns, station_nodes, node_xy)
    for rid in rids:
        runs = allruns[rid]
        if not runs:
            continue
        bm.place_stations.refused_st = set()
        placed = bm.place_stations(runs, station_nodes, stations, track, node_xy)
        mine = set()
        for ids, _xy in runs:
            mine |= set(int(i) for i in ids)
        for st in bm.place_stations.refused_st:
            out = []
            for n in station_nodes[st]:
                for ov, oruns in allruns.items():
                    for ids, xy in oruns:
                        hit = np.flatnonzero(ids == n)
                        if not hit.size:
                            continue
                        k = int(hit[0])
                        c = bm._along_m(xy)
                        shared = np.array([int(i) in mine for i in ids])
                        d = np.abs(c - c[k])[shared]
                        out.append((ov, round(float(d.min())) if d.size else None))
            print(f"  variant r{rid}: refused {stations[st]['name']}: (other variant, metres along its "
                  f"track to the first node shared with this path) {sorted(set(out), key=str)[:6]}")
