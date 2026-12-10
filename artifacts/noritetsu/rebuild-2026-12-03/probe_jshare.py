"""Per variant of given lines, the junction-share decision for each station refused by the
alongside test.   python probe_jshare.py <cc> <line id> ..."""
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

orig = bm._junction_share


def spy(runs, r, j, on, stops_at):
    v = orig(runs, r, j, on, stops_at)
    ids, xy = runs[r]
    c = bm._along_m(xy)
    print(f"      junction_share {v:.0f} m; j at {c[j]:.0f} m along; stops at "
          f"{sorted(round(float(c[s])) for s in stops_at)}")
    return v


bm._junction_share = spy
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
        if not allruns[rid]:
            continue
        print(f"  variant r{rid} {routes[rid][0].get('name')}")
        bm.place_stations.junction_st = set()
        placed = bm.place_stations(allruns[rid], station_nodes, stations, track, node_xy)
        c = {r: bm._along_m(xy) for r, (_i, xy) in enumerate(allruns[rid])}
        print("    placed:", [(stations[s]["name"], r, round(float(c[r][j]))) for r, j, s in placed])
        print("    junction-allowed:", [stations[s]["name"] for s in bm.place_stations.junction_st])
