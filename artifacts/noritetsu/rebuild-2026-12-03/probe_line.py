"""How place_stations places one line's stations, variant by variant.

    python probe_line.py <cc> <line id> [...]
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


def near_run(px, py, runs):
    best = (1e18, None)
    for r, (ids, xy) in enumerate(runs):
        k = math.cos(math.radians(py)) * 111320
        d = np.hypot((xy[:, 0] - px) * k, (xy[:, 1] - py) * 110570)
        j = int(np.argmin(d))
        if d[j] < best[0]:
            best = (float(d[j]), (r, j))
    return best


for lid, mtags, rids in groups:
    if lid not in want:
        continue
    print(f"== {lid} {mtags.get('name')}  variants {rids}")
    station_nodes = defaultdict(set)
    for rid in rids:
        for ref in bm.stop_members(routes[rid][1]):
            st = resolved.get(ref)
            if st is not None:
                station_nodes[st].add(ref)
    allruns = {rid: bm.assemble(routes[rid][1], ways, coords) for rid in rids}
    node_xy = {n: coords.get(n) for ns in station_nodes.values() for n in ns}
    track = bm.track_at(allruns, station_nodes, node_xy)
    for st, ns in station_nodes.items():
        if os.environ.get("PROBE_ST") and stations[st]["name"] == os.environ["PROBE_ST"]:
            for n in ns:
                p = coords.get(n)
                dd = {v: round(near_run(p[0], p[1], allruns[v])[0]) for v in rids if allruns[v]}
                lst = [v for v in rids if n in bm.stop_members(routes[v][1])]
                print(f"  {stations[st]['name']} node {n} at {p} listed by {lst}; to runs {dd}; "
                      f"record {stations[st]['lon']:.5f},{stations[st]['lat']:.5f}; track_at {len(track.get(n, []))}")
    for rid in rids:
        runs = allruns[rid]
        if not runs:
            continue
        placed = bm.place_stations(runs, station_nodes, stations, track, node_xy)
        print(f"  variant r{rid} {routes[rid][0].get('name')}: {len(placed)} placed")
        got = {s for _r, _j, s in placed}
        for st, ns in station_nodes.items():
            if st in got:
                continue
            ds = []
            for n in ns:
                p = coords.get(n)
                if p is None:
                    continue
                d = near_run(p[0], p[1], runs)[0]
                on = track.get(n, [])
                al = [bm._alongside(xy, c, k, runs) for xy, c, k, _i in on]
                ds.append((round(d), len(on), al))
            print(f"    MISSING {stations[st]['name']}: nodes (m to this path, track entries, alongside) {ds}")
        own = {resolved.get(r) for r in bm.stop_members(routes[rid][1])}
        node_on = set()
        for ids, _xy in runs:
            node_on |= set(int(i) for i in ids)
        prev = None
        for r, j, st in placed:
            s = stations[st]
            onpath = any(n in node_on for n in station_nodes[st])
            x, y = runs[r][1][j]
            snap = bm.dist_m(s["lon"], s["lat"], x, y)
            # where the stop nodes lie: on which variant's track, or how far from each
            info = []
            for n in station_nodes[st]:
                p = coords.get(n)
                if p is None:
                    continue
                dd = {v: round(near_run(p[0], p[1], allruns[v])[0]) for v in rids if allruns[v]}
                info.append(dd)
            crow = bm.dist_m(prev[0], prev[1], s["lon"], s["lat"]) if prev else 0
            print(f"    {'own ' if st in own else 'oth '}{'path' if onpath else 'SNAP'} {snap:6.0f} m  "
                  f"crow-from-prev {crow:5.0f}  {s['name']}  nodes->runs {info}")
            prev = (s["lon"], s["lat"])
