"""python probe_par.py <cc> <line id> <variant a> <variant b> <from m> <to m>: along variant a's
path between the two distances, every ~250 m: the distance to variant b's path and whether the
vertex is a node of b's path."""
import math
import os
import sys
from pathlib import Path

import numpy as np

NORI = Path(r"C:\Users\anita\projects\maps\noritetsu")
sys.path.insert(0, str(NORI))
os.chdir(NORI)
import build_model as bm  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cc, lid, va, vb, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
log = lambda m: None
ways, rels, stops, cid, cx, cy = bm.load(cc, log)
coords = bm.Coords(cid, cx, cy)
groups, routes = bm.group_lines(rels, log)
ra = bm.assemble(routes[va][1], ways, coords)
rb = bm.assemble(routes[vb][1], ways, coords)
ids_a, xy_a = ra[0]
c = bm._along_m(xy_a)
bids = np.concatenate([r[0] for r in rb])
bxy = np.concatenate([r[1] for r in rb])
last = -1e9
for i in np.flatnonzero((c >= lo) & (c <= hi)):
    if c[i] - last < 250:
        continue
    last = c[i]
    px, py = xy_a[i]
    d = np.hypot((bxy[:, 0] - px) * math.cos(math.radians(py)) * 111320, (bxy[:, 1] - py) * 110570).min()
    print(f"{c[i]:9.0f} m  to b {d:6.0f} m  shared node {bool(np.isin(ids_a[i], bids))}")
