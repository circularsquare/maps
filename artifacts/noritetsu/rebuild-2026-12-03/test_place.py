"""Synthetic checks of place_stations (no data, no build)."""
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, r"C:\Users\anita\projects\maps\noritetsu")
import build_model as bm  # noqa: E402

LAT = 45.0
KX = math.cos(math.radians(LAT)) * 111320


def ll(x, y):
    return (x / KX, LAT + y / 110570)


_nid = [1000]


def run(points):
    ids, xy = [], []
    for p in points:
        _nid[0] += 1
        ids.append(_nid[0])
        xy.append(ll(*p))
    return np.array(ids, dtype=np.int64), np.array(xy)


def st(name, x, y):
    lon, lat = ll(x, y)
    return {"name": name, "lon": lon, "lat": lat}


def names(placed, stations):
    return [stations[s]["name"] for _r, _j, s in placed]


ok = True


def check(label, got, want):
    global ok
    print(("ok  " if got == want else "FAIL"), label, got, "" if got == want else f"want {want}")
    ok &= got == want


# 1. Branch: trunk west-east along y=0 (0..2000 m, a vertex every 20 m); the branch leaves at
# x=1000 south to y=-600. Variant A runs the trunk; variant B trunk west half + branch.
trunk = run([(x, 0) for x in range(0, 2001, 20)])
branch_pts = [(1000, -y) for y in range(0, 601, 20)]
branch = run(branch_pts)
west = (trunk[0][:51], trunk[1][:51])
# Station "Junction" is a node on the trunk at x=1000 (index 50); "Liberty" a platform node
# 6 m beside the branch at y=-250; its record (merged by name) is 300 m away at (1300, -100).
stations = {"J": st("Junction", 1000, 0), "L": {**st("Liberty", 1300, -100)},
            "W": st("West", 0, 0), "E": st("East", 2000, 0), "S": st("South", 1000, -600)}
plat = 9001
node_xy = {plat: ll(1006, -250)}
station_nodes = {"W": {int(trunk[0][0])}, "J": {int(trunk[0][50])}, "E": {int(trunk[0][-1])},
                 "L": {plat}, "S": {int(branch[0][-1])}}
for k in ("W", "J", "E", "S"):
    pass
varA = [trunk]
varB = [(np.concatenate([west[0], branch[0][1:]]), np.concatenate([west[1], branch[1][1:]]))]
allruns = {"A": varA, "B": varB}
track = bm.track_at(allruns, station_nodes, node_xy)
check("branch platform is beside variant B's track", plat in track, True)
check("trunk variant does not take the branch's platform",
      names(bm.place_stations(varA, station_nodes, stations, track, node_xy), stations),
      ["West", "Junction", "East"])
check("branch variant takes it",
      names(bm.place_stations(varB, station_nodes, stations, track, node_xy), stations),
      ["West", "Junction", "Liberty", "South"])

# 2. Express on parallel track 30 m north of the local track: takes the local stations.
local = run([(x, 0) for x in range(0, 3001, 25)])
express = run([(x, 30) for x in range(0, 3001, 25)])
stations2 = {"a": st("A", 0, 0), "b": st("B", 1000, 0), "c": st("C", 2000, -40), "d": st("D", 3000, 0)}
sn2 = {"a": {int(local[0][0]), int(express[0][0])}, "b": {int(local[0][40])},
       "c": {9100}, "d": {int(local[0][-1]), int(express[0][-1])}}
nxy2 = {9100: ll(2000, -6)}                  # C: a platform node 6 m beside the local track
tr2 = bm.track_at({"L": [local], "X": [express]}, sn2, nxy2)
check("express gets the local stations",
      names(bm.place_stations([express], sn2, stations2, tr2, nxy2), stations2),
      ["A", "B", "C", "D"])

# 3. Short-section guard: a stop node 150 m off any track (so beyond BESIDE_M), near a
# neighbour on the path: snapping it to the path's vertex nearest it is fine when the
# neighbour is far, dropped when it would make a section under half the straight distance.
line = run([(x, 0) for x in range(0, 2001, 20)])
st3 = {"p": st("P", 0, 0), "q": st("Q", 1000, 0), "r": st("R", 1000, -300), "z": st("Z", 2000, 0)}
sn3 = {"p": {int(line[0][0])}, "q": {int(line[0][50])}, "r": {9200}, "z": {int(line[0][-1])}}
nxy3 = {9200: ll(1010, -300)}                # 300 m south of Q: snaps to Q's vertex, 300 m away
tr3 = bm.track_at({"V": [line]}, sn3, nxy3)
bm.place_stations.short = 0
check("snap that sits on the neighbour is dropped",
      names(bm.place_stations([line], sn3, st3, tr3, nxy3), st3), ["P", "Q", "Z"])
check("counted", bm.place_stations.short, 1)
nxy3b = {9200: ll(1500, -60)}                # 60 m off, midway: kept
check("an honest snap is kept",
      names(bm.place_stations([line], sn3, st3, bm.track_at({"V": [line]}, sn3, nxy3b), nxy3b), st3),
      ["P", "Q", "R", "Z"])

# 4. No node coordinates: falls back to the station record, as before.
check("record fallback", names(bm.place_stations([line], {"p": sn3["p"], "r": {9300}},
                                                 {"p": st3["p"], "r": st("R", 500, 50)}), st3 | {"r": st("R", 0, 0)}),
      ["P", "R"])
print("ALL OK" if ok else "SOME FAILED")

# 5. Junction: the main line runs west-east to x=12000 (station B at x=10300, a node on the
# main); a branch leaves at x=10100 heading north-east to C. The branch variant shares 10 km
# of rails with the main back to A: snapping B (about 200 m off the branch) is allowed.
main = run([(x, 0) for x in range(0, 12001, 50)])
jn = 10100 // 50
br = run([(10100 + d * 0.7, d * 0.7) for d in range(50, 3001, 50)])
var_main = [main]
var_br = [(np.concatenate([main[0][:jn + 1], br[0]]), np.concatenate([main[1][:jn + 1], br[1]]))]
st5 = {"A": st("A", 0, 0), "B": st("B", 10300, 0), "Z": st("Z", 12000, 0), "C": st("C", 12200, 2100)}
sn5 = {"A": {int(main[0][0])}, "B": {int(main[0][206])}, "Z": {int(main[0][-1])}, "C": {int(br[0][-1])}}
tr5 = bm.track_at({"M": var_main, "Br": var_br}, sn5, {})
check("branch at a junction takes the junction station",
      names(bm.place_stations(var_br, sn5, st5, tr5, {}), st5), ["A", "B", "C"])

# 6. Terminus: line T runs west-east to x=3000 listing G (x=0) and A (x=2000); station K's
# stop node is the first vertex of another line's track 40 m beside T's end, heading back north-west.
# T ends there, so K is taken; with T's own stop E at its end, K is not.
t6 = run([(x, 0) for x in range(0, 3001, 50)])
jb = run([(3040 - d * 0.7, 40 + d * 0.7) for d in range(0, 3001, 50)])
st6 = {"G": st("G", 0, 0), "A": st("A", 2000, 0), "K": st("K", 3040, 40), "J": st("J", 940, 2140),
       "E": st("E", 3000, 0)}
sn6 = {"G": {int(t6[0][0])}, "A": {int(t6[0][40])}, "K": {int(jb[0][0])}, "J": {int(jb[0][-1])}}
nxy6 = {int(jb[0][0]): tuple(jb[1][0])}
tr6 = bm.track_at({"T": [t6], "JB": [jb]}, sn6, nxy6)
check("a path's end takes the station it ends at",
      names(bm.place_stations([t6], sn6, st6, tr6, nxy6), st6), ["G", "A", "K"])
sn6e = {**sn6, "E": {int(t6[0][-1])}}
tr6e = bm.track_at({"T": [t6], "JB": [jb]}, sn6e, nxy6)
check("not past its own terminus",
      names(bm.place_stations([t6], sn6e, st6, tr6e, nxy6), st6), ["G", "A", "E"])

# 7. Rails of their own alongside: P runs west-east 0..8000 (stops S0, S2 at its ends); Q runs
# 20 m north of it for 5 km, then bends away north-east to D, 300 m off P. P passes D on its
# own pair of tracks: D is snapped, or P - Q's 5 km would count twice. With Q beside P for
# only 600 m, D stays off.
p7 = run([(x, 0) for x in range(0, 8001, 50)])
for start, name in ((0, "long"), (4400, "short")):
    q7 = run([(x, 20) for x in range(start, 5001, 50)] + [(5000 + d, 20 + d * 0.56) for d in range(50, 1001, 50)])
    di = len(range(start, 5001, 50)) + 9          # vertex of q7 at d = 500: (5500, 300)
    st7 = {"S0": st("S0", 0, 0), "S2": st("S2", 8000, 0), "D": st("D", *[5500, 300]), "Q0": st("Q0", start, 20)}
    sn7 = {"S0": {int(p7[0][0])}, "S2": {int(p7[0][-1])}, "D": {int(q7[0][di])}, "Q0": {int(q7[0][0])}}
    nxy7 = {int(q7[0][di]): tuple(q7[1][di])}
    tr7 = bm.track_at({"P": [p7], "Q": [q7]}, sn7, nxy7)
    want = ["S0", "D", "S2"] if name == "long" else ["S0", "S2"]
    got = [n for n in names(bm.place_stations([p7], sn7, st7, tr7, nxy7), st7) if n != "Q0"]
    check(f"own rails beside the station's track, {name}", got, want)
print("ALL OK" if ok else "SOME FAILED")
