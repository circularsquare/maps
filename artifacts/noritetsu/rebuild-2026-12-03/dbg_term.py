"""Counters for test_place's terminus case."""
import runpy
import sys

sys.argv = ["test_place.py"]
g = runpy.run_path(r"C:\Users\anita\AppData\Local\Temp\claude\dce1fefcc1d43aef\fbae9d66-f176-422a-b67e-b437bae4b764\scratchpad\buildfix\test_place.py")
bm = g["bm"]
for label, sn, tr in (("plain", g["sn6"], g["tr6"]), ("with E", g["sn6e"], g["tr6e"])):
    bm.place_stations.terminus = bm.place_stations.refused = bm.place_stations.junction = 0
    got = bm.place_stations([g["t6"]], sn, g["st6"], tr, g["nxy6"])
    print(label, [(j, s) for _r, j, s in got], "terminus", bm.place_stations.terminus, "refused",
          bm.place_stations.refused, "junction", bm.place_stations.junction,
          "track for K", [(len(x[0]), x[2]) for n in sn["K"] for x in tr.get(n, ())])
