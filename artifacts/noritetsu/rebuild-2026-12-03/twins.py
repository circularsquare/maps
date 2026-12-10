"""python twins.py <data dir> [cc ...]: kept OSM lines marked dup whose stations match a register line
(intersection over union >= 0.85) while the length test kept them apart: km ratio and station IoU."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
D = Path(sys.argv[1])
ccs = sys.argv[2:] or sorted(p.name for p in D.iterdir() if (p / "lines.json").exists())
rows = []
for cc in ccs:
    try:
        L = json.loads((D / cc / "lines.json").read_text(encoding="utf-8"))["lines"]
    except (OSError, ValueError):
        continue
    st = lambda l: {s for sec in l["sections"] for s in sec[:2]}
    reg = [l for l in L if l.get("src") not in ("osm", None)]
    for l in L:
        if l.get("src") != "osm" or not l.get("dup") or l.get("service"):
            continue
        a = st(l)
        best = None
        for r in reg:
            b = st(r)
            if not a & b:
                continue
            iou = len(a & b) / len(a | b)
            if best is None or iou > best[0]:
                best = (iou, r)
        if best and best[0] >= 0.85 and best[1]["km"]:
            ratio = l["km"] / best[1]["km"] - 1
            rows.append((cc, l["id"], l["name"], l["km"], best[1]["id"], best[1]["name"], best[1]["km"],
                         round(ratio, 3), round(best[0], 2), a == st(best[1])))
for r in sorted(rows, key=lambda r: abs(r[7])):
    print(*r, sep="  ")
print(len(rows), "rows")
