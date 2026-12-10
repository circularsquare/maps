"""Run build_model.build() (the OSM half only) for one country and list sections much shorter
than the straight distance between their stations (under half, stations over 200 m apart).

    python probe_short.py <cc> <tag>     -> buildfix/short_<tag>_<cc>.json
"""
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

NORI = Path(r"C:\Users\anita\projects\maps\noritetsu")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(NORI))
os.chdir(NORI)
import build_model as bm  # noqa: E402

cc, tag = sys.argv[1], sys.argv[2]
t0 = time.time()
logf = open(HERE / f"probe_{tag}_{cc}.log", "w", encoding="utf-8")


def log(m):
    print(f"[{time.time()-t0:6.1f}s] {m}", file=logf, flush=True)


lines, stations, geoms, way_lines = bm.build(cc, log)
by_id = {s["id"]: s for s in stations.values()}
rows, n = [], 0
kinds = Counter()
for l in lines:
    for a, b, km in (s[:3] for s in l["sections"]):
        A, B = by_id.get(a), by_id.get(b)
        if not A or not B:
            continue
        n += 1
        c = bm.dist_m(A["lon"], A["lat"], B["lon"], B["lat"])
        if c > 200 and km * 1000 < 0.5 * c:
            rows.append([l["id"], l["kind"], l["name"], A["name"], B["name"], km, round(c / 1000, 3)])
            kinds[l["kind"]] += 1
out = {"cc": cc, "sections": n, "short": rows, "lines": len(lines),
       "km": round(sum(l["km"] for l in lines), 1),
       "line_km": {l["id"]: l["km"] for l in lines},
       "line_secs": {l["id"]: sorted([s[0], s[1]] for s in l["sections"]) for l in lines},
       "refused": bm.place_stations.refused, "secs": round(time.time() - t0)}
(HERE / f"short_{tag}_{cc}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(f"{cc} {tag}: {len(rows)} short of {n} sections ({dict(kinds)}), {len(lines)} lines, "
      f"refused {bm.place_stations.refused}, {time.time()-t0:.0f} s")
