"""python carry_offline.py <cc> ...: gone station ids (pre snapshot vs dist) whose alias lands on a
station sharing no line with the old one while a live station on one of its old lines lies within
200 m: the ones carry_aliases' same-line preference would carry differently."""
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")


def dist_m(x1, y1, x2, y2):
    return math.hypot((x2 - x1) * math.cos(math.radians(y1)) * 111320, (y2 - y1) * 110570)


hit = {}
for cc in sys.argv[1:]:
    try:
        P = json.loads((H / "pre" / cc / "stations.json").read_text(encoding="utf-8"))["stations"]
        N = json.loads((DIST / cc / "stations.json").read_text(encoding="utf-8"))["stations"]
        A = json.loads((DIST / cc / "aliases.json").read_text(encoding="utf-8"))["stations"]
    except (OSError, ValueError, KeyError):
        continue
    for k, rec in P.items():
        if k in N:
            continue
        t = A.get(k)
        mine = set(rec.get("l") or ())
        if not mine or t not in N or mine & set(N[t].get("l") or ()):
            continue
        near = [(dist_m(rec["x"], rec["y"], v["x"], v["y"]), i) for i, v in N.items()
                if not v.get("j") and mine & set(v.get("l") or ())]
        near = [n for n in near if n[0] <= 200]
        if near:
            d, i = min(near)
            print(f"{cc} {k} {rec['n']}: now -> {t} {N[t]['n']}; same line: {i} {N[i]['n']} at {d:.0f} m")
            hit[cc] = hit.get(cc, 0) + 1
print(hit)
