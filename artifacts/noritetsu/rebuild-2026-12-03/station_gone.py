"""python station_gone.py <trial dir> <cc> <station id> ... : the station's sections before, and
the same lines' sections near it after."""
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
T, cc = Path(sys.argv[1]), sys.argv[2]


def load(d):
    L = {l["id"]: l for l in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]}
    S = json.loads((d / "stations.json").read_text(encoding="utf-8"))["stations"]
    return L, S


La, Sa = load(DIST / cc)
Lb, Sb = load(T / cc)


def m(a, b):
    return math.hypot((a["x"] - b["x"]) * 111320 * math.cos(math.radians(a["y"])), (a["y"] - b["y"]) * 110570)


for sid in sys.argv[3:]:
    s = Sa[sid]
    print(f"== {sid} {s['n']}")
    near = sorted((round(m(s, v)), k, v["n"]) for k, v in Sb.items() if m(s, v) < 600)
    print("   trial stations within 600 m:", near[:8])
    for lid in s["l"]:
        a = La.get(lid)
        b = Lb.get(lid)
        secs = [x[:3] for x in a["sections"] if sid in x[:2]]
        print(f"   {lid} {a['name']} before: " + "; ".join(f"{Sa[x][ 'n']}-{Sa[y]['n']} {k}" for x, y, k in secs))
        if b:
            nb = [x[:3] for x in b["sections"] if any(x[i] in Sb and m(s, Sb[x[i]]) < 600 for i in (0, 1))]
            print(f"      after: " + "; ".join(f"{Sb[x]['n']}-{Sb[y]['n']} {k}" for x, y, k in nb))
