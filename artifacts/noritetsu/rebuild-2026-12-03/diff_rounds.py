"""python diff_line.py <trial dir> <cc> <line id> ... : sections only before, only after."""
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
cc = sys.argv[2]


def load(d):
    L = {l["id"]: l for l in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]}
    S = json.loads((d / "stations.json").read_text(encoding="utf-8"))["stations"]
    return L, S


La, Sa = load(Path(sys.argv[1].split(":")[0]) / cc) if ":" in sys.argv[1] else load(DIST / cc)
Lb, Sb = load(Path(sys.argv[1].split(":")[-1]) / cc)


def crow(S, a, b):
    A, B = S[a], S[b]
    return math.hypot((A["x"] - B["x"]) * 111320 * math.cos(math.radians(A["y"])), (A["y"] - B["y"]) * 110570) / 1000


for lid in sys.argv[3:]:
    a, b = La[lid], Lb[lid]
    print(f"== {lid} {a['name']} {a['km']} -> {b['km']} km, {len(a['sections'])} -> {len(b['sections'])} sections")
    ka = {tuple(sorted(s[:2])): s[2] for s in a["sections"]}
    kb = {tuple(sorted(s[:2])): s[2] for s in b["sections"]}
    for k in sorted(set(ka) - set(kb), key=lambda k: -ka[k]):
        print(f"   - {Sa[k[0]]['n']} - {Sa[k[1]]['n']}  {ka[k]} km (straight {crow(Sa, *k):.2f})")
    for k in sorted(set(kb) - set(ka), key=lambda k: -kb[k]):
        print(f"   + {Sb[k[0]]['n']} - {Sb[k[1]]['n']}  {kb[k]} km (straight {crow(Sb, *k):.2f})")
    ch = [(k, ka[k], kb[k]) for k in set(ka) & set(kb) if abs(ka[k] - kb[k]) > 0.05]
    for k, x, y in sorted(ch, key=lambda t: -abs(t[2] - t[1]))[:8]:
        print(f"   ~ {Sa[k[0]]['n']} - {Sa[k[1]]['n']}  {x} -> {y}")
