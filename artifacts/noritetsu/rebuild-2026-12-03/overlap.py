"""Sections A-C of a line where the line also has A-B and B-C whose lengths add up to A-C's
(within 15%, A-C over 0.3 km): the same track counted twice, once split at B. Before (dist)
and after (trial).   python overlap.py <trial dir> cc ..."""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
T = Path(sys.argv[1])


def chords(d):
    L = json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]
    S = json.loads((d / "stations.json").read_text(encoding="utf-8"))["stations"]
    out = []
    for l in L:
        km = {}
        adj = defaultdict(dict)
        for a, b, k in (s[:3] for s in l["sections"]):
            adj[a][b] = adj[b][a] = k
        for a in adj:
            for c, kac in adj[a].items():
                if a >= c or kac < 0.3:
                    continue
                for b, kab in adj[a].items():
                    if b in (c,) or c not in adj[b] or b not in adj[c]:
                        continue
                    kbc = adj[b][c]
                    if abs(kab + kbc - kac) <= 0.15 * kac:
                        out.append((l["id"], l.get("src"), l["name"], S.get(a, {}).get("n"), S.get(b, {}).get("n"),
                                    S.get(c, {}).get("n"), kac, round(kab + kbc, 3)))
                        break
    return out


for cc in sys.argv[2:]:
    if not (T / cc / "lines.json").exists():
        continue
    a, b = chords(DIST / cc), chords(T / cc)
    ka = {(r[0], r[3], r[5]) for r in a}
    new = [r for r in b if (r[0], r[3], r[5]) not in ka]
    print(f"== {cc}: double-counted chords {len(a)} -> {len(b)}, {len(new)} new, "
          f"{sum(r[6] for r in new):.1f} km")
    for r in sorted(new, key=lambda r: -r[6])[:15]:
        print("   ", r)
