"""python cmp_rounds.py <old trial> <new trial> <cc> ...: lines whose km differ between two trial
rounds, with the shipped km beside."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
old, new = H / sys.argv[1], H / sys.argv[2]


def lines(d, cc):
    p = d / cc / "lines.json"
    return {l["id"]: l for l in json.loads(p.read_text(encoding="utf-8"))["lines"]} if p.exists() else None


for cc in sys.argv[3:]:
    a, b, s = lines(old, cc), lines(new, cc), lines(DIST, cc)
    if a is None or b is None:
        print(f"== {cc}: missing")
        continue
    rows = []
    for k in set(a) | set(b):
        ka, kb = a.get(k, {}).get("km"), b.get(k, {}).get("km")
        if ka != kb:
            l = b.get(k) or a.get(k)
            rows.append(((kb or 0) - (ka or 0), k, l["name"], s.get(k, {}).get("km"), ka, kb))
    print(f"== {cc}: {len(rows)} lines differ between rounds")
    for d, k, n, ks, ka, kb in sorted(rows, key=lambda r: -abs(r[0]))[:30]:
        print(f"   {d:+8.2f}  {k} {n}: shipped {ks}, {sys.argv[1]} {ka}, {sys.argv[2]} {kb}")
