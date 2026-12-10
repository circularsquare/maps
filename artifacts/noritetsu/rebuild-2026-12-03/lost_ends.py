"""python lost_ends.py <cc> ...: lines (pre snapshot vs dist) that no longer reach a station they
reached before, the station an end of the old line (one section): the line got shorter at an end."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
total = Counter()
for cc in sys.argv[1:]:
    try:
        A = {l["id"]: l for l in json.loads((H / "pre" / cc / "lines.json").read_text(encoding="utf-8"))["lines"]}
        B = {l["id"]: l for l in json.loads((DIST / cc / "lines.json").read_text(encoding="utf-8"))["lines"]}
        S = json.loads((H / "pre" / cc / "stations.json").read_text(encoding="utf-8"))["stations"]
        al = json.loads((DIST / cc / "aliases.json").read_text(encoding="utf-8"))["stations"]
    except (OSError, ValueError, KeyError):
        continue
    for lid, a in A.items():
        b = B.get(lid)
        if b is None or b.get("src") != "osm":
            continue
        deg = Counter(s for sec in a["sections"] for s in sec[:2])
        now = {s for sec in b["sections"] for s in sec[:2]}
        for s, d in deg.items():
            if d == 1 and s not in now and al.get(s, s) not in now:
                sec = [x for x in a["sections"] if s in x[:2]][0]
                other = sec[1] if sec[0] == s else sec[0]
                print(f"{cc} {lid} {a['name']}: lost end {S.get(s, {}).get('n', s)} "
                      f"(from {S.get(other, {}).get('n', other)}, {sec[2]} km)")
                total[cc] += 1
print(dict(total))
