"""python cmp_probe.py <tag> <cc> [line id ...]: km of lines, shipped vs base probe vs <tag> probe;
with no ids, the 25 biggest movers between shipped and <tag>."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).parent
tag, cc, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
d = {l["id"]: l for l in json.loads((Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data") / cc / "lines.json")
                                    .read_text(encoding="utf-8"))["lines"]}
b = json.loads((H / f"short_base_{cc}.json").read_text(encoding="utf-8"))
v = json.loads((H / f"short_{tag}_{cc}.json").read_text(encoding="utf-8"))
print(f"{cc}: near-zero (OSM half) base {len(b['short'])} -> {tag} {len(v['short'])}")
if not ids:
    rows = [(v["line_km"][k] - d[k]["km"], k) for k in v["line_km"] if k in d and d[k].get("src") == "osm"]
    ids = [k for _x, k in sorted(rows, key=lambda r: -abs(r[0]))[:25]]
for k in ids:
    print(f"  {k} {d.get(k, {}).get('name')}: shipped {d.get(k, {}).get('km')}, base {b['line_km'].get(k)}, "
          f"{tag} {v['line_km'].get(k)}")
