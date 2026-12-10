"""Shipped aliases.json line aliases: how many, how many point at a live line of the country,
and how many line ids in data/logs/lines_snapshot.json are gone with no alias."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
D = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
tot = dead = n = cross = 0
all_ids = {}
for d in sorted(D.iterdir()):
    if not (d / "lines.json").exists():
        continue
    ids = {l["id"] for l in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]}
    all_ids[d.name] = ids
for cc, ids in all_ids.items():
    a = D / cc / "aliases.json"
    if not a.exists():
        continue
    al = json.loads(a.read_text(encoding="utf-8"))
    ln = al.get("lines", {})
    tot += len(ln)
    bad = [k for k, v in ln.items() if v not in ids]
    elsewhere = [k for k in bad if any(ln[k] in o for c, o in all_ids.items() if c != cc)]
    cross += len(elsewhere)
    dead += len(bad) - len(elsewhere)
    if bad:
        print(cc, len(ln), "aliases;", len(bad), "not live here,", len(elsewhere), "live in another country;",
              bad[:4], [ln[k] for k in bad[:4]])
    pc = al.get("pieces", {})
    if pc:
        n += 1
print("total", tot, "dead", dead, "cross", cross, "countries with pieces", n)
snap = Path(r"C:\Users\anita\projects\maps\noritetsu\data\logs\lines_snapshot.json")
if snap.exists():
    s = json.loads(snap.read_text(encoding="utf-8"))
    print("snapshot keys", list(s)[:5] if isinstance(s, dict) else type(s))
