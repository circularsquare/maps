"""T-4686: the retire.py spec for a country from its dry plan (dry.py, then plan_edit's shape edit if any).

    spec.py <ISO3> <dry plan.json> <out spec.json> [why]

retire: each live zone row the dry plan drops -> the changed or new row of its name, else the one holding most of its units; rows: every planned
row of the country in the dry plan; names: a dropped row's zone-names.json entry moves to its successor when both
carry the same plan name, else it is dropped."""
import json
import sys
import collections
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
T = Path(__file__).resolve().parents[3]
iso, dry_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
live = json.loads((T / "pipeline/world_plan.json").read_text(encoding="utf-8"))
dry = json.loads(Path(dry_path).read_text(encoding="utf-8"))
zn = json.loads((T / "app/src/game/zone-names.json").read_text(encoding="utf-8"))


def rows(doc):
    return {r["id"]: r for r in doc["metros"] if (r.get("units") or {}).get(iso)}


a, b = rows(live), rows(dry)
changed = {k for k, r in b.items() if k not in a or set(a[k]["units"][iso]) != set(r["units"][iso])}
retire, names_drop, names_set = {}, [], {}
for k in sorted(k for k in a if k not in b):
    mine = set(a[k]["units"][iso])
    cnt = collections.Counter({k2: len(mine & set(b[k2]["units"][iso])) for k2 in changed})
    same = [k2 for k2 in cnt if cnt[k2] and b[k2]["name"] == a[k]["name"]]  # a tie goes to the row of the same name
    top = cnt.most_common(1)[0] if cnt else None
    succ = same[0] if same else (top[0] if top and top[1] else "")
    retire[k] = succ
    if k in zn:
        names_drop.append(k)
        if succ and a[k]["name"] == b[succ]["name"] and succ not in zn:
            names_set[succ] = zn[k]
spec = {"task": "T-4686", "iso": iso, "why": sys.argv[4] if len(sys.argv) > 4 else "replan on ground distances (T-2094) and the zone rules since",
        "retire": retire, "rows": sorted(k for k, r in b.items() if r.get("status", "planned") == "planned"),
        "names": {"drop": names_drop, "set": names_set}}
Path(out).write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{iso}: retire {len(retire)} (no successor: {[k for k, v in retire.items() if not v]}), rows {len(spec['rows'])}, "
      f"names drop {len(names_drop)} set {len(names_set)} -> {out}")
