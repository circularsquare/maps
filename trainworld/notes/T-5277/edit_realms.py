"""T-5277 (her 12-14): Georgia, Armenia and Azerbaijan one region, Timor-Leste with Eastern Indonesia, Singapore with Peninsular
Malaysia, Puerto Rico with the Caribbean. Edits app/src/game/realms.json in place, line by line; stops if a line isn't as expected, or says so when already done."""
import json
import os
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "app/src/game/realms.json"
with open(p, encoding="utf-8", newline="") as f:
    text = f.read()
before = {r["id"] for r in json.loads(text)["realms"]}
gone = {"singapore", "timor-leste", "armenia", "azerbaijan", "georgia", "puerto-rico"}
if not before & gone and "caucasus" in before:
    raise SystemExit("already merged")
out = []
for line in text.splitlines(keepends=True):
    def swap(old, new):
        global line
        assert old in line, (old, line)
        line = line.replace(old, new)
    if '"id": "singapore"' in line or '"id": "timor-leste"' in line or '"id": "armenia"' in line or '"id": "azerbaijan"' in line \
            or '"id": "puerto-rico"' in line:
        assert line.rstrip().endswith("},"), line
        continue
    if '"id": "georgia"' in line:
        swap('"id": "georgia", "name": "Georgia", "countries": ["GE"]', '"id": "caucasus", "name": "Caucasus", "countries": ["GE", "AM", "AZ"]')
    elif '"id": "malaysia"' in line:
        swap('"name": "Peninsular Malaysia", ', '"name": "Malaysia and Singapore", "countries": ["SG"], ')
    elif '"id": "id-east"' in line:
        swap('"name": "Eastern Indonesia", ', '"name": "Eastern Indonesia and Timor-Leste", "countries": ["TL"], ')
    elif '"id": "caribbean"' in line:
        swap('"countries": ["JM", ', '"countries": ["PR", "JM", ')
    out.append(line)
new = "".join(out)
after = {r["id"]: r for r in json.loads(new)["realms"]}
assert set(after) == before - gone | {"caucasus"} and after["malaysia"]["countries"] == ["SG"] and after["id-east"]["countries"] == ["TL"] \
    and "PR" in after["caribbean"]["countries"]
tmp = p.with_name(p.name + ".part")
with open(tmp, "w", encoding="utf-8", newline="") as f:
    f.write(new)
os.replace(tmp, p)
print(len(before), "->", len(after), "regions")
