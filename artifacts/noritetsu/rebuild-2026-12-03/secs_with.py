"""python secs_with.py <trial dir> <cc> <line id> <name part> ...: sections of the line, before (shipped)
and after (trial), that touch a station whose name contains any of the parts."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
T, cc, lid, parts = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]


def show(d, tag):
    L = {l["id"]: l for l in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]}
    S = json.loads((d / "stations.json").read_text(encoding="utf-8"))["stations"]
    name = lambda s: S[s]["n"]
    line = L[lid]
    print(f"{tag}: {line['name']} {line['km']} km")
    for sec in line["sections"]:
        na, nb = name(sec[0]), name(sec[1])
        if any(p in na or p in nb for p in parts):
            print(f"   {na} - {nb}  {sec[2]}")


show(DIST / cc, "shipped")
show(T / cc, "trial")
