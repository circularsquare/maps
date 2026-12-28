"""Landing 1's check: the stop lists of a folder of new extracts (osm_<id>.json) against the ones T-8193's trial gave.
python trainworld/notes/T-8193/compare.py <folder>   prints every relation that differs; nothing printed but the count means the same."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.stdout.reconfigure(encoding="utf-8")
C = "artifacts/trainworld/scratch/t8193/c74/"; n = bad = 0
def lines(d):
    node = {e["id"]: e["tags"].get("name") or "?" for e in d["elements"] if e["type"] == "node"}; out = {}
    for e in d["elements"]:
        if e["type"] == "relation" and e["tags"].get("type") != "route_master":
            o = []
            for m in [m for m in e["members"] if m["role"].startswith("stop")] or e["members"]:
                x = node.get(m["ref"], "?")
                if not (o and o[-1] == x and x != "?"): o.append(x)
            out[str(e["id"])] = o
    return out
for f in sorted(glob.glob(os.path.join(sys.argv[1], "osm_???.json"))):
    c = os.path.basename(f)[4:7]; p = C + c + ".json"
    if not os.path.exists(p): print(c, "wasn't in the trial"); continue
    want = {r: v[3] for r, v in json.load(open(p, encoding="utf-8"))["new"].items()}; got = lines(json.load(open(f, encoding="utf-8")))
    for r in sorted({*want, *got}):
        n += 1
        if want.get(r) != got.get(r): bad += 1; print(c, r, "\n  trial ", " > ".join(want.get(r, ["(no such line)"])), "\n  extract", " > ".join(got.get(r, ["(no such line)"])))
print(f"{n} relations, {bad} differ")
