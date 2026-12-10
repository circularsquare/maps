"""python probe_sets.py <cc> <out dir>: a full OSM-only build of <cc>; on a JSON dump that meets a set,
print where in the object the set sits."""
import json
import os
import sys
from pathlib import Path

NORI = Path(r"C:\Users\anita\projects\maps\noritetsu")
sys.path.insert(0, str(NORI))
os.chdir(NORI)
import build_model as bm  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cc, out = sys.argv[1], sys.argv[2]
orig = json.dump


def where(o, path, found):
    if isinstance(o, set):
        found.append((path, sorted(map(str, o))[:5]))
    elif isinstance(o, dict):
        for k, v in o.items():
            where(v, f"{path}.{k}", found)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            where(v, f"{path}[{i}]", found)


def dump(o, f, *a, **k):
    found = []
    where(o, "", found)
    if found:
        print("SETS in", getattr(f, "name", f), len(found), found[:10], flush=True)
        if isinstance(o, dict) and isinstance(o.get("lines"), list):
            for path, _v in found[:10]:
                i = int(path.split("[")[1].split("]")[0])
                l = o["lines"][i]
                print("   line", l.get("id"), l.get("name"), l.get("src"), flush=True)
    return orig(o, f, *a, **k)


bm.json.dump = dump
sys.argv = ["build_model.py", "--region", cc, "--out", out]
bm.main()
