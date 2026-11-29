"""T-1193. Per seamless pair ever listed (packs of one country now): the factor each pack's newest joint solve
saw against the factor now. Timeline: borders.json commits up to 11-25, then every seams.py log that wrote it
(any *seams*.log under artifacts/trainworld). Read-only.

    python notes/T-1193/stale_seams.py <tree root> [--cn]     (--cn: mainland China pairs instead)
"""
import json, re, subprocess, sys, time, os
from pathlib import Path
TREE = Path(sys.argv[1]); TW = TREE / "trainworld"; ART = TREE.parent / "artifacts/trainworld"
ART = Path(r"C:/Users/anita/projects/maps/artifacts/trainworld")
sys.path.insert(0, str(TW / "pipeline"))
import pair_files

def git(*a):
    return subprocess.run(["git", "-C", str(TREE), *a], capture_output=True, text=True, encoding="utf-8").stdout
reg = json.loads((TW / "app/src/game/registry.json").read_text(encoding="utf-8"))
cc = {c["id"]: c.get("country") for c in reg["cities"]}
tl = []  # (t, label, {pair: factor})
for line in git("log", "--format=%H %ct", "--", "trainworld/pipeline/borders.json").splitlines():
    h, t = line.split()
    if int(t) > time.mktime((2026, 11, 26, 0, 0, 0, 0, 0, -1)):
        continue
    b = json.loads(git("show", f"{h}:trainworld/pipeline/borders.json"))
    tl.append((int(t), "commit " + h[:9], {tuple(sorted((p["a"], p["b"]))): p["factor"] for p in b.get("seamless", [])}))
pat = re.compile(r"^\s+(\w+)-(\w+): .* factor ([\d.]+)\s*$")
for f in ART.rglob("*seams*.log"):
    txt = f.read_text(encoding="utf-8", errors="replace")
    if "wrote " not in txt:
        continue
    m = {tuple(sorted(x.group(1, 2))): float(x.group(3)) for x in map(pat.match, txt.splitlines()) if x}
    tl.append((f.stat().st_mtime, f.name, m))
cur = {tuple(sorted((p["a"], p["b"]))): p["factor"] for p in json.loads((TW / "pipeline/borders.json").read_text(encoding="utf-8"))["seamless"]}
tl.append((time.time(), "now", cur))
tl.sort(key=lambda x: x[0])
if tl[-2][2] != cur:
    print("warning: the newest seams log is not borders.json now:", tl[-2][1])

def at(pair, t):
    f = None
    for tt, lab, m in tl:
        if tt <= t:
            f = m.get(pair)
    return f

files = pair_files.files(TW / "data/work", "joint")
last = {}  # pack -> (t, file, packs)
for p, e in files.items():
    for i in e["solved"]:
        if i not in last or e["t"] > last[i][0]:
            last[i] = (e["t"], Path(p).name, set(e["packs"]))
pairs = set().union(*[m.keys() for _, _, m in tl])
fmt = lambda t: time.strftime("%m-%d %H:%M", time.localtime(t))
rows = []
for a, b in sorted(pairs):
    if cc.get(a) is None or cc.get(a) != cc.get(b) or (cc.get(a) == "CN") != ("--cn" in sys.argv):
        continue
    now = cur.get((a, b))
    for x, y in ((a, b), (b, a)):
        if x not in last:
            rows.append((f"{a}-{b}", cc[a], x, now, "never solved", "", "STALE?"))
            continue
        t, fn, pk = last[x]
        if y not in pk:
            seen = "other not loaded"
        else:
            seen = at((a, b), t)
        ok = (seen == now) or seen == "other not loaded"
        rows.append((f"{a}-{b}", cc[a], x, now if now is not None else "ordinary", seen if seen is not None else "ordinary", f"{fmt(t)} {fn}", "" if ok else "STALE"))
for r in rows:
    print(" | ".join(map(str, r)))
print("timeline:", [(fmt(t), lab, len(m)) for t, lab, m in tl[-12:]])
