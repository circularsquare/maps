import gzip, hashlib, sys, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
ccs = sorted(d.name for d in D.iterdir() if (d / "lines.json").exists())
def chk(rel):
    p = D / rel
    if not p.exists(): return None
    req = urllib.request.Request("https://data.anita.garden/noritetsu/data/" + rel, headers={"Accept-Encoding": "gzip", "User-Agent": "noritetsu-check"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read(); h = r.headers
    except Exception as e:
        return (rel, "ERR " + str(e))
    if b[:2] == b"\x1f\x8b": b = gzip.decompress(b)
    if hashlib.md5(b).digest() != hashlib.md5(p.read_bytes()).digest():
        return (rel, h.get("cf-cache-status"), h.get("Last-Modified"), h.get("Cache-Control"))
    return None
rels = [f"{cc}/{n}" for cc in ccs for n in ("lines.json", "stations.json", "aliases.json", "foot.json", "along.json")]
with ThreadPoolExecutor(16) as ex:
    bad = [r for r in ex.map(chk, rels) if r]
print(len(rels), "checked,", len(bad), "differ")
for b in bad[:60]: print(b)
