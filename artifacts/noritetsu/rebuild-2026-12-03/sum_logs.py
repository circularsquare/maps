"""Sum the last timestamp of every rebuild log, per step, and count built countries."""
import re
from pathlib import Path

N = Path(r"C:\Users\anita\projects\maps\noritetsu")
tot = {"build_model": 0.0, "build_tiles": 0.0}
n = {k: 0 for k in tot}
for f in (N / "data" / "logs").glob("rebuild_*_build_*.txt"):
    step = "build_model" if f.name.endswith("build_model.txt") else "build_tiles"
    ts = re.findall(r"^\[\s*([0-9.]+)s\]", f.read_text(encoding="utf-8", errors="replace"), re.M)
    if ts:
        tot[step] += float(ts[-1])
        n[step] += 1
built = [p.name for p in (N / "dist" / "data").iterdir() if (p / "lines.json").exists()]
print({k: (n[k], round(tot[k] / 60)) for k in tot}, "minutes;", len(built), "countries built")
