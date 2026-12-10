"""Copy every country's lines.json, stations.json and aliases.json from dist/data into pre/<cc>/
(the shipped state before the rebuild, for judge.py afterwards); print the country codes."""
import shutil
from pathlib import Path

DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
PRE = Path(__file__).parent / "pre"
ccs = []
for d in sorted(DIST.iterdir()):
    if d.is_dir() and (d / "lines.json").exists():
        ccs.append(d.name)
        (PRE / d.name).mkdir(parents=True, exist_ok=True)
        for f in ("lines.json", "stations.json", "aliases.json"):
            if (d / f).exists():
                shutil.copy2(d / f, PRE / d.name / f)
(Path(__file__).parent / "ccs.txt").write_text(" ".join(ccs), encoding="utf-8")
print(len(ccs), " ".join(ccs))
