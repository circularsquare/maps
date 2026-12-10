"""Split ccs.txt into three lists of about equal rebuild minutes (rebuild.py's MINUTES, 1 for the
rest), longest first round-robin; writes grp1.txt .. grp3.txt."""
import sys
from pathlib import Path

H = Path(__file__).parent
sys.path.insert(0, r"C:\Users\anita\projects\maps\noritetsu\tools")
from rebuild import MINUTES  # noqa: E402

ccs = (H / "ccs.txt").read_text(encoding="utf-8").split()
groups = [[], [], []]
load = [0, 0, 0]
for cc in sorted(ccs, key=lambda c: -MINUTES.get(c, 1)):
    i = load.index(min(load))
    groups[i].append(cc)
    load[i] += MINUTES.get(cc, 1)
for i, g in enumerate(groups, 1):
    (H / f"grp{i}.txt").write_text(" ".join(g), encoding="utf-8")
    print(i, load[i - 1], len(g), " ".join(g))
