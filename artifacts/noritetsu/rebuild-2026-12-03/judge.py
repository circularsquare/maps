"""Per trial country: near-zero sections before (dist) and after (trial), line and station ids gone
and whether the trial's aliases.json carries them, and the lines whose km moved most.

    python judge.py <trial dir> cc ...
"""
import json
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DIST = Path(r"C:\Users\anita\projects\maps\noritetsu\dist\data")
T = Path(sys.argv[1])


def crow(A, B):
    k = math.cos(math.radians((A["y"] + B["y"]) / 2))
    return math.hypot((A["x"] - B["x"]) * k * 111320, (A["y"] - B["y"]) * 110570)


def load(d):
    L = json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]
    S = json.loads((d / "stations.json").read_text(encoding="utf-8"))["stations"]
    A = json.loads((d / "aliases.json").read_text(encoding="utf-8"))
    return {l["id"]: l for l in L}, S, A


def short(L, S):
    out = []
    for l in L.values():
        for a, b, km in (s[:3] for s in l["sections"]):
            A, B = S.get(a), S.get(b)
            if not A or not B or A.get("j") or B.get("j"):
                continue
            c = crow(A, B)
            if c > 200 and km * 1000 < 0.5 * c:
                out.append((l["id"], l.get("kind"), l["name"], A["n"], B["n"], km, round(c / 1000, 3)))
    return out


for cc in sys.argv[2:]:
    if not (T / cc / "lines.json").exists():
        print(f"{cc}: no trial build")
        continue
    La, Sa, Aa = load(DIST / cc)
    Lb, Sb, Ab = load(T / cc)
    sa, sb = short(La, Sa), short(Lb, Sb)
    gone_l = [k for k in La if k not in Lb]
    la = Ab.get("lines", {})
    unal_l = [k for k in gone_l if la.get(k) not in Lb]
    reg_gone = [k for k in gone_l if La[k].get("src") != "osm"]
    gone_s = [k for k in Sa if k not in Sb]
    sal = Ab.get("stations", {})
    unal_s = [k for k in gone_s if sal.get(k) not in Sb]
    # old aliases still reaching a live line / station
    old_l = [k for k in Aa.get("lines", {}) if k not in Lb and la.get(k) not in Lb]
    moved = []
    for k in La:
        if k in Lb and round(La[k]["km"], 2) != round(Lb[k]["km"], 2):
            moved.append((Lb[k]["km"] - La[k]["km"], k, La[k].get("src"), La[k].get("kind"), La[k]["name"],
                          La[k]["km"], Lb[k]["km"], len(La[k]["sections"]), len(Lb[k]["sections"])))
    chg = sum(1 for k in La if k in Lb and sorted(tuple(s[:2]) for s in La[k]["sections"])
              != sorted(tuple(s[:2]) for s in Lb[k]["sections"]))
    print(f"== {cc}: near-zero {len(sa)} -> {len(sb)}; lines {len(La)} -> {len(Lb)}, "
          f"{len(moved)} km moved, {chg} sections changed; line ids gone {len(gone_l)} "
          f"({len(reg_gone)} register), unaliased {len(unal_l)}; old line aliases dead {len(old_l)}; "
          f"station ids gone {len(gone_s)}, unaliased {len(unal_s)}")
    for k in unal_l[:10]:
        print(f"   UNALIASED line {k} {La[k].get('src')} {La[k]['name']} {La[k]['km']}")
    nbr = {}
    for l in La.values():
        for s in l["sections"]:
            nbr.setdefault(s[0], []).append((s[2], s[1]))
            nbr.setdefault(s[1], []).append((s[2], s[0]))
    for k in unal_s[:20]:
        via = next(((km, n) for km, n in sorted(nbr.get(k, ())) if n in Sb and not Sb[n].get("j")), None)
        print(f"   UNALIASED station {k} {Sa[k]['n']}; nearest old neighbour live now: "
              f"{via and (via[1], Sb[via[1]]['n'], via[0])}")
    for k in gone_l[:15]:
        t = la.get(k)
        print(f"   gone {k} {La[k].get('src')} {La[k]['name']} {La[k]['km']} -> {t} "
              f"{Lb[t]['name'] if t in Lb else ''} {Lb[t]['km'] if t in Lb else ''}")
    moved.sort(key=lambda r: -abs(r[0]))
    for r in moved[:40]:
        print("   km %+8.2f  %s %s %s %s  %.2f -> %.2f  secs %d -> %d" % r)
    left = sorted(sb, key=lambda r: -(r[6] - r[5]))
    for r in left[:12]:
        print("   still short", r)
