"""python probe_redund.py <cc> <out dir>: a full OSM-only build of <cc> into <out dir>, printing each
chord _redundant_chords drops with how far the two sections it keeps (A-B, B-C) stray from the
dropped chord's track."""
import os
import sys
from pathlib import Path

NORI = Path(r"C:\Users\anita\projects\maps\noritetsu")
sys.path.insert(0, str(NORI))
os.chdir(NORI)
import build_model as bm  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
cc, out = sys.argv[1], sys.argv[2]
orig = bm._redundant_chords


def far(geom_from, geom_to):
    """The furthest any vertex of geom_from lies from the polyline geom_to, in metres."""
    return max(bm._off_m([(float(x), float(y))], geom_to) for x, y in geom_from)


def spy(sections, refused, pts_of):
    adj = {}
    for (a, b), v in sections.items():
        adj.setdefault(a, {})[b] = (a, b)
        adj.setdefault(b, {})[a] = (a, b)
    gone = set()
    for (a, c) in sorted(sections, key=lambda k: -sections[k]["km"]):
        km = sections[(a, c)]["km"]
        g = sections[(a, c)]["geom"]
        for b in refused & adj.get(a, {}).keys() & adj.get(c, {}).keys():
            if b in (a, c) or (a, c) in gone:
                continue
            ab, bc = sections[adj[a][b]], sections[adj[b][c]]
            if abs(ab["km"] + bc["km"] - km) > bm.REDUNDANT_FRAC * km:
                continue
            offb = bm._off_m(pts_of(b), g)
            if offb > bm.ALONGSIDE_M:
                continue
            print(f"DROP {a} | {b} | {c}  chord {km:.3f}  ab {ab['km']:.3f} bc {bc['km']:.3f}  "
                  f"B off {offb:.0f} m  ab far {far(ab['geom'], g):.0f} m  bc far {far(bc['geom'], g):.0f} m  "
                  f"chord far from ab+bc {min(far(g, ab['geom']), 9e9):.0f}/{far(g, bc['geom']):.0f} m",
                  flush=True)
            gone.add((a, c))
            break
    return orig(sections, refused, pts_of)


bm._redundant_chords = spy
sys.argv = ["build_model.py", "--region", cc, "--out", out]
bm.main()
