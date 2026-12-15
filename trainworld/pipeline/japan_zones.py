"""T-420 stage 3: Japan's prefecture zones, planned and built as one batch.

    python pipeline/japan_zones.py plan               write pipeline/japan_zones.json (needs the fetched inputs)
    python pipeline/japan_zones.py build <id>         one zone: outline, pack, places, routes, merge, checks
    python pipeline/japan_zones.py run [<id> ...] [--jobs 3]    build zones in parallel, one process each

**Zones.** Every prefecture outside the seven metro packs is one zone. Hokkaido is its four
standard regions (T-3688): Sapporo's pack takes Ishikari, Shiribeshi, Sorachi, Iburi and Hidaka,
and Asahikawa, Obihiro and Hakodate are zones of Kamikawa, Tokachi and Oshima (`HOKKAIDO_ZONES`). A prefecture zone
is named after its prefecture, a Hokkaido zone after its main city (T-4203); its origin is the centre of its
most populous 500 m mesh.

**Per zone.** As the metro packs (notes/T-420.md): census mesh population, economic census jobs
scaled to the census's workers by place of work, P29 schools, OSM from the Geofabrik region
extract whose .poly holds the outline (water from every region near the box). Work at home: the
census's at-home share by municipality of work plus MLIT's 16.8% telework outside the three big
metros at 2 days in 5 (`wfh` in the JSON is the zone's mean, for reference). The
curve uses Japan's commute_reach_km in borders.json. `curve_fit` in the JSON keeps each zone's census fit
it replaced (T-420, T-463: the lowest misplaced share of municipality flows on a grid of curves).
A box over 150M pixels at 25 m takes 50 m water pixels.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import math
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import overlay, unite  # noqa: E402
import build_city as b  # noqa: E402
import checkout  # noqa: E402
import geofabrik  # noqa: E402
import japan  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "japan_zones.json")
ART = os.path.join(checkout.MAPS, "artifacts", "trainworld")
PY = sys.executable

PREFS = {"02": "Aomori", "03": "Iwate", "05": "Akita", "06": "Yamagata", "07": "Fukushima", "09": "Tochigi",
         "10": "Gunma", "15": "Niigata", "16": "Toyama", "17": "Ishikawa", "18": "Fukui", "19": "Yamanashi",
         "20": "Nagano", "22": "Shizuoka", "25": "Shiga", "30": "Wakayama", "31": "Tottori", "32": "Shimane",
         "33": "Okayama", "35": "Yamaguchi", "36": "Tokushima", "37": "Kagawa", "38": "Ehime", "39": "Kochi",
         "41": "Saga", "42": "Nagasaki", "43": "Kumamoto", "44": "Oita", "45": "Miyazaki", "46": "Kagoshima",
         "47": "Okinawa"}
IDS = {"02": "aom", "03": "iwt", "05": "akt", "06": "ygt", "07": "fks", "09": "tcg", "10": "gnm", "15": "nig",
       "16": "tym", "17": "isk", "18": "fki", "19": "yns", "20": "ngn", "22": "szo", "25": "shg", "30": "wky",
       "31": "ttr", "32": "smn", "33": "oky", "35": "ymg", "36": "tks", "37": "kgw", "38": "ehm", "39": "kch",
       "41": "sag", "42": "ngs", "43": "kmm", "44": "oit", "45": "mzk", "46": "kgs", "47": "oka",
       "01-kamikawa": "kmk", "01-tokachi": "tkc", "01-oshima": "osh"}
# Hokkaido's regions outside Sapporo's pack (T-3688, Anita's map of 2026-11-21): zone units by their
# most populous one, which gives the id; the zone takes its main city's name
HOKKAIDO_ZONES = {"01-kamikawa": ("Asahikawa", ["01-kamikawa", "01-rumoi", "01-soya"]),
                  "01-tokachi": ("Obihiro", ["01-tokachi", "01-okhotsk", "01-kushiro", "01-nemuro"]),
                  "01-oshima": ("Hakodate", ["01-oshima", "01-hiyama"])}
HOKKAIDO = [u for _, us in HOKKAIDO_ZONES.values() for u in us]
# the metro packs' units (Sapporo's pack is the whole of central Hokkaido, T-3688): neighbours only
METRO = ["08", "11", "12", "13", "14", "26", "27", "28", "29", "21", "23", "24", "40", "04", "34",
         "01-ishikari", "01-shiribeshi", "01-sorachi", "01-iburi", "01-hidaka"]
REGIONS = ["hokkaido", "tohoku", "kanto", "chubu", "kansai", "chugoku", "shikoku", "kyushu"]
TELEWORK = b.TELEWORK_JP


def _poly(region):
    """A Geofabrik region's .poly as a shapely geometry."""
    from shapely.geometry import Polygon
    path = japan._get(geofabrik.url(f"asia/japan/{region}", ".poly"), os.path.join(b.RAW, "osm", f"asia_japan_{region}.poly"))
    rings, cur, hole = [], None, False
    for line in open(path, encoding="utf-8").read().splitlines()[1:]:
        t = line.strip()
        if not t:
            continue
        if t == "END":
            if cur is not None:
                rings.append((hole, cur))
                cur = None
            continue
        if cur is None:
            cur, hole = [], t.startswith("!")
            continue
        x, y = t.split()[:2]
        cur.append((float(x), float(y)))
    outer = unite([Polygon(r) for h, r in rings if not h])
    holes = [Polygon(r) for h, r in rings if h]
    return overlay(outer, "difference", unite(holes)) if holes else outer


def _unit_geom(u):
    return unite([m[3] for m in japan.municipalities([u])]).buffer(0)


def plan():
    import shapely
    units = list(PREFS) + list(HOKKAIDO)
    geom = {u: _unit_geom(u) for u in units + METRO}
    simple = {u: g.simplify(0.002) for u, g in geom.items()}
    t = japan.mesh_table(japan.POP_MESH, sorted({c for g in geom.values() for c in japan.first_meshes(g.bounds)}))
    codes = t.index.to_numpy(np.int64)
    lat, lon = japan.mesh_sw(codes)
    clat, clon = lat + 1 / 480, lon + 1 / 320
    people = t[japan.POP_MESH + "001"].to_numpy(float)
    pop, top = {}, {}
    for u in units:
        g = geom[u]
        shapely.prepare(g)
        w, s, e, n = g.bounds
        sel = np.flatnonzero((clon >= w) & (clon <= e) & (clat >= s) & (clat <= n))
        sel = sel[shapely.contains_xy(g, clon[sel], clat[sel])]
        pop[u] = float(people[sel].sum())
        i = sel[np.argmax(people[sel])]
        top[u] = (float(people[i]), round(float(clon[i]), 4), round(float(clat[i]), 4))
        print(f"{u}: {pop[u]:,.0f} people (mesh centres); top mesh {top[u][0]:,.0f}", flush=True)

    zones = {**{u: [u] for u in PREFS}, **{lead: list(us) for lead, (_, us) in HOKKAIDO_ZONES.items()}}
    polys = {r: _poly(r) for r in REGIONS}
    out = {}
    for z, us in zones.items():
        us = sorted(us, key=lambda x: -pop[x])
        g = unite([geom[x] for x in us])
        gs = unite([simple[x] for x in us])
        lead = us[0]
        zid = IDS[lead]
        name = PREFS.get(lead) or HOKKAIDO_ZONES[lead][0]
        best = max(us, key=lambda x: top[x][0])
        nb = [x for x in units + METRO if x not in us and simple[x].distance(gs) < 0.02]
        inside = [r for r in REGIONS if polys[r].buffer(0.01).contains(gs)]
        extract = inside[0] if inside else None
        w, s, e, n = g.bounds
        box = shapely.box(w - 0.05, s - 0.05, e + 0.05, n + 0.05)
        near = [r for r in REGIONS if polys[r].intersects(box)]
        if extract is None:
            extract = [r for r in near if polys[r].intersects(gs)]
        k = math.cos(math.radians((s + n) / 2))
        px = ((e - w) * 111.32 * k + 4) * ((n - s) * 111.32 + 4) / 0.025 ** 2
        allw, home = japan.workers_at_work(us)
        h = home
        out[zid] = {"name": name, "units": us, "population": round(sum(pop[x] for x in us)),
                    "neighbours": nb, "origin": [top[best][1], top[best][2]],
                    "extract": f"asia/japan/{extract}" if isinstance(extract, str) else [f"asia/japan/{r}" for r in extract],
                    "water_extracts": [f"asia/japan/{r}" for r in near],
                    "water_cell_m": 50.0 if px > 1.5e8 else 25.0,
                    "census_at_home": round(h, 4), "wfh": round(h + (1 - h) * TELEWORK, 3)}
        print(f"{zid} {name}: {us}, {out[zid]['population']:,} people, extract {out[zid]['extract']}, water {near}, "
              f"{px / 1e6:.0f}M px at 25 m, wfh {out[zid]['wfh']}, neighbours {nb}", flush=True)
    doc = {"task": "T-420 stage 3", "rule": __doc__.split("**Zones.**")[1].split("**Per zone.**")[0].strip(),
           "unit_population": {u: round(p) for u, p in pop.items()}, "zones": out}
    if os.path.exists(OUT):  # keep the census fits' records
        old = json.load(open(OUT, encoding="utf-8"))["zones"]
        for zid, z in out.items():
            if "curve_fit" in old.get(zid, {}):
                z["curve_fit"] = old[zid]["curve_fit"]
    with open(OUT + ".part", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(OUT + ".part", OUT)
    print(f"{len(out)} zones -> {OUT}")


def prefetch_ghsl():
    """Every GHSL tile the zones read, before parallel builds (tile downloads share files)."""
    import tier0
    for zid in json.load(open(OUT, encoding="utf-8"))["zones"]:
        cfg = b.CITIES[zid]
        bounds = tier0.build_boundary(zid, cfg).bounds
        for kind in ("pop", "nres_v", "nres_s"):
            tier0.ghsl_window(kind, bounds, 2020, pad_m=60000.0 if kind == "pop" else 0.0)
        print(f"{zid}: GHSL tiles cached", flush=True)


def build(zid):
    """One zone, start to finish, in this process and its children; stops at the first failure."""
    import tier0
    t0 = time.time()
    cfg = b.CITIES[zid]
    japan.outline(zid)
    tier0.main(zid)
    print(f"[{zid}] pack at {time.time() - t0:.0f} s", flush=True)
    ex = cfg["extract"] if isinstance(cfg["extract"], list) else [cfg["extract"]]
    steps = [["places.py", zid],
             ["routes.py", zid, "--extracts", ",".join(ex), "--workers", "1", "--keep-pbf"],
             ["merge_cells.py", zid],
             ["read_pack.py", zid],
             ["look_water.py", zid, os.path.join(ART, f"T-420s3-{zid}-water.png")]]
    for s in steps:
        subprocess.run([PY, "-u", os.path.join(HERE, s[0]), *s[1:]], check=True)
        print(f"[{zid}] {s[0]} at {time.time() - t0:.0f} s", flush=True)
    print(f"[{zid}] done in {time.time() - t0:.0f} s", flush=True)


def run(ids, jobs):
    """Each zone's build in its own process, `jobs` at a time; a log each, a status line each."""
    from concurrent.futures import ThreadPoolExecutor
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RAYON_NUM_THREADS="1", CARGO_BUILD_JOBS="1", PYTHONIOENCODING="utf-8")
    status = os.path.join(ART, "T-420s3-status.txt")

    def one(zid):
        t = time.time()
        with open(os.path.join(ART, f"T-420s3-{zid}.log"), "w", encoding="utf-8") as log:
            r = subprocess.run([PY, "-u", __file__, "build", zid], stdout=log, stderr=subprocess.STDOUT, env=env)
        line = f"{zid} {'ok' if r.returncode == 0 else 'FAILED'} {time.time() - t:.0f} s"
        with open(status, "a") as f:
            f.write(line + "\n")
        return line
    with ThreadPoolExecutor(jobs) as pool:
        for line in pool.map(one, ids):
            print(line, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "plan":
        plan()
    elif cmd == "ghsl":
        prefetch_ghsl()
    elif cmd == "build":
        build(args[0])
    elif cmd == "run":
        jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 3
        ids = [a for a in args if not a.startswith("--") and not a.isdigit()] or list(json.load(open(OUT, encoding="utf-8"))["zones"])
        run(ids, jobs)
