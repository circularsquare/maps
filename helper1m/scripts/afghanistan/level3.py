"""Afghanistan level 3: the 401 districts with Kabul district (AF0101) split into its nahias.

    C:\\Python39\\python.exe helper1m\\scripts\\afghanistan\\level3.py   rewrites level 3 in
                                                                   population.csv
    C:\\Python39\\python.exe helper1m\\scripts\\build_country.py afghanistan

fetch.py runs this too, after levels 1-2. Writes data/afghanistan/level3.gpkg (code, name,
parent, group) and returns the level-3 population rows.

Counts: NSIA / GSIA Table 7, "Settled population of Kabul City by District (nahia) and Sex",
in the same publications as the district figures (1403 PDF, 1404 workbook sheet
"نواحی کابل", 1405 PDF), copied into kabul_nahias.csv. NSIA lists nahias 1-17; its 17
sum exactly to its Kabul provincial centre, which is all of AF0101, in each year. Nahia 14
is printed as zero: Kabul Municipality counts it with Paghman's centre (NSIA's note). Nahias
18-22 are counted in the surrounding districts (Deh Sabz, Bagrami, Chahar Asyab), as are
their outlines on COD-AB, so they are not part of Kabul district here either.
Outlines: OpenStreetMap's 22 nahia relations (boundary=administrative, admin_level=7,
"1st District" ... "22nd District"), fetched through Nominatim's lookup into
data/afghanistan/raw/kabul_nahias_osm.json. Each part's land is its nahia clipped to COD's
AF0101; land of AF0101 outside nahias 1-17 (slivers along the edge, and an 8 km2 piece of
nahia 19 that COD puts in Kabul) goes to the part it shares the longest edge with.
A nahia with no land inside AF0101 joins the nahia it shares the longest border with:
nahia 12 (71,563 in 2026) lies wholly in COD's Bagrami and Deh Sabz, so its people are
drawn with nahia 16 as "Kabul Nahias 12 and 16".
Years: each year's parts are that year's NSIA nahia shares apportioned (largest remainder)
to AF0101's figure, so parts sum exactly; with NSIA's own years they are NSIA's numbers.
"""
import csv
import json
import os
import re
import sys
import urllib.parse
import urllib.request

os.environ.setdefault("OMP_NUM_THREADS", "2")
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import shape  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "helper1m", "data", "afghanistan")
TABLE = os.path.join(HERE, "kabul_nahias.csv")
OSM = os.path.join(DATA, "raw", "kabul_nahias_osm.json")
OUT_GPKG = os.path.join(DATA, "level3.gpkg")
CRS = "ESRI:54009"
KABUL = "AF0101"
# OSM relations of Kabul's 22 nahias (names "1st District" ... "22nd District")
OSM_IDS = list(range(13218137, 13218152)) + list(range(13218851, 13218858))


def log(*a):
    print("  level 3:", *a)


def apportion(shares, total):
    shares = np.asarray(shares, float)
    raw = shares / shares.sum() * total
    out = np.floor(raw).astype(int)
    rem = int(total - out.sum())
    if rem:
        out[np.argsort(-(raw - out))[:rem]] += 1
    return out


def read_table():
    """{nahia: {year: pop}} from kabul_nahias.csv; the 2025 column checked against the
    1404 workbook when it is there."""
    t = {}
    for r in csv.DictReader(open(TABLE, encoding="utf-8")):
        t[int(r["nahia"])] = {int(y): int(v) for y, v in r.items() if y != "nahia"}
    xlsx = os.path.join(DATA, "raw", "nsia_1404.xlsx")
    if os.path.exists(xlsx):
        import openpyxl
        ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["نواحی کابل"]
        got = {}
        for row in ws.iter_rows(values_only=True):
            if row[0] and re.fullmatch(r"\d\d", str(row[0])) and isinstance(row[5], (int, float)):
                got[int(row[0])] = int(row[5])
        bad = {n: (got.get(n), t[n][2025]) for n in t if got.get(n) != t[n][2025]}
        assert not bad, f"kabul_nahias.csv 2025 differs from the 1404 workbook: {bad}"
    return t


def nahia_outlines():
    """GeoDataFrame nahia, geometry (EPSG:4326) of the 22 OSM nahias, fetched once."""
    if not os.path.exists(OSM):
        url = ("https://nominatim.openstreetmap.org/lookup?" + urllib.parse.urlencode(dict(
            osm_ids=",".join(f"R{i}" for i in OSM_IDS), format="jsonv2", polygon_geojson=1,
            extratags=1, namedetails=1)))
        req = urllib.request.Request(url, headers={"User-Agent": "helper1m-map-tool/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
        with open(OSM, "wb") as f:
            f.write(body)
    recs = []
    for h in json.load(open(OSM, encoding="utf-8")):
        n = int(re.match(r"(\d+)", h["namedetails"]["name:en"]).group(1))
        recs.append(dict(nahia=n, osm_id=h["osm_id"], geometry=shape(h["geojson"])))
    g = gpd.GeoDataFrame(recs, crs=4326).sort_values("nahia")
    assert sorted(g.nahia) == list(range(1, 23)), sorted(g.nahia)
    return g


def edge(a, b):
    """Length of the border two polygons share (metres)."""
    return shapely.length(shapely.intersection(a.buffer(30), b.boundary))


def split_kabul(kab, table):
    """Returns [(name, nahias, geometry in CRS)] tiling kab."""
    nah = nahia_outlines().to_crs(CRS).set_index("nahia").geometry
    nah = nah.apply(shapely.make_valid)
    counted = [n for n in sorted(table) if any(table[n].values())]
    for n in sorted(table):
        if n not in counted:
            log(f"nahia {n}: no people in NSIA's table, left out")
    land, taken = {}, shapely.Polygon()
    for n in counted:
        g = nah[n].intersection(kab).difference(taken)
        g = shapely.union_all([p for p in getattr(g, "geoms", [g])
                               if p.geom_type in ("Polygon", "MultiPolygon")])
        if g.area > 0.02 * nah[n].area:
            land[n] = g
            taken = taken.union(g)
    groups = {n: [n] for n in land}
    for n in counted:
        if n in land:
            continue
        best = max(land, key=lambda m: edge(nah[n], nah[m]))
        groups[best].append(n)
        log(f"nahia {n}: {nah[n].intersection(kab).area / nah[n].area:.0%} of its land in "
            f"{KABUL}, its people go with nahia {best}")
    geoms = {n: land[n] for n in groups}
    # AF0101 land outside every counted nahia, and pieces cut off by the clip, go to the
    # part they share the longest edge with
    rest = kab.difference(shapely.union_all(list(geoms.values())))
    loose = [p for p in getattr(rest, "geoms", [rest]) if p.area > 1]
    for n, g in geoms.items():
        ps = sorted(getattr(g, "geoms", [g]), key=lambda p: -p.area)
        if len(ps) > 1:
            geoms[n] = ps[0]
            loose += ps[1:]
    while loose:
        left = []
        for p in loose:
            best = max(geoms, key=lambda n: edge(p, geoms[n]))
            if edge(p, geoms[best]) > 1:
                geoms[best] = shapely.union_all([geoms[best], p])
            else:
                left.append(p)
        if len(left) == len(loose):
            log(f"{len(left)} pieces touching no part ({sum(p.area for p in left) / 1e6:.2f} km2)"
                " go to the nearest")
            for p in left:
                best = min(geoms, key=lambda n: geoms[n].distance(p))
                geoms[best] = shapely.union_all([geoms[best], p])
            break
        loose = left
    out = []
    for n in sorted(groups):
        ns = sorted(groups[n])
        name = (f"Kabul Nahia {ns[0]}" if len(ns) == 1 else
                "Kabul Nahias " + ", ".join(map(str, ns[:-1])) + f" and {ns[-1]}")
        out.append((name, ns, shapely.make_valid(geoms[n])))
    return out


def write_gpkg(g, path):
    tmp = path + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    g.to_file(tmp, driver="GPKG")
    os.replace(tmp, path)


def build(l2_rows):
    """l2_rows: [(code, 2, year, pop)]. Writes OUT_GPKG; returns level-3 rows."""
    pops = {}
    for code, _, year, pop in l2_rows:
        pops.setdefault(code, {})[year] = pop
    table = read_table()
    adm2 = gpd.read_file(os.path.join(DATA, "boundaries", "adm2.gpkg"))
    kab = shapely.make_valid(adm2[adm2.code == KABUL].to_crs(CRS).geometry.iloc[0])
    parts = split_kabul(kab, table)
    recs, rows = [], []
    years = sorted(pops[KABUL])
    tyears = sorted({y for v in table.values() for y in v})
    for y in years:
        ty = min(tyears, key=lambda t: abs(t - y))     # nearest NSIA year's shares
        if y in tyears:
            assert sum(v[y] for v in table.values()) == pops[KABUL][y], \
                f"NSIA nahias {y} do not sum to {KABUL}"
        shares = [sum(table[n][ty] for n in ns) for _, ns, _ in parts]
        for (name, ns, _), p in zip(parts, apportion(shares, pops[KABUL][y])):
            rows.append((f"{KABUL}-{ns[-1]:02d}", 3, y, int(p)))
    group = adm2.loc[adm2.code == KABUL, "group"].iloc[0]
    gk = gpd.GeoSeries([g for *_, g in parts], crs=CRS).to_crs(4326)
    for (name, ns, _), g in zip(parts, gk):
        recs.append(dict(code=f"{KABUL}-{ns[-1]:02d}", name=name, parent=KABUL, group=group,
                         geometry=g))
    for r in adm2.itertuples():
        if r.code == KABUL:
            continue
        recs.append(dict(code=f"{r.code}-00", name=r.name, parent=r.code, group=r.group,
                         geometry=r.geometry))
        for y, p in sorted(pops.get(r.code, {}).items()):
            rows.append((f"{r.code}-00", 3, y, p))
    out = gpd.GeoDataFrame(recs, geometry="geometry", crs=4326)
    write_gpkg(out, OUT_GPKG)
    y = years[-1]
    s = sorted(p for c, lv, yy, p in rows if yy == y and c.startswith(KABUL + "-"))
    log(f"{KABUL}: {len(parts)} parts, {s[0]:,}-{s[-1]:,} in {y}; {len(out)} units -> "
        f"{os.path.basename(OUT_GPKG)}")
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = os.path.join(DATA, "population.csv")
    df = pd.read_csv(path, dtype={"code": str})
    l2 = [(c, 2, int(y), int(p)) for c, y, p in
          df[df.level == 2][["code", "year", "pop"]].itertuples(index=False)]
    rows = build(l2)
    new = pd.DataFrame(rows, columns=["code", "level", "year", "pop"])
    out = pd.concat([df[df.level != 3], new]).sort_values(["level", "code", "year"])
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)
    for y in sorted(new.year.unique()):
        a = new[new.year == y]["pop"].sum()
        b = df[(df.level == 2) & (df.year == y)]["pop"].sum()
        assert a == b, (y, a, b)
        print(f"  level 3 {y}: {a:,} (level 2 {b:,})")
    print(f"wrote {path}")
