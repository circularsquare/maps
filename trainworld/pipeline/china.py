"""T-291: China's inputs for a tier 0 city (Shanghai first), through tier0's hooks.

- **Outline and districts**: OSM boundary=administrative admin_level=6 relations (the county-level
  districts) read from the Geofabrik extract, kept by their Chinese name, clipped to land by the
  OSM coastline polygons (OSM's district lines run far out to sea), cached as a small GeoJSON (the
  .pbf is deleted after routes.py).
- **Population** (T-1150): the 7th national census (2020-11-01) by township, from helper1m's China
  table (the ASPECT 100 m grid, Ju et al. 2025, built on 40,718 townships' counts, summed over each
  2018 township outline and scaled to the census counties), spread inside each township by tier 0's
  bounded GHSL. The counts are scaled so each province, prefecture and district in china_totals.csv
  (T-4044) sums to its newest year-end total (newest_factors); every planned mainland metro and
  zone row (T-1185: the zone rule's module) and Shanghai takes the townships through
  township_population.
- **Jobs**: the 5th economic census (end of 2023), persons employed in legal-person units by
  district (JOBS below), spread inside each district by tier 0's proxy.

    python pipeline/china.py sha      (writes the districts file and prints what it holds)
    python pipeline/china.py townships <helper1m/countries/china/adm4>   (writes TOWNSHIPS from it)
    python pipeline/china.py totals   (each china_totals.csv row against its townships' scaled sum)
"""
import json
import math
import os
import sys

import numpy as np
import shapely
from shapely import make_valid
from shapely.geometry import mapping, shape

from geom import overlay, unite
import build_city as b
import england
import row_caches
import tier0

# Shanghai's 16 districts: OSM name -> pinyin. People come from the townships (china_totals.csv has only a Shanghai row).
SHANGHAI = {
    "黄浦区": "Huangpu", "徐汇区": "Xuhui", "长宁区": "Changning", "静安区": "Jing'an", "普陀区": "Putuo",
    "虹口区": "Hongkou", "杨浦区": "Yangpu", "闵行区": "Minhang", "宝山区": "Baoshan", "嘉定区": "Jiading",
    "浦东新区": "Pudong", "金山区": "Jinshan", "松江区": "Songjiang", "青浦区": "Qingpu", "奉贤区": "Fengxian",
    "崇明区": "Chongming",
}
DISTRICTS = {"sha": SHANGHAI}
# Jing'an's relation is broken in OSM (2026-10: its box reaches 33.4 N): its 13 subdistricts and
# Pengpu town. Baoshan's does not assemble either and is the remainder.
SUBDISTRICTS = {"sha": {"静安区": ["静安寺街道", "南京西路街道", "江宁路街道", "石门二路街道", "曹家渡街道", "天目西路街道",
                                 "北站街道", "宝山路街道", "芷江西路街道", "共和新路街道", "大宁路街道", "彭浦新村街道",
                                 "临汾路街道", "彭浦镇"]}}
# Persons employed in legal-person units by district, end of 2023, in 10,000s: Shanghai's 5th
# economic census bulletin no. 1 (2025-04-24), table 1-5; JOBS_URL.
_JOBS_SH = {"浦东新区": 287.9, "黄浦区": 71.3, "徐汇区": 102.8, "长宁区": 60.2, "静安区": 97.4, "普陀区": 52.5,
            "虹口区": 40.9, "杨浦区": 51.1, "闵行区": 127.8, "宝山区": 76.6, "嘉定区": 87.4, "金山区": 39.4,
            "松江区": 85.2, "青浦区": 55.0, "奉贤区": 58.4, "崇明区": 16.1}
JOBS = {"sha": {k: v * 1e4 for k, v in _JOBS_SH.items()}}
JOBS_URL = "https://tjj.sh.gov.cn/cmsres/b3/b36d6d16841e4ac0a64a2e6664c69833/85fdf28606c6847035976a586d8d028d.pdf"
TOWNSHIPS = os.path.join(b.RAW, "tier0", "china_townships", "townships.fgb")
TOWNSHIPS_NAME = ("7th national census 2020 by township (ASPECT 100 m grid, Ju et al. 2025, figshare 27323106, "
                  "summed over 2018 township outlines and scaled to the census counties), scaled so each province, "
                  "prefecture and district sums to its newest year-end resident total (pipeline/china_totals.csv)")
TOTALS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "china_totals.csv")
_FACTORS = None
COVERED_TOLERANCE = 0.002  # sources round each child to 100 or 10,000 people; the real table's worst gap is Jiangxi's 100
FACTOR_RANGE = (0.5, 2.0)  # a remainder this far from its 2020 count is a typo or a wrong join, not growth


def derive_factors(rows, county_pop):
    """({county code: factor}, [(row, its total, what its townships sum to)]) from the totals rows and
    the 2020 count of each county (6 digits). A row's `codes` are codes of the townships file's `county`
    column (helper1m's numbering, not GB/T 2260) of one length (2 a province, 4 a prefecture, 6 a county),
    joined by + where merged or redrawn since 2018. A county takes the factor of
    the longest row holding its code: that row's total minus its child rows' totals, over the 2020 count
    of the counties no child row covers; a county in no row keeps factor 1. Refuses, naming the row."""
    if not rows:
        raise SystemExit("china_totals: no rows (an empty table would leave every county on its 2020 count)")
    parsed, owner = [], {2: {}, 4: {}, 6: {}}
    for r in rows:
        if any(not str(r.get(k) or "").strip() for k in ("codes", "name", "year", "total")):
            raise SystemExit(f"china_totals: row {r.get('name') or r.get('codes')!r}: codes, name, year and total must all be filled")
        try:
            total = float(r["total"])
        except ValueError:
            total = float("nan")
        if not math.isfinite(total) or total <= 0:
            raise SystemExit(f"china_totals: {r['name']}: total {r['total']!r} must be a positive number")
        codes = tuple(c.strip() for c in r["codes"].split("+"))
        n = len(codes[0])
        if n not in owner or any(len(c) != n or not c.isdigit() for c in codes):
            raise SystemExit(f"china_totals: {r['name']}: codes {r['codes']!r} must be 2, 4 or 6 digits each, all one length")
        for c in codes:
            if not any(k.startswith(c) for k in county_pop):
                raise SystemExit(f"china_totals: {r['name']}: code {c} is in no township's county")
            if c in owner[n]:
                raise SystemExit(f"china_totals: {r['name']}: code {c} is also in {owner[n][c]['name']}")
            owner[n][c] = r
        r["_codes"], r["_level"], r["total"] = codes, n, total
        parsed.append(r)
    years = {}
    for r in parsed:
        for c in r["_codes"]:
            if years.setdefault(c[:2], r) is not r and years[c[:2]]["year"] != r["year"]:
                raise SystemExit(f"china_totals: {r['name']}: year {r['year']} but {years[c[:2]]['name']} has {years[c[:2]]['year']} in province {c[:2]}")

    def longest(code, below=7):
        for n in (6, 4, 2):
            if n < below and code[:n] in owner[n]:
                return owner[n][code[:n]]
        return None

    kids = {id(r): [] for r in parsed}
    for r in parsed:
        parents = {id(p) if (p := longest(c, r["_level"])) else None: p for c in r["_codes"]}
        if len(parents) > 1:
            raise SystemExit(f"china_totals: {r['name']}: its codes lie in more than one parent row")
        if (p := next(iter(parents.values()))):
            kids[id(p)].append(r)
    base = {id(r): 0.0 for r in parsed}
    for k, pop in county_pop.items():
        if (r := longest(k)):
            base[id(r)] += pop
    factor = {}
    for r in parsed:
        rest = r["total"] - sum(c["total"] for c in kids[id(r)])
        if base[id(r)] <= 0:  # its children cover it whole: a check row, to the sources' rounding
            if abs(rest) > COVERED_TOLERANCE * r["total"]:
                raise SystemExit(f"china_totals: {r['name']}: its total {r['total']:,.0f} but its child rows sum to "
                                 f"{r['total'] - rest:,.0f}, more than {COVERED_TOLERANCE:.1%} apart")
            continue
        if rest <= 0:
            raise SystemExit(f"china_totals: {r['name']}: its total {r['total']:,.0f} is not above its child rows' {r['total'] - rest:,.0f}, "
                             f"with townships left under it")
        factor[id(r)] = rest / base[id(r)]
        if not FACTOR_RANGE[0] <= factor[id(r)] <= FACTOR_RANGE[1]:
            raise SystemExit(f"china_totals: {r['name']}: factor {factor[id(r)]:.3f} on the townships no child row covers, "
                             f"outside {FACTOR_RANGE[0]}-{FACTOR_RANGE[1]} of their 2020 counts")
    out = {k: factor.get(id(r), 1.0) if (r := longest(k)) else 1.0 for k in county_pop}
    report = [(r, r["total"], sum(pop * out[k] for k, pop in county_pop.items() if k[:r["_level"]] in r["_codes"]))
              for r in parsed]
    return out, report


def read_rows(path):
    """The totals table's rows; refuses a missing file, a missing column or a short row."""
    import csv
    if not os.path.exists(path):
        raise SystemExit(f"no {path}: the newest year-end totals are entered there (notes/T-4044.md)")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        missing = [c for c in ("codes", "name", "year", "total") if c not in (rd.fieldnames or [])]
        if missing:
            raise SystemExit(f"china_totals: {path} has no column {', '.join(missing)}")
        rows = list(rd)
    for i, r in enumerate(rows, 2):
        if None in r or None in r.values():
            raise SystemExit(f"china_totals: line {i} ({r.get('name') or r.get('codes')!r}) has a different number of columns than the header")
    return rows


def _read_totals():
    import pyogrio
    rows = read_rows(TOTALS)
    df = pyogrio.read_dataframe(TOWNSHIPS, columns=["county", "pop"], read_geometry=False)
    return rows, df.groupby(df["county"].astype(str).str.strip())["pop"].sum().to_dict()


def newest_factors():
    """{county code: factor of its townships' 2020 counts}, read once per process; over the whole
    townships table, so a township an outline cuts scales like a whole one."""
    global _FACTORS
    if _FACTORS is None:
        _FACTORS = derive_factors(*_read_totals())[0]
    return _FACTORS


def raw(name):
    return os.path.join(b.RAW, "tier0", "china", name)


def write_townships(src):
    """TOWNSHIPS from helper1m's per-province GeoJSONs (code, name, name_cn, populations by year):
    the townships with a 2020 count, as one FlatGeobuf with a spatial index."""
    import glob
    import geopandas as gpd
    rows = []
    for p in sorted(glob.glob(os.path.join(src, "*.geojson"))):
        with open(p, encoding="utf-8") as f:
            for ft in json.load(f)["features"]:
                pr = ft["properties"]
                pop = (pr.get("populations") or {}).get("2020")
                if pop and ft.get("geometry"):
                    rows.append({"code": pr["code"], "name": pr.get("name"), "name_cn": pr.get("name_cn"),
                                 "county": pr.get("parent_code"), "pop": float(pop), "geometry": make_valid(shape(ft["geometry"]))})
    df = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    os.makedirs(os.path.dirname(TOWNSHIPS), exist_ok=True)
    tmp = TOWNSHIPS.replace(".fgb", ".part.fgb")
    df.to_file(tmp, driver="FlatGeobuf", engine="pyogrio")
    os.replace(tmp, TOWNSHIPS)
    print(f"{TOWNSHIPS}: {len(df):,} townships, {df['pop'].sum():,.0f} people", flush=True)


def townships(boundary):
    """[(code, polygon, people, share inside)] of the townships meeting the boundary, their 2020 counts
    scaled to the newest totals (newest_factors). A township the outline cuts has the share of its GHSL
    people inside (of its area where GHSL has none), so a coastal township whose outline reaches out to
    sea stays whole."""
    import pyogrio
    import osm_units
    if not os.path.exists(TOWNSHIPS):
        raise SystemExit(f"no {TOWNSHIPS}: python pipeline/china.py townships <helper1m/countries/china/adm4>")
    df = pyogrio.read_dataframe(TOWNSHIPS, bbox=tuple(boundary.bounds))
    shapely.prepare(boundary)
    g = df.geometry.values
    ok = shapely.intersects(boundary, g)
    factors = newest_factors()
    pops = df["pop"].values * np.array([factors.get(str(c).strip(), 1.0) for c in df["county"].values])
    g, codes, pops = g[ok], df["code"].values[ok], pops[ok]
    share = np.ones(len(g))
    cut = np.flatnonzero(~shapely.contains(boundary, g))
    if len(cut):
        part = [unite([p for p in shapely.get_parts(overlay(x, "intersection", boundary))
                           if p.geom_type in ("Polygon", "MultiPolygon")]) for x in g[cut]]
        some = np.array([not p.is_empty for p in part])
        ppl = osm_units._people_many([g[i] for i in cut[some]] + [p for p, s in zip(part, some) if s])
        whole, inside = np.array(ppl[:some.sum()]), np.array(ppl[some.sum():])
        by_area = shapely.area([part[k] for k in np.flatnonzero(some)]) / np.maximum(shapely.area(g[cut[some]]), 1e-12)
        share[cut] = 0.0
        share[cut[some]] = np.where(whole > 0, inside / np.maximum(whole, 1e-9), by_area)
    return list(zip(codes, g, pops, share))


def township_population(city, boundary, sig):
    """Population by township (2020 census scaled to the newest year-end totals) spread inside each by
    GHSL's residential volume (sig["res_v"]; a township with none, by the bounded GHSL); a township the
    outline cuts brings its share inside (townships), cells in no township keep the bounded GHSL's
    people at the townships' census-to-GHSL ratio. Tier 0's `population` hook."""
    if "res_v" not in sig:
        raise SystemExit("tier 0 signal cache from before T-1150 (no res_v): move it aside first "
                         "(notes/t1150/clear_signals.py)")
    ts = [t for t in townships(boundary) if t[3] > 0]
    units = [(t[0], t[1]) for t in ts]
    totals = {t[0]: t[2] * t[3] for t in ts}
    lat, lon, w = sig["lat"], sig["lon"], sig["pop_ghsl"]
    idx, _ = england.cell_units(lat, lon, units)
    lone = idx < 0
    rv = np.bincount(idx[~lone], weights=sig["res_v"][~lone], minlength=len(units))
    novol = lone.copy()
    novol[~lone] = rv[idx[~lone]] <= 0
    out = england.spread_totals(lat, lon, units, totals, np.where(novol, w, sig["res_v"]))
    ratio = sum(totals.values()) / max(float(w[~lone].sum()), 1.0)
    out[lone] = w[lone] * ratio
    print(f"  newest totals by township: {len(units):,} townships ({sum(t[3] < 1 for t in ts)} cut by the outline, "
          f"{sum(t[2] * (1 - t[3]) for t in ts):,.0f} people of theirs outside), "
          f"{sum(totals.values()):,.0f} people, census / GHSL {ratio:.3f}; {int(lone.sum()):,} cells in no township "
          f"with {out[lone].sum():,.0f}; {int((rv <= 0).sum())} townships without residential volume", flush=True)
    name = (f"{TOWNSHIPS_NAME}, spread inside each by GHSL GHS-BUILT-V E2020 residential volume (total less NRES); "
            f"outside them {tier0.ghsl_pop_name(sig)}")
    return out, name


def districts_file(city):
    """The districts (OSM admin_level 6, by name) clipped to land, as a GeoJSON with name and pinyin;
    its path. Read from the extract's .pbf once. A district whose relation GDAL cannot
    assemble (broken in OSM) is the union of its admin_level 8 units in SUBDISTRICTS, or, if it is
    the only one left, the province (admin_level 4) less every other district."""
    extract, wanted = b.CITIES[city]["extract"], DISTRICTS[city]
    out = raw(f"{city}_districts.geojson")
    if row_caches.holds_units(out, lambda p: p["name"], wanted):
        return out
    import pyogrio
    import routes
    import osm_water
    pbf = routes.download(extract)
    df = pyogrio.read_dataframe(pbf, layer="multipolygons", columns=["osm_id", "name", "admin_level", "boundary"],
                                where="boundary = 'administrative' AND admin_level IN ('4', '6', '8')")
    geoms, how = {}, {}
    for name in wanted:
        rows = df[(df.admin_level == "6") & (df["name"] == name)]
        if len(rows) == 1:
            geoms[name], how[name] = make_valid(rows.geometry.iloc[0]).buffer(0), f"OSM r{rows.osm_id.iloc[0]}"
        elif name in SUBDISTRICTS.get(city, {}):
            subs = SUBDISTRICTS[city][name]
            rows = df[(df.admin_level == "8") & df["name"].isin(subs)]
            if len(rows) != len(subs):
                raise SystemExit(f"{city}: {name}: {len(rows)} of {len(subs)} subdistricts found")
            geoms[name] = unite([make_valid(g).buffer(0) for g in rows.geometry]).buffer(0)
            how[name] = f"OSM, its {len(subs)} admin_level 8 units"
    left = [n for n in wanted if n not in geoms]
    if len(left) > 1:
        raise SystemExit(f"{city}: no OSM boundary for {left}")
    if left:
        prov = df[df.admin_level == "4"]
        if len(prov) != 1:
            raise SystemExit(f"{city}: {len(prov)} admin_level 4 boundaries in the extract")
        geoms[left[0]] = overlay(make_valid(prov.geometry.iloc[0]).buffer(0), "difference", unite(list(geoms.values())))
        how[left[0]] = "OSM, the province less the other districts"
    w, s, e, n = unite(list(geoms.values())).bounds
    sea = unite(osm_water.sea((w - 0.01, s - 0.01, e + 0.01, n + 0.01)))
    feats = []
    for name, pinyin in wanted.items():
        g = overlay(geoms[name], "difference", sea).buffer(0)
        if g.geom_type == "MultiPolygon":  # slivers left along the clipped shore
            g = shapely.MultiPolygon([p for p in g.geoms if p.area > 1e-6])
        feats.append({"type": "Feature", "properties": {"name": name, "pinyin": pinyin, "source": how[name]},
                      "geometry": mapping(g)})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".part", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False)
    os.replace(out + ".part", out)
    return out


def districts(city):
    with open(districts_file(city), encoding="utf-8") as f:
        return [(ft["properties"]["name"], shape(ft["geometry"])) for ft in json.load(f)["features"]]


def boundary_file(city):
    """The districts dissolved, for tier0's `boundary_file`; its path."""
    out = raw(f"{city}_outline.geojson")
    g = unite([d[1] for d in districts(city)]).buffer(0)
    with open(out + ".part", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"city": city},
                                                               "geometry": mapping(g)}]}, f)
    os.replace(out + ".part", out)
    return out


def census_jobs(city, boundary, sig, weight):
    """Persons employed in legal-person units by district (5th economic census, end of 2023), spread
    inside each district by the tier 0 proxy; tier0's `jobs` hook."""
    wanted, jobs = DISTRICTS[city], JOBS[city]
    ds = districts(city)
    out = england.spread_totals(sig["lat"], sig["lon"], ds, jobs, weight)
    idx, _ = england.cell_units(sig["lat"], sig["lon"], ds)
    w, J = float(weight.sum()), sum(jobs.values())
    for i, (name, _) in enumerate(ds):
        print(f"  economic census 2023 {wanted[name]}: proxy share {weight[idx == i].sum() / w:.1%}, census {jobs[name] / J:.1%}", flush=True)
    print(f"  economic census 2023 by district: {out.sum():,.0f} jobs", flush=True)
    return out, ("5th national economic census, persons employed in legal-person units at the end of 2023 by district "
                 "(Shanghai Statistics Bureau bulletin no. 1, table 1-5; individual businesses not included)")


def print_totals():
    """Each row against what its townships sum to after scaling (a row its children cover whole is
    checked by them), then the largest factors; refuses what derive_factors refuses."""
    factors, report = derive_factors(*_read_totals())
    for r, total, got in sorted(report, key=lambda x: x[0]["codes"]):
        print(f"  {r['codes']} {r['name']} {r['year']}: {total:,.0f}, townships sum {got:,.0f} ({got / total - 1:+.2%})")
    top = sorted(factors.items(), key=lambda kv: -abs(kv[1] - 1))[:20]
    print("largest factors: " + ", ".join(f"{k} {v:.3f}" for k, v in top))


def plan_hooks(row):
    """T-555: a planned mainland row's population by township (T-1150; zone rows too, T-1185). Shanghai's district tables
    (economic census jobs), its OSM district names and its survey's mean commute are Shanghai's
    alone; another city needs its own tables entered first."""
    if row.get("iso2") != "CN":
        return {}
    return {"population": lambda city, boundary, sig: township_population(city, boundary, sig)}


if __name__ == "__main__":
    if sys.argv[1] == "townships":
        write_townships(sys.argv[2])
        sys.exit()
    if sys.argv[1] == "totals":
        print_totals()
        sys.exit()
    city = sys.argv[1]
    ds = districts(city)
    g = unite([d[1] for d in ds])
    km2 = 111.32 * 110.57 * 0.855  # degrees squared to km2 near 31 N
    print(f"{city}: {len(ds)} districts, outline {g.geom_type}, "
          f"{len(getattr(g, 'geoms', [g]))} parts, about {g.area * km2:,.0f} km2, bounds {tuple(round(v, 3) for v in g.bounds)}")
    for d in ds:
        parts = list(getattr(d[1], "geoms", [d[1]]))
        print(f"  {DISTRICTS[city][d[0]]}: {len(parts)} parts, {sum(len(p.interiors) for p in parts)} holes, "
              f"about {d[1].area * km2:,.1f} km2")
