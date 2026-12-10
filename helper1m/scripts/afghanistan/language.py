"""Language for Afghanistan's provinces, districts and level-3 units -> countries/afghanistan/composition.json.

Two sources, both read-only references (README "Language pies"):

  * Province shares: maps/languagedots' Afghanistan figure (READ-ONLY here; its record is
    sources/af.md section 0), UNICEF MICS6 2022-23, HC1B "language of the household head", read
    as every household member's, weighted, per province (urban and rural apart where both
    strata are big enough; summed here), plus cited speaker estimates for languages MICS does
    not list (Pamiri languages, Kyrgyz, Parachi, Gawar-Bati, Brahui).
  * District pattern: UNEP/GRID's MapX layer "Dominant language spoken in settlements"
    (view MX-1FE2M-Q9X2N-B697U): 45,017 village points, each with its majority language and a
    population, compiled from the village lists of USAID's MISTI surveys and CSO/AIMS (c.
    2012-15). Fetched once through MapX's public vector tiles into data/afghanistan/raw/.

Method. Each province's MICS shares go on NSIA's 1405 (2026) province total. Speaker-estimate
languages are pinned to the districts they are documented in (PINNED). The rest is spread over
the province's districts by iterative proportional fitting: the seed for district d and
language l is (1 - MIX) x the population share of l's majority villages in d plus MIX x the
province's MICS share of l, and the fit holds every district at NSIA's 1405 total and every
province at its MICS shares. MIX gives each language a small presence everywhere, since the
village layer counts a whole village under its majority language. Districts with no village
point take their province's shares. Hazaragi villages count as Dari, as MICS does.

Level 3: a district's own unit (code-00) copies its pie; Kabul district's 15 nahia parts each
get Kabul district's pie on their own population, since nothing finer exists.

    C:\\Python39\\python.exe helper1m\\scripts\\afghanistan\\language.py [--fetch]
"""
import argparse
import csv
import gzip
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import language_common as lc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SETTLED_1404 = 34_935_197     # NSIA 1404 settled population, languagedots' countries/af.py
YEAR = "2026"                 # helper1m's NSIA 1405 column
MIX = 0.15                    # share of the province mix in every district's seed
CAP = 0.90                    # pinned languages fill at most this share of a district

RAW = lc.HELPER / "data" / "afghanistan" / "raw"
MAPX_CSV = RAW / "mapx_settlement_language.csv"
MAPX_VIEW = "MX-1FE2M-Q9X2N-B697U"
MAPX_TILE = "https://api.mapx.org/get/tile/{x}/{y}/{z}.mvt?idView=" + MAPX_VIEW + \
            "&attributes=population&attributes=gid"
MAPX_ROWS = 45_017
ZOOM = 7
BBOX = (60.4, 29.3, 75.0, 38.6)   # lon/lat around Afghanistan

IR = "indoeuropean.iranian"
DARI, PASHTO = f"{IR}.dari", f"{IR}.pashto"
MAPX_NODE = {
    "Dari": DARI, "Hazaragi": DARI, "Pashto": PASHTO, "Uzbek": "turkic.uzbek",
    "Turkmen": "turkic.turkmen", "Pashai": "indoeuropean.indoaryan.dardic.pashai",
    "Nuristani": "indoeuropean.nuristani", "Balochi": f"{IR}.balochi", "Other": "other",
}

# Speaker-estimate languages (languagedots sources/af.md section 3b), by district: each list is
# filled in order, up to CAP of a district, then the next. Kyrgyz goes first, so that the
# Wakhi estimate (17,500, about all of Wakhan's 18,700) is what overflows into Eshkashem.
PINNED = {
    "turkic.kyrgyz": ["Wakhan"],
    f"{IR}.shughni": ["Shighnan"],
    f"{IR}.wakhi": ["Wakhan", "Eshkashem", "Zebak"],
    f"{IR}.ishkashimi": ["Eshkashem"],
    f"{IR}.sanglechi": ["Zebak"],
    f"{IR}.munji": ["Koran Wa Monjan"],
    f"{IR}.parachi": ["Nijrab"],
    "indoeuropean.indoaryan.dardic.gawarbati": ["Nari", "Dangam"],
    "dravidian.northern.brahui": ["Char Burjak", "Reg-i-Khan Nishin", "Garmser", "Reg", "Shorabak"],
}

SPELLING = {"Herat": "Hirat", "Helmand": "Hilmand", "Paktia": "Paktya", "Panjshir": "Panjsher",
            "Sar-e Pol": "Sar-e-Pul", "Jowzjan": "Jawzjan"}

BASIS = ("MICS 2022-23 province shares (household head's language), spread over districts by "
         "the villages' majority languages")
TITLES = {
    DARI: f"Dari, Hazaragi included (MICS does not separate it). {BASIS}",
    PASHTO: f"Pashto. {BASIS}",
    "dravidian.northern.brahui": "Brahui: a speaker estimate (Ethnologue, 200,000, held to what "
                                 "MICS's Balochi and 'other' answers allow), placed in the "
                                 "southern border districts",
    "other": "Languages too small for a colour of their own: MICS's 'other' answer and speaker "
             "estimates placed in their home districts",
}


def fold(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


# ---------------------------------------------------------------------------- MapX fetch

def tile_range(z):
    import math

    def tx(lon):
        return int((lon + 180) / 360 * 2 ** z)

    def ty(lat):
        r = math.radians(lat)
        return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** z)

    lon0, lat0, lon1, lat1 = BBOX
    return range(tx(lon0), tx(lon1) + 1), range(ty(lat1), ty(lat0) + 1)


def fetch_mapx():
    """MapX's public tiles of the view, decoded to points. Tiles are 4096 units a side, so at
    zoom 7 a point is placed to about 80 m."""
    import mapbox_vector_tile
    xs, ys = tile_range(ZOOM)
    n = 2 ** ZOOM
    rows = {}
    for x in xs:
        for y in ys:
            url = MAPX_TILE.format(x=x, y=y, z=ZOOM)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = r.read()
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    lc.log(f"tile {x}/{y}: {e}; retrying")
                    time.sleep(5)
            if data[:2] == b"\x1f\x8b":              # MapX serves tiles gzipped
                data = gzip.decompress(data)
            if not data:
                continue
            tile = mapbox_vector_tile.decode(data)
            for layer in tile.values():
                ext = layer.get("extent", 4096)
                for f in layer["features"]:
                    g = f["geometry"]
                    pts = [g["coordinates"]] if g["type"] == "Point" else g["coordinates"]
                    px, py = pts[0]
                    # mapbox_vector_tile puts y up (origin bottom-left) by default.
                    fx = (x + px / ext) / n
                    fy = (y + (ext - py) / ext) / n
                    lon = fx * 360 - 180
                    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * fy))))
                    p = f["properties"]
                    rows[p["gid"]] = (p["gid"], round(lon, 5), round(float(lat), 5),
                                      p.get("language_"), p.get("population") or 0)
            lc.log(f"tile {x}/{y}: {len(rows):,} points so far")
    if len(rows) != MAPX_ROWS:
        sys.exit(f"MapX: {len(rows):,} points, expected {MAPX_ROWS:,}")
    RAW.mkdir(parents=True, exist_ok=True)
    with MAPX_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gid", "lon", "lat", "language", "population"])
        w.writerows(sorted(rows.values()))
    lc.log(f"wrote {MAPX_CSV} ({len(rows):,} villages)")


# ---------------------------------------------------------------------------- inputs

def province_shares(comp):
    """{province code: {node: share}} from languagedots' af.csv (MICS + speaker estimates)."""
    af2022 = lc.ld_module("af2022")
    df = pd.read_csv(lc.LD_NORM / "af.csv", dtype={"geo_id": str})
    if df["geo_id"].nunique() != 34 or int(df["count"].sum()) != SETTLED_1404:
        sys.exit(f"af.csv: {df['geo_id'].nunique()} provinces, {df['count'].sum():,} people; "
                 f"expected 34 and {SETTLED_1404:,}")
    if set(df["source_id"]) - {"mics6_2022_hc1b", "af_speaker_estimates"}:
        sys.exit(f"af.csv is not the MICS build: sources {sorted(set(df['source_id']))}")
    names = df.drop_duplicates("geo_id").set_index("geo_id")["geo_name"]
    for code, name in names.items():
        ours = comp.feat[1].get(code, {}).get("name")
        if ours is None or fold(SPELLING.get(name, name)) != fold(ours):
            sys.exit(f"{code}: languagedots {name!r}, helper1m {ours!r}")
    lc.log("all 34 province codes agree with helper1m's COD-AB v03 names")
    out = {}
    for r in df.itertuples():
        node = af2022.resolve(r.source_category)
        d = out.setdefault(r.geo_id, {})
        d[node] = d.get(node, 0) + int(r.count)
    for code, d in out.items():
        t = sum(d.values())
        out[code] = {k: v / t for k, v in d.items()}
    return out


def village_pattern(comp):
    """{district code: {node: population}} from the MapX villages, by point in COD district."""
    import geopandas as gpd
    v = pd.read_csv(MAPX_CSV)
    if len(v) != MAPX_ROWS:
        sys.exit(f"{MAPX_CSV}: {len(v):,} rows, expected {MAPX_ROWS:,}")
    unknown = set(v["language"]) - set(MAPX_NODE)
    if unknown:
        sys.exit(f"MapX languages not mapped: {unknown}")
    pts = gpd.GeoDataFrame(v, geometry=gpd.points_from_xy(v["lon"], v["lat"]), crs=4326)
    adm2 = gpd.read_file(lc.HELPER / "countries" / "afghanistan" / "adm2.geojson")[["code", "geometry"]]
    j = gpd.sjoin(pts, adm2, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    miss = j["code"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(pts[miss.values].to_crs(32642), adm2.to_crs(32642),
                                 how="left", max_distance=10_000)
        near = near[~near.index.duplicated()]
        j.loc[near.index, "code"] = near["code"]
    lost = int(j["code"].isna().sum())
    lc.log(f"MapX: {len(j):,} villages, {int(miss.sum()):,} outside COD's lines "
           f"({int(miss.sum()) - lost:,} put in the nearest district within 10 km, {lost} dropped)")
    j = j.dropna(subset=["code"])
    pat = {}
    for code, g in j.groupby("code"):
        w = g["population"].clip(lower=0).astype(float)
        if w.sum() <= 0:                      # every village unpopulated: count villages
            w = pd.Series(1.0, index=g.index)
        d = {}
        for lang, ww in zip(g["language"], w):
            node = MAPX_NODE[lang]
            d[node] = d.get(node, 0.0) + ww
        pat[code] = d
    return pat


# ---------------------------------------------------------------------------- fit

def largest_remainder(values, total):
    values = np.asarray(values, dtype=float)
    if total <= 0 or values.sum() <= 0:
        return np.zeros(len(values), dtype=np.int64)
    exact = values / values.sum() * total
    base = np.floor(exact).astype(np.int64)
    left = int(total - base.sum())
    if left > 0:
        base[np.argsort(-(exact - base))[:left]] += 1
    return base


def fit_province(dists, pop, shares, pattern, names):
    """{district: {node: count}} for one province."""
    P = sum(pop[d] for d in dists)
    target = {k: s * P for k, s in shares.items()}
    by_name = {fold(names[d]): d for d in dists}
    pinned = {d: {} for d in dists}
    for node, places in PINNED.items():
        left = target.pop(node, 0.0)
        if left <= 0:
            continue
        here = [by_name[fold(p)] for p in places if fold(p) in by_name]
        if not here:
            sys.exit(f"{node}: none of {places} in this province")
        for d in here:
            room = CAP * pop[d] - sum(pinned[d].values())
            take = min(left, max(room, 0.0))
            pinned[d][node] = pinned[d].get(node, 0.0) + take
            left -= take
        if left > 0.5:
            sys.exit(f"{node}: {left:,.0f} people left over after {places}")

    langs = sorted(target)
    col = np.array([target[k] for k in langs])
    rows = np.array([pop[d] - sum(pinned[d].values()) for d in dists])
    prov = col / col.sum()
    seed = np.zeros((len(dists), len(langs)))
    for i, d in enumerate(dists):
        pat = pattern.get(d)
        if pat:
            v = np.array([pat.get(k, 0.0) for k in langs])
            if v.sum() > 0:
                seed[i] = (1 - MIX) * v / v.sum() + MIX * prov
                continue
        seed[i] = prov
    m = seed * rows[:, None] / np.maximum(seed.sum(1, keepdims=True), 1e-12)
    for _ in range(500):
        cs = m.sum(0)
        m *= np.where(cs > 0, col / np.maximum(cs, 1e-12), 0)
        rs = m.sum(1)
        m *= (rows / np.maximum(rs, 1e-12))[:, None]
        if np.abs(m.sum(0) - col).max() < 0.5:
            break
    out = {}
    for i, d in enumerate(dists):
        counts = largest_remainder(m[i], int(round(rows[i]))) if rows[i] > 0 else np.zeros(len(langs))
        o = {k: int(c) for k, c in zip(langs, counts) if c}
        pin = {k: int(round(v)) for k, v in pinned[d].items() if v >= 0.5}
        for k, v in pin.items():
            o[k] = o.get(k, 0) + v
        diff = pop[d] - sum(o.values())          # rounding of the pinned parts
        if diff:
            big = max(o, key=o.get)
            o[big] += diff
        out[d] = o
    return out


# ---------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="refetch the MapX village layer")
    args = ap.parse_args()
    if args.fetch or not MAPX_CSV.exists():
        fetch_mapx()

    comp = lc.Composition("afghanistan")
    shares = province_shares(comp)
    pattern = village_pattern(comp)

    d2 = comp.feat[2]
    pop2 = {c: int(p["populations"][YEAR]) for c, p in d2.items()}
    names = {c: p["name"] for c, p in d2.items()}
    by_prov = {}
    for c, p in d2.items():
        by_prov.setdefault(p["parent_code"], []).append(c)
    no_pattern = [c for c in d2 if c not in pattern]
    lc.log(f"{len(d2) - len(no_pattern)} of {len(d2)} districts have village points; "
           f"{len(no_pattern)} take their province's shares: "
           + ", ".join(f"{names[c]} ({pop2[c]:,})" for c in sorted(no_pattern)))

    district = {}
    for prov, dists in sorted(by_prov.items()):
        district.update(fit_province(sorted(dists), pop2, shares[prov], pattern, names))

    # Level 3: parts take their district's pie on their own population.
    d3 = comp.feat[3]
    kids = {}
    for c, p in d3.items():
        kids.setdefault(p["parent_code"], []).append(c)
    for dist, parts in kids.items():
        pie = district[dist]
        if len(parts) == 1:
            for k, v in pie.items():
                comp.add(3, parts[0], k, v)
            continue
        ppop = np.array([d3[c]["populations"][YEAR] for c in parts], dtype=float)
        for k, v in pie.items():
            for c, n in zip(parts, largest_remainder(ppop, v)):
                comp.add(3, c, k, int(n))
    missing = set(district) - set(kids)
    if missing:
        sys.exit(f"districts with no level-3 unit: {sorted(missing)[:10]}")

    # Report: each province against its MICS shares (should be exact up to rounding).
    worst = 0.0
    for prov, dists in by_prov.items():
        tot = {}
        for d in dists:
            for k, v in district[d].items():
                tot[k] = tot.get(k, 0) + v
        P = sum(tot.values())
        for k, s in shares[prov].items():
            worst = max(worst, abs(tot.get(k, 0) / P - s))
    lc.log(f"largest gap between a province's fitted share and MICS's: {worst * 100:.3f} points")

    comp.write(
        label="Language of household head",
        year="2022-23",
        titles=TITLES,
        pop_year=int(YEAR),
        source=(
            "Province shares: UNICEF MICS6 Afghanistan 2022-23, language of the household head "
            "(HC1B), as maps/languagedots tabulated it, plus cited speaker estimates for the "
            "Pamiri languages, Kyrgyz, Parachi, Gawar-Bati and Brahui; on NSIA's 1405 (2026) "
            "settled population. Districts: each province's shares spread by iterative "
            "proportional fitting over the majority languages of 45,017 villages (UNEP/GRID "
            "MapX layer 'Dominant language spoken in settlements', from the MISTI and CSO/AIMS "
            "village lists, c. 2012-15; no licence stated, used as a reference), with 15% of "
            "the province mix in every district. Hazaragi is counted as Dari. Kabul's nahia "
            "parts each take Kabul district's pie. Kuchi nomads (1.5 million) are not in it."),
    )


if __name__ == "__main__":
    main()
