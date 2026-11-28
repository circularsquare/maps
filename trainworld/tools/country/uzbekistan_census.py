"""T-4647: Uzbekistan's population by district and city for admin_totals "UZ", from citypopulation.de's admin page,
which lists every region, district (tuman) and region-subordinate city with the statistics agency's estimates for
2015, 2020, 2023 and 2025-01-01 under SOATO-based codes (UZ26283 Sergeli). GHS-POP misplaces whole cities' people onto
the districts round them (Tashkent's Sergeli 4.8x its figure, the old centre 0.2-0.3x; Nukus city 0.04x and Nukus
district 7.8x; notes/T-4647.md). The newest column is taken.

No polygon file carries those codes, and geoBoundaries ADM2 predates the districts made since 2020 (Yangihayot) and draws
the cities as specks (Navoi city 13 km2 of 53, Nukus 18 of 216), so the polygons are OSM's admin_level 5 and 6 relations
from the Geofabrik extract (data/raw/osm/asia_uzbekistan.admin.fgb, which osm_units writes), joined to the page within
each region by kind (tumani, shahri) and name, area breaking ties (the page's areas are OSM's where the lines agree).

    python tools/country/uzbekistan_census.py

Writes data/raw/admin_totals/UZ/uz_units.gpkg (layer units: code, name, pop) and keeps the page beside it.
"""
import difflib
import math
import os
import re
import subprocess
import sys
import unicodedata

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.path.join(TW, "data", "raw", "admin_totals", "UZ")
URL = "https://www.citypopulation.de/en/uzbekistan/admin/"
PAGE = os.path.join(DIR, "citypopulation_uzb_admin.html")
OSM = os.path.join(TW, "data", "raw", "osm", "asia_uzbekistan.admin.fgb")
OUT = os.path.join(DIR, "uz_units.gpkg")
GB = os.path.join(TW, "data", "raw", "worldplan", "geoboundaries", "UZB_ADM2.geojson")
# OSM units that the page has no row for, and why: their people stay GHSL's
NO_ROW = {"Yangi Toshkent Tumani": "made in 2024 from Tashkent region's land round the New Tashkent site; the page's "
                                   "region districts keep their old areas"}


def plain(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if c.isascii())
    s = re.sub(r"\b(tumani|shahri|rayon\w*|qalas\w*|hakimiyat\w*)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


def page_rows():
    os.makedirs(DIR, exist_ok=True)
    if not os.path.exists(PAGE):
        subprocess.run(["curl", "-sS", "-L", "--fail", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "-o", PAGE, URL],
                       check=True)
    html = open(PAGE, encoding="utf-8", errors="replace").read()
    rows = []
    for tr in re.findall(r'<tr [^>]*AdministrativeArea.*?</tr>', html, flags=re.S):
        m = re.search(r'id="i(UZ\d+)"', tr)
        if not m:
            continue
        pops = re.findall(r'<td class="rpop[^"]*">([\d,]+|\.\.\.)</td>', tr)
        status = re.search(r'class="rstatus">(.*?)<', tr).group(1)
        rows.append({"code": m.group(1), "name": re.search(r'<span itemprop="name">(.*?)</span>', tr).group(1),
                     "en": re.findall(r'<span itemprop="name">(.*?)</span>', tr)[-1].replace("&#39;", "'"),
                     "status": status, "area": float(re.search(r'data-area="([\d.]+)"', tr).group(1)),
                     "pop": int(pops[-1].replace(",", "")) if pops and pops[-1] != "..." else None})
    return rows


# OSM's admin_level 4 regions by name: the page's region codes. The extract has no level-4 relation for Fergana or
# Karakalpakstan: their units are the ones in no region, east of FERGANA_LON or west of KARAKALPAK_LON
REGIONS = {"Andijon Viloyati": "UZ03", "Buxoro Viloyati": "UZ06", "Jizzax Viloyati": "UZ08", "Qashqadaryo Viloyati": "UZ10",
           "Navoiy Viloyati": "UZ12", "Namangan Viloyati": "UZ14", "Samarqand Viloyati": "UZ18",
           "Surxondaryo Viloyati": "UZ22", "Sirdaryo Viloyati": "UZ24", "Toshkent": "UZ26", "Toshkent Viloyati": "UZ27",
           "Xorazm Viloyati": "UZ33"}
FERGANA_LON, KARAKALPAK_LON = 70.0, 62.5


def cyrillic(s):
    return any(0x400 <= ord(c) <= 0x4FF for c in s or "")  # Tajikistan's units the extract reaches into


def score(osm_name, osm_km2, row):
    """Name likeness (0-1), and that plus up to 0.5 for areas alike (the page's areas are OSM's where the lines agree)."""
    sim = difflib.SequenceMatcher(None, plain(osm_name), plain(row["name"])).ratio()
    off = abs(math.log(max(osm_km2, 1e-3) / row["area"]))
    return sim, sim + 0.5 * max(0.0, 1.0 - off / math.log(2.0))


def main():
    import geopandas as gpd
    import pyogrio
    import shapely
    from pyproj import Geod
    sys.stdout.reconfigure(encoding="utf-8")
    rows = page_rows()
    regions = {r["code"]: r for r in rows if len(r["code"]) == 4}
    units = [r for r in rows if len(r["code"]) == 7]
    bad = [r["code"] for r in units if r["pop"] is None]
    if bad:
        raise SystemExit(f"units with no newest figure: {bad}")
    for c, reg in regions.items():  # each region's figure against its units' sum
        s = sum(r["pop"] for r in units if r["code"].startswith(c))
        if abs(s - reg["pop"]) > 0.005 * reg["pop"]:
            raise SystemExit(f"{c} {reg['name']}: page {reg['pop']:,}, its units {s:,}")
    adm = pyogrio.read_dataframe(OSM)
    l4 = adm[adm.admin_level == "4"]
    l4 = [(REGIONS[n], g) for n, g in zip(l4["name"], l4.geometry) if n in REGIONS]
    osm = adm[adm.admin_level.isin(["5", "6"]) & ~adm["name"].map(cyrillic)].reset_index(drop=True)
    geod = Geod(ellps="WGS84")
    km2 = [abs(geod.geometry_area_perimeter(g)[0]) / 1e6 for g in osm.geometry]
    city = osm["name"].str.contains(r"\bshahri\b|\bqalas", case=False).tolist()
    reg = []
    for g in osm.geometry:
        p = g.representative_point()
        r = next((c for c, h in l4 if h.contains(p)), None)
        reg.append(r or ("UZ30" if p.x > FERGANA_LON else "UZ35" if p.x < KARAKALPAK_LON else None))
    pairs = []
    for i in range(len(osm)):
        for k, r in enumerate(units):
            if r["code"][:4] == reg[i] and (r["status"] == "City") == city[i]:
                sim, s = score(osm["name"][i], km2[i], r)
                pairs.append((s, sim, i, k))
    pairs.sort(reverse=True)
    used_i, used_k, out = set(), set(), []
    for s, sim, i, k in pairs:
        if i in used_i or k in used_k or sim < 0.5:
            continue
        used_i.add(i)
        used_k.add(k)
        r = units[k]
        if sim < 0.8 or abs(km2[i] / r["area"] - 1) > 0.15:
            print(f"  joined {r['code']} {r['name']} ({r['area']:g} km2) to {osm['name'][i]} ({km2[i]:.1f} km2), names {sim:.2f}")
        out.append({"code": r["code"], "name": r["name"], "pop": r["pop"], "geometry": osm.geometry[i]})
    # a level-5 city (Namangan) holds level-6 city districts made since (Yangi Namangan, Davlatobod): theirs
    inner = {i for i in range(len(osm)) if i not in used_i and any(
        osm.admin_level[j] == "5" and osm.geometry[j].contains(osm.geometry[i].representative_point()) for j in used_i)}
    # a city with no polygon of its own lies inside a district's (Termiz, Urganch, Xiva, Jizzax): it joins that
    # unit, found by geoBoundaries' speck for the city
    gb = gpd.read_file(GB)
    for k, r in enumerate(units):
        if k in used_k:
            continue
        en = r["en"] + " city"
        speck = gb[gb.shapeName == en]
        host = None
        if r["status"] == "City" and len(speck) == 1:
            p = speck.geometry.iloc[0].representative_point()
            host = next((u for u in out if u["code"][:4] == r["code"][:4] and u["geometry"].contains(p)), None)
        if host is None:
            print(f"  no polygon: {r['code']} {r['name']} ({r['status']}, {r['area']:g} km2, {r['pop']:,}): its people stay GHSL's")
            continue
        print(f"  {r['code']} {r['name']} city ({r['pop']:,}) joins {host['code']} {host['name']}, whose OSM polygon holds it")
        host["name"] += f" with {r['name']} city"
        host["pop"] += r["pop"]
        used_k.add(k)
    used_i |= inner
    for i in range(len(osm)):
        if i not in used_i:
            n = osm["name"][i]
            print(f"  OSM unit with no row: {n} ({km2[i]:.1f} km2, {reg[i]}){': ' + NO_ROW[n] if n in NO_ROW else ''}")
    gdf = gpd.GeoDataFrame(out, geometry="geometry", crs=4326)
    ov = gdf.geometry.to_numpy()
    a, b = shapely.STRtree(ov).query(ov, predicate="intersects")
    for x, y in zip(a, b):
        if x < y:
            f = shapely.intersection(ov[x], ov[y]).area / min(ov[x].area, ov[y].area)
            if f > 0.01:
                print(f"  overlap: {gdf.code[x]} and {gdf.code[y]}, {f:.0%} of the smaller")
    tmp = OUT + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    gdf.to_file(tmp, layer="units", driver="GPKG")
    os.replace(tmp, OUT)
    total = sum(r["pop"] for r in regions.values())
    print(f"{len(out)} of {len(units)} units joined, {gdf['pop'].sum():,} of the regions' {total:,} people -> {OUT}")

if __name__ == "__main__":
    main()
