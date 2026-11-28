"""T-4656: a country's census or estimate figures by district from citypopulation.de's admin page, on OSM's admin
relations, for admin_totals (one CONFIGS entry per country here, one there). Generalises T-4647's Uzbekistan script.

The page lists every first-level unit and its districts under codes whose first PARENT_LEN characters are the parent's
(IQ2306 Al-Kadhimiyah in IQ23 Baghdad). OSM's level-4 relations are joined to the page's parents by name, then each
parent's districts to the OSM relations of the given levels inside it, by name likeness plus area likeness (the page's
areas are mostly OSM's), greedily one to one. A unit keeps its own polygon where the areas agree; the rest of a parent's
units share its remainder.

    python tools/country/citypop_units.py IQ

Writes data/raw/admin_totals/<ISO2>/<iso2>_units.gpkg (layer units: code, name, pop) and keeps the page beside it.
"""
import difflib
import html as H
import math
import os
import re
import subprocess
import sys
import unicodedata

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(TW, "data", "raw")

CONFIGS = {
    # 2024 census (COSIT, 2024-11-25) by qadha. GHS-POP holds Baghdad's Sadr City I and II at 0.42-0.49 of it and
    # Al-Hindiyah at 0.19 (notes/T-4656.md)
    "IQ": {"url": "https://www.citypopulation.de/en/iraq/admin/", "osm": ["asia_iraq.admin.fgb"], "levels": ["6"],
           "status": r"District", "parent_status": r"Governorate", "col": "C 2024-11-25"},
}


def plain(s):
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\b(district|qadha|qada|county|city|gun|gu|si|metropolitan|province|governorate|special|self-governing|autonomous|of|al|el|ar|as|ad|az|an)\b", " ", s)
    return re.sub(r"[\W_]+", "", s)


def page_rows(cfg, path):
    if not os.path.exists(path):
        subprocess.run(["curl", "-sS", "-L", "--fail", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "-o", path, cfg["url"]],
                       check=True)
    t = open(path, encoding="utf-8", errors="replace").read()
    heads = re.findall(r'<th class="rpop"[^>]*data-colhead="([^"]+)"', t)
    col = heads.index(cfg["col"])
    rows = []
    for tr in re.findall(r'<tr [^>]*AdministrativeArea.*?</tr>', t, flags=re.S):
        m = re.search(r'<td class="rname" id="i([^"]+)"([^>]*)>', tr)
        if not m:
            continue
        wiki = re.search(r'data-wiki="([^"]*)"', m.group(2))
        area = re.search(r'data-area="([\d.]+)"', m.group(2))
        pops = re.findall(r'<td class="rpop[^"]*">([\d,]*|\.\.\.)</td>', tr)
        p = pops[col] if col < len(pops) else ""
        rows.append({"code": m.group(1), "status": re.search(r'class="rstatus">(.*?)<', tr).group(1),
                     "names": [H.unescape(x) for x in re.findall(r'<span itemprop="name">(.*?)</span>', tr)] + ([H.unescape(wiki.group(1))] if wiki else []),
                     "area": float(area.group(1)) if area else None, "pop": int(p.replace(",", "")) if p and p != "..." else None})
    return rows


def match(units, cand, names, km2):
    """Greedy one-to-one: (unit index, candidate index, name likeness) by name likeness plus area likeness."""
    pairs = []
    for k, r in enumerate(units):
        rp = [plain(x) for x in r["names"] if x]
        for i in cand:
            sim = max((difflib.SequenceMatcher(None, a, b).ratio() for a in names[i] for b in rp if a and b), default=0)
            if sim < 0.6:
                continue
            off = abs(math.log(max(km2[i], 1e-3) / r["area"])) if r["area"] else 1.0
            pairs.append((sim + 0.5 * max(0.0, 1 - off / math.log(2)), sim, off, k, i))
    pairs.sort(reverse=True)
    uk, ui, out = set(), set(), []
    for s, sim, off, k, i in pairs:
        if k in uk or i in ui or (off > math.log(1.6) and sim < 0.95):
            continue
        uk.add(k)
        ui.add(i)
        out.append((k, i, sim))
    return out


def main(iso2):
    import geopandas as gpd
    import pandas as pd
    import pyogrio
    import shapely
    from pyproj import Geod
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = CONFIGS[iso2]
    d = os.path.join(RAW, "admin_totals", iso2)
    os.makedirs(d, exist_ok=True)
    rows = page_rows(cfg, os.path.join(d, f"citypopulation_{iso2.lower()}_admin.html"))
    parents = [r for r in rows if re.fullmatch(cfg["parent_status"], r["status"])]
    units = [r for r in rows if re.fullmatch(cfg["status"], r["status"])]
    pcode = {p["code"] for p in parents}
    for r in units:
        r["parent"] = next((c for c in sorted(pcode, key=len, reverse=True) if r["code"].startswith(c) and c != r["code"]), None)
    for p in parents:  # each parent's figure against its units' sum
        s = sum(r["pop"] or 0 for r in units if r["parent"] == p["code"])
        if p["pop"] and abs(s - p["pop"]) > 0.005 * p["pop"]:
            print(f"  {p['code']} {p['names'][0]}: page {p['pop']:,}, its units {s:,}")
    osm = pd.concat([pyogrio.read_dataframe(os.path.join(RAW, "osm", f)) for f in cfg["osm"]], ignore_index=True)
    osm["admin_level"] = osm["admin_level"].astype(str)
    geod = Geod(ellps="WGS84")
    km2 = [abs(geod.geometry_area_perimeter(g)[0]) / 1e6 for g in osm.geometry]
    names = [[plain(x) for x in (a, b) if isinstance(x, str) and x] for a, b in zip(osm["name"], osm.get("name_en", osm["name"]))]
    l4 = [i for i in range(len(osm)) if osm.admin_level[i] == "4"]
    pj = {parents[k]["code"]: i for k, i, _ in match(parents, l4, names, km2)}
    for p in parents:
        if p["code"] not in pj:
            print(f"  parent with no OSM relation: {p['code']} {p['names'][0]}")
    kids = [i for i in range(len(osm)) if osm.admin_level[i] in cfg["levels"]]
    rep = [osm.geometry[i].representative_point() for i in range(len(osm))]
    out, done = [], set()
    for pc, pi in pj.items():
        mine = [r for r in units if r["parent"] == pc]
        cand = [i for i in kids if osm.geometry[pi].contains(rep[i])]
        for k, i, sim in match(mine, cand, names, km2):
            r = mine[k]
            if sim < 0.8 or (r["area"] and abs(km2[i] / r["area"] - 1) > 0.15):
                print(f"  joined {r['code']} {r['names'][0]} ({r['area']} km2) to {osm['name'][i]} / {osm.get('name_en', osm['name'])[i]} ({km2[i]:.1f} km2), names {sim:.2f}")
            clean = bool(r["area"]) and abs(math.log(km2[i] / r["area"])) < math.log(1.15)
            out.append({"code": r["code"], "name": r["names"][0], "pop": r["pop"], "geometry": osm.geometry[i], "clean": clean})
            done.add(r["code"])
    # a unit kept on its own polygon only where OSM's area is the page's (within 15%): lines redrawn since (a district
    # split off, Sama al-Kadhimiya from Kadhimiya in Iraq's 2024 census) leave the joined polygon holding more or less
    # than its figure. Every other unit of the parent goes into its remainder: the parent's polygon less its kept units,
    # with the rest of its people, spread there by GHSL
    keep = [u for u in out if u["clean"]]
    for pc, pi in pj.items():
        rs = [r for r in units if r["parent"] == pc and r["code"] not in {u["code"] for u in keep}]
        if not rs:
            continue
        mine = [u["geometry"] for u in keep if u["code"].startswith(pc)]
        g = osm.geometry[pi].difference(shapely.union_all(mine)) if mine else osm.geometry[pi]
        g = shapely.make_valid(g)
        pop = sum(r["pop"] or 0 for r in rs)
        km = abs(geod.geometry_area_perimeter(g)[0]) / 1e6 if not g.is_empty else 0.0
        print(f"  {pc} rest, {km:,.0f} km2, {pop:,} people: {', '.join(r['names'][0] for r in rs)}")
        if km < 1:  # Dohuk's Akra, Shaikhan and Bardarash lie in OSM's Ninawa: their people stay out (GHSL's there)
            print(f"  {pc}: its kept units cover its polygon; {pop:,} people left out")
            continue
        keep.append({"code": pc + "-rest", "name": "rest of " + pc, "pop": pop, "geometry": g, "clean": True})
    for r in units:
        if r["parent"] not in pj:
            print(f"  no polygon: {r['code']} {r['names'][0]} ({r['pop']}): its people stay GHSL's")
    out = [{k: v for k, v in u.items() if k != "clean"} for u in keep]
    gdf = gpd.GeoDataFrame(out, geometry="geometry", crs=4326)
    ov = gdf.geometry.to_numpy()
    a, b = shapely.STRtree(ov).query(ov, predicate="intersects")
    for x, y in zip(a, b):
        if x < y and shapely.intersection(ov[x], ov[y]).area / min(ov[x].area, ov[y].area) > 0.01:
            print(f"  overlap: {gdf.code[x]} and {gdf.code[y]}")
    dst = os.path.join(d, f"{iso2.lower()}_units.gpkg")
    tmp = dst + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    gdf.to_file(tmp, layer="units", driver="GPKG")
    os.replace(tmp, dst)
    total = sum(p["pop"] or 0 for p in parents)
    print(f"{len(out)} of {len(units)} units joined, {int(gdf['pop'].sum()):,} of the parents' {total:,} people -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
