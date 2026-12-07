"""T-4656: a country's census or estimate figures by district from citypopulation.de's admin page, on OSM's admin
relations, for admin_totals (one CONFIGS entry per country here, one there). Generalises T-4647's Uzbekistan script.

The page lists every first-level unit and its districts, a district's code starting with its parent's (IQ2306
Al-Kadhimiyah in IQ23 Baghdad), or (`parent_by` "order") listed after it. OSM's relations at `parent_level` (default 4)
(or `files`, a parent and a unit polygon file) are joined to the page's parents by name (or the config's `parents`, for a page of one parent's districts), then each
parent's districts to the OSM relations of the given levels inside it, by name likeness plus area likeness (the page's
areas are mostly OSM's), greedily one to one; or, with `by_code`, to a polygon file's features of the same code. A unit
keeps its own polygon where the areas agree; the rest of a parent's units share its remainder.

    python tools/country/citypop_units.py IQ [--out <path.gpkg>]

Writes data/raw/admin_totals/<ISO2>/<iso2>_units.gpkg (layer units: code, name, pop), or --out, and keeps the page
beside it.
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
    # 2020 census (PSA, 2020-12-31) by zone. GHS-POP holds Doha's labour-camp zones at 0.33-0.53 of it (Al Thumama 91,
    # Leabaib 70, zone 56). OSM has neighbourhoods, not census zones: COD-AB's zones by zone number
    "QA": {"url": "https://www.citypopulation.de/en/qatar/admin/", "status": r"Zone \d+", "parent_status": r"Municipality",
           "col": "C 2020-12-31", "parent_by": "order",
           "by_code": {"file": "religiondots/data/geo/qa/qa_zones.gpkg", "layer": "qa_zones", "code": "zone"}},
    # 2024 census (HCP, 2024-09-01) by arrondissement, Casablanca only: GHS-POP holds Al Fida at 0.35 of it, Mers-Sultan
    # 0.47, Hay Hassani 0.54, the commune as a whole 1.00. OSM's names hold Latin, Tifinagh and Arabic
    "MA": {"url": "https://www.citypopulation.de/en/morocco/grandcasablancasettat/admin/141__casablanca/",
           "osm": ["africa_morocco.admin.fgb"], "levels": ["8", "10"], "status": r"Arrondissement|Urban Commune",
           "col": "C 2024-09-01", "parent_level": "5", "latin": True,
           "parents": [{"code": "141", "names": ["Casablanca"], "area": None}]},
    # 2010 census (NSO, 2010-09-01) by amphoe and khet, for shares within each province. GHS-POP holds Samut Sakhon's Ban
    # Phaeo at 2.6x its province's rate and Ayutthaya's Wang Noi at 0.37x (notes/T-4823.md). Thai names all begin with
    # changwat or amphoe, which makes any two alike: Latin names only
    "TH": {"url": "https://www.citypopulation.de/en/thailand/admin/", "osm": ["asia_thailand.admin.fgb"], "levels": ["6"],
           "status": r"District|City District", "parent_status": r"Province|Province-level City", "col": "C 2010-09-01",
           "latin": True},
    # 2022 census (NSC, 2022-03-25) by district and city. GHS-POP holds Ak-Suu at 0.37 of it and Tup at 2.1 (round
    # Karakol), Chuy Region at 0.70 and Bishkek at 1.14
    "KG": {"url": "https://www.citypopulation.de/en/kyrgyzstan/admin/", "osm": ["asia_kyrgyzstan.admin.fgb"], "levels": ["6"],
           "status": r"District|District-level City|City District|Settlement|Village|City", "parent_status": r"Region|City",
           "col": "C 2022-03-25", "latin": True},
    # 2019 census (GSO, 2019-04-01) by district. GHS-POP holds Can Tho at 1.6 of it (Thoi Lai 2.2, O Mon 2.0) and Phu Tho
    # at 0.70. OSM's extract has the 2025 communes only, so geoBoundaries' pre-2025 districts; district codes don't
    # start with their province's
    "VN": {"url": "https://www.citypopulation.de/en/vietnam/admin/", "levels": ["6"],
           "files": [("worldplan/geoboundaries/VNM_ADM1.geojson", "shapeName"), ("worldplan/geoboundaries/VNM_ADM2.geojson", "shapeName")],
           "status": r"District|District-level City|District-level Town|Urban District", "parent_status": r"Province|Municipality",
           "col": "C 2019-04-01", "parent_by": "order"},
    # 2025 census (INEI, 2025-08-04) by district, on religiondots' COD-AB districts by ubigeo (notes/T-2714.md: Callao
    # district 0.46 of it, Iquitos's Belen 0.18, Trujillo's El Porvenir 1.9). The districts are on one page per region
    "PE": {"url": [f"https://www.citypopulation.de/en/peru/{s}/admin/" for s in (
               "amazonas", "ancash", "apurimac", "arequipa", "ayacucho", "cajamarca", "callao", "cusco", "huancavelica",
               "huanuco", "ica", "junin", "lalibertad", "lambayeque", "lima", "loreto", "madrededios", "moquegua", "pasco",
               "piura", "puno", "sanmartin", "tacna", "tumbes", "ucayali")],
           "status": r"District", "parent_status": r"Province|Region-level Province", "col": "C 2025-08-04",
           "by_code": {"file": "religiondots/data/geo/pe/pe_distritos.gpkg", "layer": "distritos", "code": "ubigeo"}},
    # 2025 census (KOSTAT, 2025-11-01) by si, gun and gu: GHS-POP holds Sejong at 0.23 of it, Jeju-si and Busan's
    # Gangseo-gu at 0.49. OSM's coastal relations run out to sea, so their areas are taken on land; Incheon's Jung-gu,
    # Dong-gu and Seo-gu (redrawn in 2026) share their rest
    "KR": {"url": "https://www.citypopulation.de/en/southkorea/admin/", "osm": ["asia_south-korea.admin.fgb"],
           "levels": ["6"], "status": r"County|City|City District",
           "parent_status": r"Province|Metropolitan City|Special Autonomous Province|Special Autonomous City",
           "col": "C 2025-11-01", "latin": True, "land": True},
    # CAPMAS's 2023-07-01 estimates by kism and markaz on COD-AB EGY's, whose pcodes are not CAPMAS's codes (EG1307 is
    # COD-AB's Al-Salhiyya, CAPMAS's Bilbays), so matched by Arabic name inside each governorate: GHS-POP holds Giza's
    # Sheikh Zayed at 0.30 of it and Cairo's Shorouk at 0.44, Dokki at 2.7
    "EG": {"url": "https://www.citypopulation.de/en/egypt/admin/", "status": r"Markaz|Kism.*|New City|Police-administrated Area|Area",
           "parent_status": r"Governorate", "col": "E 2023-07-01", "arabic": True,
           "by_code": {"file": "trainworld/data/raw/admin_totals/EG/egy_admin_boundaries.gdb.zip", "layer": "egy_admin2",
                       "names": ["adm2_name1"], "parent": "adm1_pcode", "parents": r"^EG(\d\d)$"}},
    # 2022 census (GASTAT, 2022-05-10) by governorate: GHS-POP holds Tubarjal at 0.46 of it and Hail region at 0.77.
    # OSM's Ad-Dir'iyah and Rimah take in Riyadh's northern and eastern districts (Hittin, Al-Malqa, Al-Qadisiyah), which
    # the census counts in Riyadh, so the three share their rest
    "SA": {"url": "https://www.citypopulation.de/en/saudiarabia/admin/", "osm": ["asia_gcc-states.admin.fgb"],
           "levels": ["6"], "status": r"Governorate", "parent_status": r"Region", "col": "C 2022-05-10", "latin": True,
           "rest": ["0101", "0102", "0116"]},
}

MAPS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(RAW))))  # data is a junction in agent trees
FRENCH = r"arrondissements?|prefecture|province|pachalik|commune|cercle|caidat|de|du|des|d|la|le|les|l"
# kism, markaz, city, police, department; alef forms, ta marbuta and alef maqsura written as their plain letters
ARABIC_WORDS = r"قسم|مركز|مدينه|شرطه|اداره"
ARABIC_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})


def plain(s, fold=None):
    """A name folded for likeness. fold "latin": Latin letters only (OSM's Moroccan names carry Tifinagh and Arabic beside
    the French), French admin words dropped; "arabic": Arabic's admin words dropped and its letter variants made one
    (Egypt's "قسم أول الاسماعيلية" against "قسم ثان الاسماعيلية": with the shared word kept, area decided the pair)"""
    s = unicodedata.normalize("NFKD", (s or "").lower().replace("đ", "d"))  # Vietnamese đ has no decomposition
    s = "".join(c for c in s if not unicodedata.combining(c))
    if fold == "latin":
        s = re.sub(r"[^a-z0-9'’\s-]", " ", s)
        s = re.sub(rf"\b({FRENCH})\b", " ", s)
    if fold == "arabic":
        s = s.translate(ARABIC_LETTERS)
        s = re.sub(rf"(?<!\w)({ARABIC_WORDS})(?!\w)", " ", s)
    s = re.sub(r"\b(district|qadha|qada|county|city|gun|gu|si|metropolitan|province|governorate|special|self-governing|autonomous|of|al|el|ar|as|ad|az|an)\b", " ", s)
    return re.sub(r"[\W_]+", "", s)


def on_land(geoms):
    """Each polygon less the sea of OSM's coastline within its box: coastal relations that run out to sea (Korea's gu
    and gun) are otherwise far larger than the page's land area, so no unit there keeps its polygon"""
    import shapely
    sys.path.insert(0, os.path.join(TW, "pipeline"))
    import osm_water
    out = []
    for g in geoms:
        sea = [s for s in osm_water.sea(g.bounds) if not s.is_empty]
        out.append(shapely.make_valid(g.difference(shapely.union_all(sea))) if sea else g)
    return out


def polygon_frame(cfg):
    """name, name_en, admin_level, geometry: OSM's admin relations in the config's extracts, or (`files`) a parent and a
    unit polygon file under data/raw with their name fields, as levels parent_level and levels[0]"""
    import geopandas as gpd
    import pandas as pd
    import pyogrio
    if "files" not in cfg:
        osm = pd.concat([pyogrio.read_dataframe(os.path.join(RAW, "osm", f)) for f in cfg["osm"]], ignore_index=True)
        osm["admin_level"] = osm["admin_level"].astype(str)
        if cfg.get("land"):
            used = osm.admin_level.isin([cfg.get("parent_level", "4"), *cfg["levels"]]).to_numpy()
            osm = osm[used].reset_index(drop=True)
            osm["geometry"] = on_land(osm.geometry.to_numpy())
        return osm
    parts = []
    for level, (f, field) in zip((cfg.get("parent_level", "4"), cfg["levels"][0]), cfg["files"]):
        df = pyogrio.read_dataframe(os.path.join(RAW, f)).to_crs(4326)
        parts.append(gpd.GeoDataFrame({"name": df[field].str.strip(), "admin_level": level}, geometry=df.geometry.values, crs=4326))
    return pd.concat(parts, ignore_index=True)


def page_rows(cfg, path):
    """The page's rows; a config's list of urls (Peru's districts are on one page per region) is kept as one file"""
    if not os.path.exists(path):
        urls = cfg["url"] if isinstance(cfg["url"], list) else [cfg["url"]]
        parts = [subprocess.run(["curl", "-sS", "-L", "--fail", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", u],
                                capture_output=True, check=True).stdout for u in urls]
        with open(path + ".part", "wb") as f:
            f.write(b"\n".join(parts))
        os.replace(path + ".part", path)
    text = open(path, encoding="utf-8", errors="replace").read()
    rows, seen = [], set()
    for t in [d for d in text.split("</html>") if "AdministrativeArea" in d]:  # each page by its own columns
        heads = re.findall(r'<th class="rpop"[^>]*data-colhead="([^"]+)"', t)
        col = heads.index(cfg["col"])
        for tr in re.findall(r'<tr [^>]*AdministrativeArea.*?</tr>', t, flags=re.S):
            m = re.search(r'<td class="rname" id="i([^"]+)"([^>]*)>', tr)
            if not m or m.group(1) in seen:
                continue
            seen.add(m.group(1))
            wiki = re.search(r'data-wiki="([^"]*)"', m.group(2))
            area = re.search(r'data-area="([\d.]+)"', m.group(2))
            pops = re.findall(r'<td class="rpop[^"]*">([\d,]*|\.\.\.)</td>', tr)
            p = pops[col] if col < len(pops) else ""
            rows.append({"code": m.group(1), "status": re.search(r'class="rstatus">(.*?)<', tr).group(1),
                         "names": [H.unescape(x) for x in re.findall(r'<span itemprop="name">(.*?)</span>', tr)] + ([H.unescape(wiki.group(1))] if wiki else []),
                         "area": float(area.group(1)) if area else None, "pop": int(p.replace(",", "")) if p and p != "..." else None})
    return rows


def match(units, cand, names, km2, fold=None, area_weight=0.5):
    """Greedy one-to-one: (unit index, candidate index, name likeness) by name likeness plus area likeness (at
    area_weight: a polygon file's own names, as by_code's, weigh it lightly, so that Egypt's Ismailia 1 takes its own
    polygon and not Ismailia 2's of the same size)."""
    pairs = []
    for k, r in enumerate(units):
        rp = [plain(x, fold) for x in r["names"] if x]
        for i in cand:
            sim = max((difflib.SequenceMatcher(None, a, b).ratio() for a in names[i] for b in rp if a and b), default=0)
            if sim < 0.6:
                continue
            off = abs(math.log(max(km2[i], 1e-3) / r["area"])) if r["area"] else 1.0
            pairs.append((sim + area_weight * max(0.0, 1 - off / math.log(2)), sim, off, k, i))
    pairs.sort(reverse=True)
    uk, ui, out = set(), set(), []
    for s, sim, off, k, i in pairs:
        if k in uk or i in ui or (off > math.log(1.6) and sim < 0.95):
            continue
        uk.add(k)
        ui.add(i)
        out.append((k, i, sim))
    return out


def code_key(c):
    return str(int(c)) if str(c).strip().isdigit() else str(c).strip()


def main(iso2, dst=None):
    import geopandas as gpd
    import pyogrio
    import shapely
    from pyproj import Geod
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = CONFIGS[iso2]
    fold = "latin" if cfg.get("latin") else "arabic" if cfg.get("arabic") else None
    d = os.path.join(RAW, "admin_totals", iso2)
    os.makedirs(d, exist_ok=True)
    rows = page_rows(cfg, os.path.join(d, f"citypopulation_{iso2.lower()}_admin.html"))
    parents = cfg.get("parents") or [r for r in rows if re.fullmatch(cfg["parent_status"], r["status"])]
    if cfg.get("parent_by") != "order":  # a parent row under another (Osh city's 21000 under 21) is that one's unit
        parents = [p for p in parents if not any(p["code"].startswith(q["code"]) and q is not p for q in parents)]
    units = [r for r in rows if re.fullmatch(cfg["status"], r["status"]) and r not in parents]
    pcode = {p["code"] for p in parents}
    cur = None
    for r in rows:
        if r["code"] in pcode:
            cur = r["code"]
        if r in units:
            r["parent"] = cur if cfg.get("parent_by") == "order" else \
                next((c for c in sorted(pcode, key=len, reverse=True) if r["code"].startswith(c) and c != r["code"]), None)
    for p in parents:  # each parent's figure against its units' sum (a parent the config names has the sum)
        s = sum(r["pop"] or 0 for r in units if r["parent"] == p["code"])
        if p.get("pop") is None:
            p["pop"] = s
        if p["pop"] and abs(s - p["pop"]) > 0.005 * p["pop"]:
            print(f"  {p['code']} {p['names'][0]}: page {p['pop']:,}, its units {s:,}")
    geod = Geod(ellps="WGS84")
    out = []
    if cfg.get("by_code"):  # a polygon file of the page's own units: a parent's polygon is its units' union
        bc = cfg["by_code"]
        pf = pyogrio.read_dataframe(os.path.join(MAPS, bc["file"]), layer=bc["layer"]).to_crs(4326)
        if bc.get("names"):  # no shared code: matched by name inside each parent, the file's parent field mapped to the page's
            # parent code by a dict, or by a regex whose one group is the code (COD-AB's "EG13" for the page's "13")
            pm = bc["parents"]
            home = (pf[bc["parent"]].map(pm) if isinstance(pm, dict) else pf[bc["parent"]].str.extract(pm, expand=False)).to_numpy()
            fnames = [[plain(r[f], fold) for f in bc["names"] if isinstance(r[f], str) and r[f]] for _, r in pf.iterrows()]
            fkm2 = [abs(geod.geometry_area_perimeter(g)[0]) / 1e6 for g in pf.geometry]
            geo = {}
            for p in parents:
                mine = [r for r in units if r["parent"] == p["code"]]
                for k, i, _ in match(mine, [i for i in range(len(pf)) if home[i] == p["code"]], fnames, fkm2, fold, 0.1):
                    geo[code_key(mine[k]["code"])] = shapely.make_valid(pf.geometry[i])
        else:
            geo = {code_key(c): shapely.make_valid(g) for c, g in zip(pf[bc["code"]], pf.geometry)}
        pgeo = {}
        for r in units:
            g = geo.get(code_key(r["code"]))
            if g is None:
                print(f"  no polygon of code {r['code']} ({r['names'][0]}, {r['pop']})")
                continue
            pgeo.setdefault(r["parent"], []).append(g)
            km = abs(geod.geometry_area_perimeter(g)[0]) / 1e6
            clean = r["pop"] is not None and (not r["area"] or abs(math.log(max(km, 1e-3) / r["area"])) < math.log(1.15)) \
                and r["code"] not in cfg.get("rest", ())
            if r["pop"] is not None and not clean:
                print(f"  {r['code']} {r['names'][0]}: page {r['area']} km2, polygon {km:.1f} km2")
            out.append({"code": r["code"], "parent": r["parent"], "name": r["names"][0], "pop": r["pop"], "geometry": g, "clean": clean})
        ppoly = {pc: shapely.union_all(gs) for pc, gs in pgeo.items()}
    else:
        osm = polygon_frame(cfg)
        km2 = [abs(geod.geometry_area_perimeter(g)[0]) / 1e6 for g in osm.geometry]
        names = [[plain(x, fold) for x in (a, b) if isinstance(x, str) and x] for a, b in zip(osm["name"], osm.get("name_en", osm["name"]))]
        top = [i for i in range(len(osm)) if osm.admin_level[i] == cfg.get("parent_level", "4")]
        ppoly = {parents[k]["code"]: osm.geometry[i] for k, i, _ in match(parents, top, names, km2, fold)}
        kids = [i for i in range(len(osm)) if osm.admin_level[i] in cfg["levels"]]
        rep = [osm.geometry[i].representative_point() for i in range(len(osm))]
        nest = "files" not in cfg  # geoBoundaries' Vietnam ADM1 and ADM2 don't nest (Hiep Hoa's point lies in ADM1 Hanoi)
        if nest:
            home = {i: next((pc for pc, pg in ppoly.items() if pg.contains(rep[i])), None) for i in kids}
        else:  # the parent polygon overlapping most of the unit's
            pcs = list(ppoly)
            ptree = shapely.STRtree([ppoly[pc] for pc in pcs])
            home = {i: max((pcs[t] for t in ptree.query(osm.geometry[i], predicate="intersects")),
                           key=lambda pc: shapely.intersection(ppoly[pc], osm.geometry[i]).area, default=None) for i in kids}
        taken, got = set(), {}

        def add(r, i, sim):
            taken.add(i)
            got.setdefault(r["parent"], []).append(osm.geometry[i])
            if sim < 0.8 or (r["area"] and abs(km2[i] / r["area"] - 1) > 0.15):
                print(f"  joined {r['code']} {r['names'][0]} ({r['area']} km2) to {osm['name'][i]} / {osm.get('name_en', osm['name'])[i]} ({km2[i]:.1f} km2), names {sim:.2f}")
            clean = bool(r["area"]) and abs(math.log(km2[i] / r["area"])) < math.log(1.15) and r["code"] not in cfg.get("rest", ())
            out.append({"code": r["code"], "parent": r["parent"], "name": r["names"][0], "pop": r["pop"], "geometry": osm.geometry[i], "clean": clean})

        for p in parents:
            pc = p["code"]
            mine = [r for r in units if r["parent"] == pc]
            # a parent with no polygon of its own (OSM's Kyrgyz extract has no Talas Region) takes the units lying in
            # no matched parent, and their union as its polygon
            cand = [i for i in kids if home[i] == (pc if pc in ppoly else None) and i not in taken]
            for k, i, sim in match(mine, cand, names, km2, fold):
                add(mine[k], i, sim)
            if pc not in ppoly and got.get(pc):
                ppoly[pc] = shapely.make_valid(shapely.union_all(got[pc]))
        if not nest:  # a unit left unjoined takes a polygon left over anywhere by its name; a parent is its units' union
            done = {u["code"] for u in out}
            left = [r for r in units if r["code"] not in done]
            for k, i, sim in match(left, [i for i in kids if i not in taken], names, km2, fold):
                if sim >= 0.9:
                    add(left[k], i, sim)
            ppoly = {pc: shapely.make_valid(shapely.union_all(gs)) for pc, gs in got.items()}
    for p in parents:
        if p["code"] not in ppoly:
            print(f"  parent with no polygon: {p['code']} {p['names'][0]}")
    # a unit kept on its own polygon only where OSM's area is the page's (within 15%): lines redrawn since (a district
    # split off, Sama al-Kadhimiya from Kadhimiya in Iraq's 2024 census) leave the joined polygon holding more or less
    # than its figure. Every other unit of the parent goes into its remainder: the parent's polygon less its kept units,
    # with the rest of its people, spread there by GHSL
    # a kept unit loses any other joined unit's polygon lying inside it (OSM's Kadamjay district holds the town of
    # Kyzyl-Kyya), which then falls to that unit or to the remainder
    for u in out:
        inner = [v["geometry"] for v in out if u["clean"] and v is not u and v.get("parent") == u.get("parent")
                 and u["geometry"].contains(v["geometry"].representative_point())]
        if inner:
            u["geometry"] = shapely.make_valid(u["geometry"].difference(shapely.union_all(inner)))
    keep = [u for u in out if u["clean"]]
    ktree = shapely.STRtree([u["geometry"] for u in keep])
    for pc, pg in ppoly.items():
        rs = [r for r in units if r["parent"] == pc and r["code"] not in {u["code"] for u in keep}]
        if not rs:
            continue
        mine = [u["geometry"] for u in keep if u.get("parent") == pc]
        # and a neighbour's kept unit it overlaps (OSM's Krabi province takes in sea over Trang's Kantang district)
        mine += [keep[j]["geometry"] for j in ktree.query(pg) if keep[j].get("parent") != pc
                 and shapely.intersection(keep[j]["geometry"], pg).area > 0.01 * keep[j]["geometry"].area]
        g = pg.difference(shapely.union_all(mine)) if mine else pg
        g = shapely.make_valid(g)
        pop = sum(r["pop"] or 0 for r in rs)
        km = abs(geod.geometry_area_perimeter(g)[0]) / 1e6 if not g.is_empty else 0.0
        print(f"  {pc} rest, {km:,.0f} km2, {pop:,} people: {', '.join(r['names'][0] for r in rs)}")
        if km < 1:  # Dohuk's Akra, Shaikhan and Bardarash lie in OSM's Ninawa: their people stay out (GHSL's there)
            print(f"  {pc}: its kept units cover its polygon; {pop:,} people left out")
            continue
        if pop == 0:  # units the page gives no figure (Doha's zones 19, 60, 62): their cells keep GHSL's people
            print(f"  {pc}: its rest has no figure; left to GHSL")
            continue
        keep.append({"code": pc + "-rest", "parent": pc, "name": "rest of " + pc, "pop": pop, "geometry": g, "clean": True})
    for r in units:
        if r["parent"] not in ppoly:
            print(f"  no polygon: {r['code']} {r['names'][0]} ({r['pop']}): its people stay GHSL's")
    out = [{k: v for k, v in u.items() if k not in ("clean", "parent")} for u in keep]
    gdf = gpd.GeoDataFrame(out, geometry="geometry", crs=4326)
    ov = gdf.geometry.to_numpy()
    a, b = shapely.STRtree(ov).query(ov, predicate="intersects")
    for x, y in zip(a, b):
        if x < y and shapely.intersection(ov[x], ov[y]).area / min(ov[x].area, ov[y].area) > 0.01:
            print(f"  overlap: {gdf.code[x]} and {gdf.code[y]}")
    dst = dst or os.path.join(d, f"{iso2.lower()}_units.gpkg")
    tmp = dst + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    gdf.to_file(tmp, layer="units", driver="GPKG")
    os.replace(tmp, dst)
    total = sum(p["pop"] or 0 for p in parents)
    print(f"{len(out)} of {len(units)} units joined, {int(gdf['pop'].sum()):,} of the parents' {total:,} people -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None)
