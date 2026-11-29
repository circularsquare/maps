"""T-2297: Russia's 2021 census population by municipal unit for admin_totals "RU".

Rosstat's 2021 census (VPN-2020, counted October-November 2021) by settlement, as Tochno.st compiled it with OKTMO
codes and coordinates for every settlement (data_allsettlements, CC BY 4.0, tochno.st/datasets/allsettlements; the
copy languagedots downloaded is read in place). No open polygon file carries OKTMO codes (geoBoundaries ADM2 has none
and predates the 2019-2025 mergers of districts into municipal okrugs), so the units are OSM's municipal relations
(admin_level 6: municipal districts and okrugs, urban okrugs) from the Geofabrik extracts (data/raw/osm/russia_*.admin.fgb,
which osm_units writes), and each unit's total is the census people of the settlements whose point lies in it: no
name join, and a unit's lines may be newer than the count. Each region's settlements sum to its census total (checked).

The three federal cities have no settlement point per district: Moscow's twelve okrugs and St Petersburg's eighteen
districts take the census rows of their administrative divisions, joined to OSM's admin_level 5 relations by name;
Sevastopol is one unit. A settlement in no unit goes to the nearest within NEAR_KM; a unit that holds no settlement
(a neighbour's district the extract carries) is left out, so its cells keep GHSL's people.

    python tools/country/russia_census.py [--out <path.gpkg>]

Writes data/raw/admin_totals/RU/ru_units.gpkg (layer units: code (OSM relation id), name, pop, oktmo (the OKTMO
municipal unit holding most of its people), oktmo_share (that unit's share of its people)).
"""
import os
import re
import sys

import numpy as np

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(TW, "data", "raw")
MAPS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(RAW))))  # data is a junction in agent trees
SETTLEMENTS = ["trainworld/data/raw/admin_totals/RU/data_allsettlements_anon_156_v20260925.parquet",
               "languagedots/data/raw/ru/tochno/data_allsettlements_anon_156_v20260925.parquet"]
OUT = os.path.join(RAW, "admin_totals", "RU", "ru_units.gpkg")
NEAR_KM = 5.0
UKRAINIAN = r"[іїєґІЇЄҐ]|ський\b"
FEDERAL = {"Москва", "Санкт-Петербург", "Севастополь"}
# Moscow's okrug rows ("Муниципальные образования Восточного округа") to OSM's level-5 names
MOSCOW = {"Восточного": "Восточный", "Западного": "Западный", "Зеленоградского": "Зеленоградский",
          "Северного": "Северный", "Северо-Восточного": "Северо-Восточный", "Северо-Западного": "Северо-Западный",
          "Центрального": "Центральный", "Юго-Восточного": "Юго-Восточный", "Юго-Западного": "Юго-Западный",
          "Южного": "Южный", "Новомосковского": "Новомосковский", "Троицкого": "Троицкий"}


def settlements_path():
    for p in SETTLEMENTS:
        if os.path.exists(os.path.join(MAPS, p)):
            return os.path.join(MAPS, p)
    raise SystemExit(f"no settlements table; download it from https://tochno.st/datasets/allsettlements into {SETTLEMENTS[0]}")


def main(dst=None):
    import geopandas as gpd
    import pandas as pd
    import pyogrio
    import shapely
    from pyproj import Geod
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.read_parquet(settlements_path(), columns=["object_level", "object_name", "oktmo", "region", "mun_upper",
                                                    "population", "latitude", "longitude"])
    nat = int(t.population[t.object_level == "Страна"].iat[0])
    reg = t[t.object_level.isin(["Регион", "Город федерального значения"])].set_index("region").population
    pts = t[(t.object_level == "Населенный пункт") & ~t.region.isin(FEDERAL)].reset_index(drop=True)
    pts["mo"] = pts.oktmo.str[:5]  # region and municipal unit: the OKTMO upper-level unit
    by = pts.groupby("region").population.sum()
    off = {r: (int(by.get(r, 0)), int(p)) for r, p in reg.items() if r not in FEDERAL and abs(by.get(r, 0) - p) > 0.001 * p}
    print(f"{len(pts):,} settlements, {pts.population.sum():,} people outside the federal cities; regions whose "
          f"settlements are off their total by over 0.1%: {off or 'none'}")
    assert reg.sum() == nat, (reg.sum(), nat)

    files = sorted(f for f in os.listdir(os.path.join(RAW, "osm")) if f.startswith("russia_") and f.endswith(".admin.fgb"))
    osm = pd.concat([pyogrio.read_dataframe(os.path.join(RAW, "osm", f)) for f in files], ignore_index=True)
    osm["admin_level"] = osm.admin_level.astype(str)
    osm = osm[osm.osm_id.notna()].drop_duplicates("osm_id").reset_index(drop=True)
    osm["geometry"] = shapely.make_valid(osm.geometry.to_numpy())
    geod = Geod(ellps="WGS84")

    def km2(g):
        return abs(geod.geometry_area_perimeter(g)[0]) / 1e6

    fed = {n: osm[(osm.admin_level == "4") & (osm.name == n)] for n in FEDERAL}
    fed_geom = {n: d.geometry.iloc[int(np.argmax([km2(g) for g in d.geometry]))] for n, d in fed.items()}
    units = []
    # federal cities: census rows of their divisions on OSM's level-5 relations, Sevastopol whole
    divs = t[(t.object_level == "Административный район")]
    l5 = osm[osm.admin_level == "5"]
    for city in ("Москва", "Санкт-Петербург"):
        shapely.prepare(fed_geom[city])
        mine = l5[[fed_geom[city].contains(g.representative_point()) for g in l5.geometry]]
        names = dict(zip(mine.name, zip(mine.osm_id, mine.geometry, mine.name_en)))
        rows = divs[divs.region == city]
        for _, r in rows.iterrows():
            n = r.object_name
            if city == "Москва":
                n = MOSCOW[re.fullmatch(r"Муниципальные образования (\S+) округа", n).group(1)] + " административный округ"
            osm_id, g, en = names.pop(n)
            units.append({"code": str(osm_id), "name": en or n, "pop": int(r.population), "oktmo": r.oktmo, "oktmo_share": 1.0,
                          "geometry": g})
        assert not names and rows.population.sum() == reg[city], (city, list(names), rows.population.sum())
    sev = fed["Севастополь"]
    units.append({"code": str(sev.osm_id.iloc[0]), "name": "Sevastopol", "pop": int(reg["Севастополь"]), "oktmo": "67000000",
                  "oktmo_share": 1.0, "geometry": fed_geom["Севастополь"]})

    # every other region: settlement points into OSM's level-6 relations outside the federal cities
    l6 = osm[osm.admin_level == "6"].reset_index(drop=True)
    fg = shapely.union_all(list(fed_geom.values()))
    shapely.prepare(fg)
    # the Crimean extract carries Ukraine's relations beside Russia's (the 2020 raions, Bakhchysarai drawn twice); the
    # census counted Russia's units, so Ukraine's are left out
    ukr = l6.name.fillna("").str.contains(UKRAINIAN)
    print(f"{int(ukr.sum())} level-6 units named in Ukrainian left out: {', '.join(l6.name[ukr])}")
    l6 = l6[np.array([not fg.contains(g.representative_point()) for g in l6.geometry]) & ~ukr.to_numpy()].reset_index(drop=True)
    geoms = l6.geometry.to_numpy()
    area = np.array([km2(g) for g in geoms])
    p = shapely.points(pts.longitude.to_numpy(), pts.latitude.to_numpy())
    pi, gi = shapely.STRtree(geoms).query(p, predicate="within")
    best = np.full(len(pts), -1)
    order = np.argsort(-area[gi])  # smallest containing unit last, so it wins: an urban okrug inside its district
    best[pi[order]] = gi[order]
    multi = np.bincount(pi, minlength=len(pts)) > 1
    print(f"{int(multi.sum()):,} settlements ({int(pts.population[multi].sum()):,} people) in more than one unit: the smallest taken")
    lost = np.flatnonzero(best < 0)
    if len(lost):
        near_i, near_g = shapely.STRtree(geoms).query_nearest(p[lost], max_distance=NEAR_KM / 111.0, return_distance=False)
        best[lost[near_i]] = near_g
        still = lost[best[lost] < 0]
        print(f"{len(lost):,} settlements in no unit ({int(pts.population.iloc[lost].sum()):,} people); "
              f"{len(lost) - len(still):,} to the nearest within {NEAR_KM:g} km; left out {len(still):,} "
              f"({int(pts.population.iloc[still].sum()):,} people), the biggest: "
              + ", ".join(f"{pts.object_name.iat[i]} ({pts.region.iat[i]}, {pts.population.iat[i]:,})"
                          for i in still[np.argsort(-pts.population.to_numpy()[still])][:8]))
    pts["unit"] = best
    held = pts[pts.unit >= 0]
    for k, d in held.groupby("unit"):
        mo = d.groupby("mo").population.sum().sort_values()
        tot = int(d.population.sum())
        units.append({"code": str(l6.osm_id.iat[k]), "name": l6.name_en.iat[k] or l6.name.iat[k], "pop": tot,
                      "oktmo": mo.index[-1] + "000", "oktmo_share": float(mo.iloc[-1] / tot) if tot else 0.0,
                      "geometry": geoms[k]})
    empty = sorted(set(range(len(l6))) - set(held.unit))
    print(f"{len(empty)} level-6 units with no settlement left out: " + ", ".join(f"{l6.name.iat[k]} ({area[k]:,.0f} km2)" for k in empty[:15]))

    # admin_totals scales each unit's cells once, so no two units may overlap: a unit drawn twice (Bakhchysarai's old
    # and new relation) folds into the one holding more people; a lesser overlap only stops the run
    ov = [u["geometry"] for u in units]
    a, b = shapely.STRtree(ov).query(ov, predicate="intersects")
    gone, bad = set(), []
    for x, y in zip(a, b):
        if x < y and x not in gone and y not in gone:
            s = shapely.intersection(ov[x], ov[y]).area / min(ov[x].area, ov[y].area)
            if s > 0.5:
                keep, drop = (x, y) if units[x]["pop"] >= units[y]["pop"] else (y, x)
                print(f"  {units[drop]['code']} {units[drop]['name']} ({units[drop]['pop']:,}) is {s:.0%} inside "
                      f"{units[keep]['code']} {units[keep]['name']} ({units[keep]['pop']:,}): folded in")
                units[keep]["pop"] += units[drop]["pop"]
                gone.add(drop)
            elif s > 0.01:
                bad.append(f"{units[x]['code']} {units[x]['name']} and {units[y]['code']} {units[y]['name']} ({s:.0%})")
    if bad:
        raise SystemExit("overlapping units: " + "; ".join(bad))
    gdf = gpd.GeoDataFrame([u for i, u in enumerate(units) if i not in gone], geometry="geometry", crs=4326)
    weak = gdf[gdf.oktmo_share < 0.9]
    for _, w in weak.sort_values("pop").tail(12).iterrows():
        print(f"  {w.code} {w['name']}: {w['pop']:,}, {w.oktmo_share:.0%} from OKTMO {w.oktmo}")
    print(f"{len(weak)} units whose people come from more than one OKTMO unit by over 10% (lines redrawn since, or a "
          f"point off its unit): {int(weak['pop'].sum()):,} people")
    dst = dst or OUT
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    gdf.to_file(tmp, layer="units", driver="GPKG")
    os.replace(tmp, dst)
    print(f"{len(gdf):,} units, {int(gdf['pop'].sum()):,} of the census's {nat:,} people -> {dst}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None)
