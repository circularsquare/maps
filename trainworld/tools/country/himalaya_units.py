"""Nepal's 2021 census by local level (palika) and Sri Lanka's 2024 census by DS division, on OCHA COD-AB polygons, for
admin_totals "NP" and "LK" (notes/T-3764-himalaya.md). Reads religiondots' downloads and joined tables, writes the
config's units file (code, name, pop) and checks it.

    python tools/country/himalaya_units.py NP|LK [admin_totals directory]

`line` writes the file of country_rules.LINES for India and Bhutan: Nepal and Bhutan as OSM's admin relations draw
them (levels 4 to 7), Bhutan joined with its shipped zone thp, since OSM's cache lacks about 1,100 km2 of it. Run it
again when either country's cached relations are read anew.

    python tools/country/himalaya_units.py line [--out FILE]
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import admin_totals
import shared_lock

RD = Path(admin_totals.MAPS) / "religiondots/data"


def nepal():
    n = pd.read_csv(RD / "normalized/np.csv", dtype=str)
    n = n[(n.source_category == "Total Population") & (n.geo_level == "local")]
    unit = pd.read_csv(RD / "geo/np/np_lookup.csv", dtype=str).set_index("geo_id").unit
    pop = pd.Series(n["count"].astype(int).to_numpy(), index=n.geo_id.map(unit))
    if pop.index.hasnans or not pop.index.is_unique:
        raise SystemExit("NP: census rows without a polygon code of their own")
    g = pyogrio.read_dataframe(f"/vsizip/{(RD / 'raw/np/npl_admin_boundaries.shp.zip').as_posix()}/npl_admin3.shp")
    g["pop"] = g.adm3_pcode.map(pop)
    g.loc[g.adm3_pcode.str[-3] == "5", "pop"] = 0  # the 22 park units: no census row
    return g.rename(columns={"adm3_pcode": "code", "adm3_name": "name"})


def lanka():
    # the census's own division ids, through religiondots' join: COD-AB's codes disagree with them for 13 divisions
    n = pd.read_csv(RD / "normalized/lk.csv", dtype=str)
    n = n[(n.source_category == "Total") & (n.geo_level == "gnd")]
    n = n.assign(pop=n["count"].astype(int), code=n.note.str.extract(r"dsd_id=(\d+)")[0],
                 name=n.note.str.extract(r"dsd=([^;]+)")[0].str.strip())
    g = pyogrio.read_dataframe(RD / "geo/lk/lk_gnd.gpkg")[["gnd", "geometry"]]
    g = g.merge(n[["geo_id", "pop", "code", "name"]], left_on="gnd", right_on="geo_id")
    g["geometry"] = shapely.make_valid(g.geometry.values)
    return gpd.GeoDataFrame([{"code": c, "name": p["name"].iloc[0], "pop": int(p["pop"].sum()),
                              "geometry": shapely.union_all(p.geometry.values)} for c, p in g.groupby("code")], crs=g.crs)


def line(out=None):
    import country_rules
    import osm_units
    import world_plan as wp
    ne = pyogrio.read_dataframe(f"zip://{wp.NE}!ne_10m_admin_0_countries.shp", columns=["ADM0_A3"])
    countries = {}
    for name, iso in (("nepal", "NPL"), ("bhutan", "BTN")):
        areas = osm_units.admin_areas(f"asia/{name}")
        areas["geometry"] = shapely.make_valid(areas.geometry.values)
        # the extract also holds its neighbours' relations along the border
        near = ne.geometry[ne.ADM0_A3 == iso].iloc[0].buffer(0.02)
        inside = shapely.contains(near, shapely.point_on_surface(areas.geometry.values))
        countries[iso] = shapely.union_all(areas.geometry[inside & areas.admin_level.isin(["4", "5", "6", "7"])].values)
    thp = json.loads((Path(osm_units.PACKS) / "thp.boundary.geojson").read_text(encoding="utf-8"))
    countries["BTN"] = shapely.union_all([countries["BTN"], shapely.union_all(
        [shapely.make_valid(shape(f["geometry"])) for f in thp["features"]])])
    out = Path(out or country_rules.LINES["IND"][0])
    features = [{"type": "Feature", "properties": {"iso": iso}, "geometry": mapping(g)}
                for iso, g in countries.items()]
    shared_lock.write_atomic(out, json.dumps({"type": "FeatureCollection", "features": features}))
    print(f"line: {shapely.get_num_coordinates(list(countries.values())).sum():,} points -> {out}", flush=True)


def main():
    if sys.argv[1] == "line":
        if sys.argv[2:] and (len(sys.argv) != 4 or sys.argv[2] != "--out"):
            raise SystemExit("usage: himalaya_units.py line [--out FILE]")
        line(*sys.argv[3:])
        return
    iso = sys.argv[1]
    if len(sys.argv) > 2:
        admin_totals.RAW = sys.argv[2]
    spec = admin_totals.CONFIGS[iso]["polygons"]
    g = {"NP": nepal, "LK": lanka}[iso]().to_crs(4326)
    g["geometry"] = shapely.make_valid(g.geometry.values)
    out = Path(admin_totals.RAW) / spec["file"]
    with shared_lock.staged(out, ".gpkg") as part:
        g[["code", "name", "pop", "geometry"]].to_file(part, layer=spec["layer"], driver="GPKG")
    print(f"{iso}: {len(g)} units, {int(g['pop'].sum()):,} people -> {out}", flush=True)
    admin_totals.main(["check", iso])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
