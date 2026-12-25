"""Published district shares of tier 0 jobs for whole-city rows (T-7689).

    python pipeline/district_jobs.py check hon sin
"""
import csv
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import shapely

import admin_totals
import build_city as b
import england
from geom import unite
import enrich_airports as air
import tier0

OUTLINES = {"HK": ("hk_districts.gpkg", "district"), "SG": ("sg_subzones.gpkg", "planning_area")}


def table(iso):
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["iso2"] == iso]
    counts = {r["unit"]: int(r["jobs"]) for r in rows}
    if not rows or len(counts) != len(rows):
        raise ValueError(f"{iso}: missing or duplicate district jobs rows")
    return counts, rows[0]["source"], rows[0]["url"]


def units(iso, counts):
    filename, field = OUTLINES[iso]
    path = Path(admin_totals.MAPS) / "religiondots/data/geo" / iso.lower() / filename
    areas = gpd.read_file(path, columns=[field]).to_crs(4326)
    names = {name.casefold(): name for name in counts}
    areas[field] = areas[field].str.casefold().map(names)
    other = "Other planning areas"
    if iso == "SG" and other in counts:
        areas[field] = areas[field].fillna(other)
    elif areas[field].isna().any():
        raise ValueError(f"{iso}: outline without a district jobs row")
    polygons = {name: unite(group.geometry.values) for name, group in areas.groupby(field)}
    missing = counts.keys() - polygons.keys()
    if missing:
        raise ValueError(f"{iso}: no outline for {sorted(missing)}")
    return [(name, polygons[name]) for name in counts]


def jobs(city, boundary, sig, weight):
    cfg = b.CITIES[city]
    iso = cfg["iso2"]
    counts, source, _ = table(iso)
    districts = units(iso, counts)
    rate, _, year = tier0.worldbank(iso)
    total = sig["pop"].sum() * rate
    scale = total / sum(counts.values())
    totals = {name: n * scale for name, n in counts.items()}
    out = england.spread_totals(sig["lat"], sig["lon"], districts, totals, weight)
    source += f", scaled to {rate:.3f} jobs per resident (World Bank {year})"
    airports = air.airports_in(boundary, city)
    before = weight / weight.sum()
    for name, polygon in districts:
        here = shapely.contains_xy(polygon, sig["lon"], sig["lat"])
        # Staff are real jobs drawn from this district alone, after scaling the unit weights.
        if any(polygon.covers(shapely.Point(a["lon"], a["lat"])) for a in airports):
            out[here], line = air.airport_staff(city, cfg, polygon, tier0.cells_of(sig, here), out[here])
            source += line
        print(f"  {city} {name:<25} {before[here].sum():6.2%} -> {out[here].sum() / total:6.2%}")
    return out, source


def plan_hooks(row):
    return {"jobs": jobs, "jobs_url": table(row["iso2"])[2]}


def check(ids):
    """Use live pack jobs as weights. A missing input cache must never start a download."""
    from unittest.mock import patch

    import h3
    import netget
    import read_pack

    for city in ids:
        header, a = read_pack.load_pack(city)
        if header["h3_res"] != 9:
            raise ValueError(f"{city}: expected a resolution 9 pack")
        boundary = unite(gpd.read_file(Path(b.PACKS) / f"{city}.boundary.geojson").geometry.values)
        lat, lon = np.array([h3.cell_to_latlng(h3.int_to_str(int(c))) for c in a["h3"]]).T
        sig = {"lat": lat, "lon": lon, "pop": a["pop"].astype(float), "h3": a["h3"]}
        before = a["jobs"].astype(float)
        missing = FileNotFoundError(f"{city}: check needs cached country and airport inputs")
        with patch.object(netget, "request", side_effect=missing), patch.object(air, "wikidata_rows", side_effect=missing):
            after, _ = jobs(city, boundary, sig, before)
        for label, values in (("now", before), ("after", after)):
            peak = np.bincount(a["zone"], weights=values).max()
            print(f"{city} {label}: {values.sum():,.0f} jobs, top cell {values.max():,.1f}, "
                  f"top 2 km zone {peak:,.0f} ({peak / values.sum():.2%})")


if __name__ == "__main__":
    if sys.argv[1:2] != ["check"] or len(sys.argv) < 3:
        sys.exit("usage: district_jobs.py check <ids>")
    check(sys.argv[2:])
