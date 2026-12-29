"""T-142: medical visit destinations for a finished city pack, in place. `enrich_medical.py <city>`
(`--dry` prints the facilities without writing the pack).

Facilities are OpenStreetMap's (global): amenity=hospital|clinic|doctors|dentist, or the same as
healthcare=hospital|clinic|doctor|dentist, inside the pack's counties. Each gets a size in visits
a year, judgement scaled to national figures (notes/T-142.md):

    hospital  1,000 x beds   (T-387, the rule below)
    clinic    10,000         (a community health centre or urgent care site)
    doctors   4,000          (a practice)
    dentist   3,000

Hospital beds (T-387, the same everywhere; pooled numbers in `hospital_beds.json`, made by
`hospital_beds.py pool`): OSM `beds` where tagged; else k x the square root of the site's floor
(its buildings' footprint x levels, a pooled typical number of levels where a building has neither
levels nor height; or the site's area x a pooled floor per site square metre where that is more),
between 20 and 1,500; else, a hospital mapped as a point, the pooled median of tagged points.
The pack's hospitals are then scaled together to the World Bank's national beds per 1,000 people
(SH.MED.BEDS.ZS, the country's latest year) times the pack's population, and no site keeps more
than the cap (what it loses goes to the others in proportion). Allow one maximum-sized hospital
for care outside the pack. Spread visits for any further unallocated beds by population.
Only packs with neither facility sizes nor this spread use jobs as their draw.

A hospital mapped twice (a building or node inside a campus polygon) counts once, at the campus,
with the larger bed count; anything else mapped as a point inside a polygon of its own kind too.
The pack array `medical_visits` is these sizes per cell: relative draw, not a capacity. Trips
come from residents in the kernel (`everyday.rs`, kind 5: a flat rate per resident, destinations
by size and a 2 km distance decay). Patients and visitors; staff are already commuters.
"""
import json
import os
import re
import sys

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Point

import build_city as b
import packio
import enrich_airports as air
import overpass
import osm_elements

SIZE = {"clinic": 10000.0, "doctors": 4000.0, "dentist": 3000.0}
VISITS_PER_BED = 1000.0
BED_RANGE = (20.0, 1500.0)    # a floor-area estimate before the national scale
SNAP_M = 500.0
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hospital_beds.json")


def kind_of(tags):
    a = tags.get("amenity")
    if a in osm_elements.HEALTHCARE.values():
        return a
    return osm_elements.HEALTHCARE.get(tags.get("healthcare"))


def beds_of(tags):
    for k in ("beds", "capacity:beds", "healthcare:beds"):
        m = re.match(r"\s*(\d+)", tags.get(k, ""))
        if m and int(m.group(1)) > 0:
            return float(m.group(1))
    return None


def facilities(city, boundary=None, keep=None):
    """The pack's medical facilities, one record per place, hospitals with their building floor
    parts. `boundary` filters; without it, `keep` (OSM ids from an audit) does, from the caches."""
    kept, merged = facility_sites(city, boundary, keep)
    floor_area(city, [r for r in kept if r["kind"] == "hospital"])
    return kept, merged


def facility_sites(city, boundary, keep=None):
    if boundary is not None:
        shapely.prepare(boundary)  # T-425: an unprepared covers() is tens of ms on a long coastline
    rows = []
    for el in osm_elements.medical(city, boundary):
        tags = el.get("tags", {})
        kind = kind_of(tags)
        if not kind or tags.get("disused") == "yes" or "disused:amenity" in tags:
            continue
        poly = overpass.polygon(el) if el["type"] != "node" else None
        if el["type"] == "node":
            pt = Point(el["lon"], el["lat"])
        elif poly is not None:
            pt = poly.representative_point()
        else:
            continue
        osm = el["type"][0] + str(el["id"])
        if (boundary is not None and not boundary.covers(pt)) or (boundary is None and osm not in keep):
            continue
        rows.append(dict(osm=osm, kind=kind, name=tags.get("name", ""), lat=pt.y, lon=pt.x,
                         poly=poly, ha=overpass.area_m2(poly) / 1e4 if poly is not None else None, beds=beds_of(tags)))
    # one record per place: a point or smaller polygon inside a polygon of its own kind merges into it
    polys = sorted([r for r in rows if r["poly"] is not None], key=lambda r: -r["ha"])
    tree = STRtree([r["poly"] for r in polys])
    for r in rows:
        # biggest container first (polys are sorted by area, largest first)
        for i in sorted(tree.query(Point(r["lon"], r["lat"]), predicate="within")):
            big = polys[i]
            if big is r or big["kind"] != r["kind"] or (r["poly"] is not None and r["ha"] >= big["ha"]) or big.get("merged_into"):
                continue
            r["merged_into"] = big["osm"]
            if r["beds"] and (not big["beds"] or r["beds"] > big["beds"]):
                big["beds"] = r["beds"]
            break
    kept = [r for r in rows if not r.get("merged_into")]
    return kept, len(rows) - len(kept)


def levels_of(tags):
    """A building's levels from `building:levels`, else `height` / 3.5 m; None with neither."""
    m = re.match(r"\s*(\d+(\.\d+)?)", tags.get("building:levels", ""))
    if m and float(m.group(1)) > 0:
        return min(float(m.group(1)), 60.0)
    m = re.match(r"\s*(\d+(\.\d+)?)", tags.get("height", ""))
    if m and float(m.group(1)) > 0:
        return max(1.0, min(float(m.group(1)) / 3.5, 60.0))
    return None


def floor_area(city, hosp):
    """Each hospital site's OSM buildings inside its polygon (a hospital mapped as a building
    counts itself): r["floor_tagged_m2"] and r["footprint_tagged_m2"], floor (footprint x levels)
    and footprint of those with levels or height, and r["footprint_bare_m2"] of those with neither."""
    sites = [r for r in hosp if r["poly"] is not None]
    if not sites:
        return
    polygons = [r["poly"] for r in sites]
    tree = STRtree(polygons)
    seen = set()
    for el in osm_elements.hospital_buildings(city, polygons):
        key = (el["type"], el["id"])
        if key in seen:
            continue
        seen.add(key)
        poly = overpass.polygon(el)
        if poly is None:
            continue
        m2, lv = overpass.area_m2(poly), levels_of(el.get("tags", {}))
        for i in tree.query(poly.representative_point(), predicate="within"):
            s = sites[i]
            if lv is None:
                s["footprint_bare_m2"] = s.get("footprint_bare_m2", 0.0) + m2
            else:
                s["floor_tagged_m2"] = s.get("floor_tagged_m2", 0.0) + m2 * lv
                s["footprint_tagged_m2"] = s.get("footprint_tagged_m2", 0.0) + m2
            break


def floor_m2(r, levels):
    return r.get("floor_tagged_m2", 0.0) + levels * r.get("footprint_bare_m2", 0.0)


def load_table():
    with open(TABLE) as f:
        return json.load(f)


def country_of(city, header):
    """ISO alpha-2, the config's first: older tier 0 packs' headers lack `country`."""
    cfg = b.CITIES.get(city, {})
    if cfg.get("iso2"):
        return cfg["iso2"]
    if cfg.get("country") == "ca":
        return "CA"
    return header.get("country", "US")


def national_rate(table, country):
    """(beds per 1,000 people, year, where from): the country's World Bank figure, else the world's."""
    row = table["beds_per_1000"].get(country)
    if row:
        return row[1], row[0], country
    row = table["beds_per_1000"]["WLD"]
    return row[1], row[0], "world"


def size_m2(r, table):
    """The floor a hospital is judged by: its buildings' floor area, or its site's area times the
    pooled floor per site square metre where that is more (buildings are often mapped in part)."""
    return max(floor_m2(r, table["typical_levels"]), table["floor_per_site_m2"] * (r.get("ha") or 0.0) * 1e4)


def raw_beds(r, table):
    """A hospital's beds before the national scale, and where they came from."""
    if r.get("beds"):
        return r["beds"], "tag"
    s = size_m2(r, table)
    if s > 0:
        return float(np.clip(table["beds_per_sqrt_m2"] * s ** table["size_power"], *BED_RANGE)), "floor area"
    return table["median_beds_no_site"], "median"


def site_cap(total, table):
    return min(max(table["cap_share"] * total, table["cap_min_beds"]), table["cap_max_beds"])


def size_hospitals(hosp, pop, country, table):
    """Sets r["beds_used"] and r["beds_from"] on each hospital; returns the scale's figures."""
    rate, year, src = national_rate(table, country)
    target = rate * pop / 1000.0
    cap = site_cap(target, table)
    raw = np.array([raw_beds(r, table)[0] for r in hosp])
    raw_total = float(raw.sum())
    beds = raw * target / raw_total if raw_total > 0 else raw
    capped = np.zeros(len(beds), bool)
    for _ in range(50):
        over = (beds > cap) & ~capped
        if not over.any():
            break
        capped |= over
        beds[capped] = cap
        free = beds[~capped].sum()
        if free <= 0:
            break
        beds[~capped] *= (target - cap * capped.sum()) / free
    for r, x, b0 in zip(hosp, beds, raw):
        r["size_m2"] = size_m2(r, table)
        r["beds_raw"], r["beds_from"] = raw_beds(r, table)
        r["beds_used"] = float(x)
    allocated = float(beds.sum())
    return dict(beds_per_1000=rate, year=year, rate_from=src, population=float(pop), national_beds=float(target),
                raw_beds=raw_total, scale=float(target / raw_total) if raw_total > 0 else 0.0,
                cap_beds=float(cap), capped_sites=int(capped.sum()), beds=allocated,
                spread_beds=max(0.0, float(target) - allocated - table["cap_max_beds"]))


def require_caches(city, boundary):
    medical = osm_elements.MEDICAL.format(city)
    buildings = osm_elements.HOSPITAL_BUILDINGS.format(city)
    if not overpass.cache_path(medical):
        raise FileNotFoundError(medical)
    if not overpass.cache_path(buildings):
        sites, _ = facility_sites(city, boundary)
        if any(r["kind"] == "hospital" and r["poly"] is not None for r in sites):
            raise FileNotFoundError(buildings)


def main(city="nyc", dry=False, boundary=None):
    if boundary is None:
        boundary = b.build_boundary(city, b.CITIES[city])
    else:
        require_caches(city, boundary)
    kept, merged = facilities(city, boundary)
    stem = os.path.join(b.PACKS, city)
    with open(stem + ".json") as f:
        header = json.load(f)
    with open(stem + ".bin", "rb") as f:
        buf = f.read()
    arr = {a["name"]: a for a in header["arrays"]}
    pop = np.frombuffer(buf, dtype="<f4", count=arr["pop"]["count"], offset=arr["pop"]["offset"])
    table = load_table()
    hosp = [r for r in kept if r["kind"] == "hospital"]
    scale = size_hospitals(hosp, pop.sum(dtype=np.float64), country_of(city, header), table)
    spread_visits = scale["spread_beds"] * VISITS_PER_BED
    for r in kept:
        r["size"] = VISITS_PER_BED * r["beds_used"] if r["kind"] == "hospital" else SIZE[r["kind"]]
    stats = dict(scale, **{k: table[k] for k in ("typical_levels", "floor_per_site_m2", "beds_per_sqrt_m2", "median_beds_no_site")},
                 merged=merged,
                 tagged_hospitals=sum(r["beds_from"] == "tag" for r in hosp),
                 from_floor_area=sum(r["beds_from"] == "floor area" for r in hosp),
                 from_median=sum(r["beds_from"] == "median" for r in hosp))
    by_kind = {k: dict(count=sum(r["kind"] == k for r in kept), size=sum(r["size"] for r in kept if r["kind"] == k))
               for k in ("hospital", "clinic", "doctors", "dentist")}
    a = arr["h3"]
    cells = np.frombuffer(buf, dtype="<u8", count=a["count"], offset=a["offset"])
    index = air.cell_index(header, buf, cells)
    visits = np.zeros(len(cells), dtype="<f4")
    audit, omitted = [], []
    for r in kept:
        cell, snap = air.cell_of(index, r["lat"], r["lon"], SNAP_M)
        rec = {k: v for k, v in r.items() if k != "poly"}
        if cell is None:
            omitted.append(rec)
            continue
        visits[cell] += r["size"]
        audit.append(rec | dict(cell=int(cell), snap_m=snap))
    total = sum(r["size"] for r in kept)
    located_share = float(visits.sum(dtype=np.float64) / total) if total > 0 else 1.0
    # A few facilities off every cell are quirks, not a lookup fault, which misses most of them
    # (T-1017: Leon's Sunland Center, an institution whose residents the usa module leaves out;
    # T-1065: new hospitals on a town's empty edge, Fort Bliss's Beaumont Army Medical Center)
    for r in sorted(omitted, key=lambda r: -r["size"])[:8]:
        print(f"  off every cell: {r['kind']} {r['name'][:60]} ({r['lat']:.4f}, {r['lon']:.4f}), "
              f"{r['size'] / total if total > 0 else 0:.1%} of the visits", flush=True)
    if located_share < 0.95 and len(omitted) > max(1, 0.05 * len(kept)):
        raise ValueError(f"medical location coverage below 95% ({len(omitted)} of {len(kept)} facilities off every cell)")
    if spread_visits > 0 and scale["population"] > 0:
        visits += pop.astype(np.float64) * (spread_visits / scale["population"])
    # An empty purpose would drop the slots after it. A failed lookup must still show up as one.
    by_jobs = total <= 0 and spread_visits <= 0
    if by_jobs:
        k = "jobs" if "jobs" in arr else "pop"
        visits = np.frombuffer(buf, dtype="<f4", count=arr[k]["count"], offset=arr[k]["offset"]).astype("<f4")
    size_total = float(visits.sum(dtype=np.float64))
    if by_jobs and size_total <= 0:
        raise ValueError("no medical facilities and no jobs to spread visits by")
    print(city, json.dumps(stats), json.dumps(by_kind), f"size_total={size_total} by_jobs={by_jobs}", flush=True)
    if dry:
        for r in sorted(kept, key=lambda r: -r["size"])[:25]:
            print(f"  {r['kind']:8} {r['size']:>9,.0f} {r.get('beds_from', ''):10} {r['name'][:60]}")
        return
    buf = packio.replace_cell_arrays(header, buf, {"medical_visits": visits},
                                     merged_ok=packio.in_place_merged(stem, header))
    rate_src = "World Bank SH.MED.BEDS.ZS (hospital beds per 1,000 people)"
    header["medical"] = dict(
        coverage=("no OpenStreetMap medical facility in the pack's counties: visits spread by jobs (T-897)" if by_jobs else
                  "OpenStreetMap hospitals, clinics, doctors and dentists in the pack's counties; patients and visitors"),
        facilities=len(audit), by_kind=by_kind, size_total=size_total,
        located_share=located_share, omitted=len(omitted),
        sizes="hospital 1,000 x beds (tag, else a pooled k x the square root of the site's floor area, "
              "else a pooled median; all scaled to the national beds per 1,000 x the pack's population, one site at most "
              "the cap, unallocated beds beyond one maximum hospital spread by population); "
              "clinic 10,000; doctors 4,000; dentist 3,000 (T-387)",
        beds=stats, rate_per_resident=0.04, decay_m=5000,
        limitations="OSM coverage of doctors and dentists is uneven; sizes are judgement, not visit counts",
        sources=["OpenStreetMap amenity=hospital|clinic|doctors|dentist, healthcare=* (ODbL), " +
                 osm_elements.source(osm_elements.MEDICAL.format(city)),
                 f"{rate_src}, {stats.get('rate_from')} {stats.get('year')} (CC BY 4.0)"])
    packio.write(stem, header, buf)
    with open(os.path.join(b.WORK, city + ".medical.audit.json"), "w") as f:
        json.dump(dict(metadata=header["medical"], facilities=audit, omitted=omitted), f, indent=1)
    print(f"{city}: {len(audit)} facilities, {len(omitted)} omitted", flush=True)


def update_pack(city="nyc", dry=False):
    import netget
    import tier0
    with netget.cached_only(city):
        main(city, dry=dry, boundary=tier0.pack_outline(city))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    update_pack(*args[:1], dry="--dry" in sys.argv)
