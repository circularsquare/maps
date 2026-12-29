"""Per-city OSM elements from the configured Geofabrik extracts."""
import hashlib
import json
import re

import build_city as b
from geom import unite
import osm_features
import overpass
import row_caches

AREA_COLS = ["osm_id", "osm_way_id", "name", "amenity", "aeroway", "leisure", "natural", "building", "other_tags"]
POINT_COLS = ["osm_id", "name", "other_tags"]
MEDICAL = "t142b/" + row_caches.MEDICAL
HOSPITAL_BUILDINGS = "t142b/" + row_caches.HOSPITAL_BUILDINGS
PARKS = "t196/" + row_caches.PARKS_EXTRACT
HEALTHCARE = {"hospital": "hospital", "clinic": "clinic", "doctor": "doctors", "dentist": "dentist"}


def _hstore(s):
    return dict(re.findall(r'"([^"]*)"=>"([^"]*)"', s or ""))


def _ring(coords):
    return [{"lat": round(y, 7), "lon": round(x, 7)} for x, y in coords]


def _elements(df, cols, node=False):
    """Keep inner and outer rings as separate members for overpass.polygon."""
    out = []
    for r in df.itertuples():
        tags = _hstore(getattr(r, "other_tags", ""))
        for c in cols:
            v = getattr(r, c, None)
            if isinstance(v, str):
                tags[c] = v
        if isinstance(getattr(r, "name", None), str):
            tags["name"] = r.name
        g = r.geometry
        if node:
            out.append({"type": "node", "id": int(r.osm_id), "lat": g.y, "lon": g.x, "tags": tags})
            continue
        polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
        way_id = getattr(r, "osm_way_id", None)
        if isinstance(way_id, str) and len(polys) == 1 and not polys[0].interiors:
            out.append({"type": "way", "id": int(way_id), "geometry": _ring(polys[0].exterior.coords), "tags": tags})
        else:
            members = []
            for p in polys:
                members.append({"type": "way", "role": "outer", "geometry": _ring(p.exterior.coords)})
                members += [{"type": "way", "role": "inner", "geometry": _ring(i.coords)} for i in p.interiors]
            rid = int(r.osm_id) if isinstance(r.osm_id, str) else -int(way_id)
            out.append({"type": "relation", "id": rid, "members": members, "tags": tags})
    return out


def source(name):
    raw = overpass.cache_bytes(name)
    return f"{json.loads(raw).get('source', 'Overpass')} {hashlib.sha256(raw).hexdigest()[:16]}"


def _bbox(boundary):
    w, s, e, n = boundary.bounds
    return w - 0.05, s - 0.05, e + 0.05, n + 0.05


def _write(name, elements, extract):
    overpass.write_cache(name, {"elements": elements, "source": f"Geofabrik {osm_features.label(extract)} extract"})
    return elements


def terminals(city, boundary):
    name = "t142b/" + row_caches.TERMINALS.format(city)
    if overpass.cache_path(name):
        return overpass.read_cache(name)["elements"]
    extract = b.CITIES[city]["extract"]
    areas = osm_features.read(extract, "multipolygons", columns=AREA_COLS, bbox=_bbox(boundary), where="aeroway = 'terminal'")
    return _write(name, _elements(areas, ["aeroway", "amenity", "building"]), extract)


def medical(city, boundary):
    name = MEDICAL.format(city)
    if boundary is None or overpass.cache_path(name):
        return overpass.read_cache(name)["elements"]
    extract = b.CITIES[city]["extract"]
    bb = _bbox(boundary)
    kinds = tuple(HEALTHCARE.values())
    hc = " OR ".join(f"other_tags LIKE '%\"healthcare\"=>\"{k}\"%'" for k in HEALTHCARE)
    amenities = " OR ".join(f"other_tags LIKE '%\"amenity\"=>\"{k}\"%'" for k in kinds)
    points = osm_features.read(extract, "points", columns=POINT_COLS, bbox=bb, where=f"{amenities} OR {hc}")
    areas = osm_features.read(extract, "multipolygons", columns=AREA_COLS, bbox=bb, where=f"amenity IN {kinds} OR {hc}")
    return _write(name, _elements(points, [], node=True) + _elements(areas, ["amenity", "building"]), extract)


def hospital_buildings(city, sites):
    name = HOSPITAL_BUILDINGS.format(city)
    if overpass.cache_path(name):
        return overpass.read_cache(name)["elements"]
    extract = b.CITIES[city]["extract"]
    areas = osm_features.read(extract, "multipolygons", columns=AREA_COLS, mask=unite(sites).buffer(0.0005),
                              where="building IS NOT NULL")
    return _write(name, _elements(areas, ["building"]), extract)


def parks(city, boundary):
    name = PARKS.format(city)
    if overpass.cache_path(name):
        return overpass.read_cache(name)["elements"]
    extract = b.CITIES[city]["extract"]
    bb = _bbox(boundary)
    leisure = "('park','common','recreation_ground','beach_resort','nature_reserve','garden')"
    areas = osm_features.read(extract, "multipolygons", columns=AREA_COLS, bbox=bb,
                              where=f"leisure IN {leisure} OR (\"natural\" = 'beach' AND name IS NOT NULL)")
    points = osm_features.read(extract, "points", columns=POINT_COLS, bbox=bb, where="other_tags LIKE '%\"leisure\"=>\"park\"%'")
    return _write(name, _elements(areas, ["leisure", "natural"]) + _elements(points, [], node=True), extract)

