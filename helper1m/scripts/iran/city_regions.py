"""City regions (mantaqe, admin_level 9) and their sub-regions (nahiye, admin_level 10) out of a
Geofabrik extract, for level4.py.

    C:\\Python39\\python.exe helper1m\\scripts\\iran\\city_regions.py [path\\to\\iran-latest.osm.pbf]

Default input: the newest helper1m/data/iran/raw/osm/iran-*.osm.pbf.
Writes helper1m/data/iran/city_regions.gpkg, layer `admin`: every boundary=administrative
multipolygon at admin_level 9 or 10 in Iran with osm_id, admin_level, name, name_en, population
(OSM's tag, a string) and the raw other_tags. Done the way osm_admin.py does levels 4-8.
"""
import os
import re
import sys
from pathlib import Path

import pyogrio

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HELPER = Path(__file__).resolve().parents[2]
RAW = HELPER / "data" / "iran" / "raw" / "osm"
OUT = HELPER / "data" / "iran" / "city_regions.gpkg"


def tag(s, key):
    if not isinstance(s, str):
        return None
    m = re.search(r'"' + re.escape(key) + r'"=>"((?:[^"\\]|\\.)*)"', s)
    return m.group(1) if m else None


def main():
    pbf = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RAW.glob("iran-*.osm.pbf"))[-1]
    print("reading", pbf)
    os.environ.pop("OSM_CONFIG_FILE", None)
    g = pyogrio.read_dataframe(pbf, layer="multipolygons",
                               where="boundary = 'administrative' AND admin_level IN ('9','10')")
    print(len(g), "admin multipolygons")
    g["name_en"] = g["other_tags"].map(lambda s: tag(s, "name:en"))
    g["population"] = g["other_tags"].map(lambda s: tag(s, "population"))
    # a relation keeps its id; a closed way gets "w" + its id
    g["osm_id"] = g["osm_id"].where(g["osm_id"].notna(), "w" + g["osm_way_id"].astype(str))
    keep = ["osm_id", "admin_level", "name", "name_en", "population", "other_tags", "geometry"]
    g = g[[c for c in keep if c in g.columns]]
    print(g["admin_level"].value_counts().sort_index())
    tmp = OUT.with_suffix(".part.gpkg")
    if tmp.exists():
        tmp.unlink()
    g.to_file(tmp, layer="admin", driver="GPKG")
    os.replace(tmp, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
