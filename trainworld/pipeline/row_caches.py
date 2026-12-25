"""The files a build keeps under its row's id and reads back when they exist. Their writers name them from
here, and world_run (clear, old-cache check) and the landing script take the same list. A new per-row cache goes
in ROW_CACHES: files are never guessed from the id, since shared names end in one too (T-5605: row bgc and the
UK's lad_dec2023_uk_bgc.geojson).

A country module's own outline and unit files are kept between builds and are not in the list: `holds_units` tells
whether one still holds the row's units."""
import json
from pathlib import Path

OSM_JOBS = "osm_jobs_{0}.csv.gz"
OSM_EDUCATION = "osm_education_{0}.csv.gz"
LSOAS = "lsoa2021_bgc_{0}.json"
MSOA_POINTS = "msoa2011_pwc_{0}.json"
# arcgis.features names, the pages of an outline's box; it adds _<offset>.json
AU_SA1 = "sa1_{0}"
CA_DA = "da_{0}"
CA_CT = "ct_{0}"
# Element caches, named without the extension overpass.py adds
TERMINALS = "osm_terminals_{0}"
MEDICAL = "osm_medical_{0}"
HOSPITAL_BUILDINGS = "osm_hospital_buildings_{0}"
PARKS_EXTRACT = "osm_parks_extract_{0}"
# Brazil's, in data/raw/<id>/
BR_SETORES = "{0}_setores.gpkg"
BR_PLAN_SETORES = "{0}_plan_setores.gpkg"
BR_UNITS = "{0}_units.geojson"
BR_OUTLINE = "{0}_outline.geojson"
BR_SURVEY = "{0}_survey.json"
# data/work
OUTLINE = "{0}.outline.geojson"
UNITS = "{0}.units.geojson"
SIGNALS = "{0}.tier0_signals.npz"


def _overpass(*names):
    return tuple(n + ext for n in names for ext in (".json", ".json.gz"))


def _pages(*names):
    return tuple(n + "_[0-9]*.json" for n in names)


ROW_CACHES = (
    ("data/raw/tier0", (OSM_JOBS, OSM_EDUCATION, LSOAS, MSOA_POINTS)),
    ("data/raw/tier0/australia", _pages(AU_SA1)),
    ("data/raw/ca", (OSM_JOBS,) + _pages(CA_DA, CA_CT)),
    ("data/raw", tuple("{0}/" + n for n in (BR_SETORES, BR_PLAN_SETORES, BR_UNITS, BR_OUTLINE, BR_SURVEY))),
    ("data/raw/t142b", _overpass(TERMINALS, MEDICAL, HOSPITAL_BUILDINGS)),
    ("data/raw/t196", _overpass(PARKS_EXTRACT)),
    ("data/work", (OUTLINE, UNITS, SIGNALS)),
)


def existing(cid, raw_tree, work_tree):
    """The row's cache files on disk, data/work's under `work_tree` and the rest under `raw_tree`."""
    for d, names in ROW_CACHES:
        base = Path(work_tree if d == "data/work" else raw_tree) / d
        yield from (p for n in names for p in base.glob(n.format(cid)) if p.is_file())


def holds_units(path, unit, wanted):
    """Whether the GeoJSON at `path` exists and its features are of exactly the `wanted` units (`unit`: a feature's
    properties -> its unit). False: the row's unit list changed since the file was made, so make it again."""
    try:
        with open(path, encoding="utf-8") as f:
            feats = json.load(f)["features"]
    except FileNotFoundError:
        return False
    return {unit(ft["properties"]) for ft in feats} == set(wanted)
