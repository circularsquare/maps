"""Detect and refresh countries with newly opened rail lines (N-016).

    python tools/refresh.py check --all                  # scan all 120 countries (~10 s via QLever)
    python tools/refresh.py check cn in jp               # check specific countries
    python tools/refresh.py check --all --json out.json  # save full machine-readable report
    python tools/refresh.py plan cn in                   # print download/extract/rebuild plan
    python tools/refresh.py run cn in                    # download, extract, rebuild, build_regions, ride_check
    python tools/refresh.py run cn --fetch-register      # also update auto-fetchable register inputs (e.g. 12306)

HOW DETECTION WORKS (`check`).
Every country is frozen at its last OSM extract date (data/proc/<cc>/extract_meta.json, else
ways.pkl mtime). Asking public Overpass per country hits 502/504 limits across 120 countries, so
`check` queries QLever's daily-updated OSM Planet SPARQL endpoint in three lightweight global
queries (~10 s total):
  1. Passenger rail route & route_master relations (train, subway, light_rail, tram, monorail,
     funicular) modified since the earliest extract date, with centroids.
  2. Infrastructure line relations (route=railway, route=tracks) modified since then, with
     centroids (catches new HSR/mainline railways in named-track countries like China/Korea).
  3. railway=station nodes modified since then (catches extensions of existing lines whose
     route relation id stayed the same, filtering out re-IDed nodes near an existing same-name
     station).
Each object is assigned to its noritetsu country using dist/regions.json outlines, filtered by
that country's own extract date, and diffed against data/proc/<cc>/{rels,infra,stops}.pkl.
Countries with external registers also get lightweight date/diff checks (cn 12306 station list,
jp MLIT N02 page, in IR GTFS repo, ch Schienennetz).

HOW REFRESH WORKS (`run`).
Only the requested countries are touched. For each country:
  1. Snapshot current lines/stations (and tools/compare_lines.py save).
  2. Download the Geofabrik (or openstreetmap.fr for hk) .osm.pbf, run extract.py with that
     country's exact flags, run post-extract steps (--construction, --clip, --join, --fill),
     write data/proc/<cc>/extract_meta.json, and delete the .osm.pbf unless --keep-pbf.
  3. Run tools/rebuild.py (model + tiles), tools/line_types.py, and print a full before/after
     diff of new, gone and changed lines (register and OSM).
  4. Run tools/build_regions.py and gate with tools/ride_check.py against live data.
Never commits, pushes or deploys.
"""
import argparse
import datetime
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from shapely.geometry import Point, shape
from shapely.strtree import STRtree

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
DIST = ROOT / "dist"
PROC = ROOT / "data" / "proc"
RAW = ROOT / "data" / "raw"
RIDE_CACHE = ROOT.parent / "artifacts" / "noritetsu" / "ride_check_cache"

USER_AGENT = "noritetsu-rail-map/1.0"
QLEVER_API = "https://qlever.dev/api/osm-planet"
GEOFABRIK_INDEX = "https://download.geofabrik.de/index-v1-nogeom.json"
GEOFABRIK_CACHE = ROOT / "data" / "logs" / "geofabrik_index.json"

URBAN_MODES = {"subway", "light_rail", "tram", "monorail", "funicular"}

# Countries whose Geofabrik extract URL is not a 1:1 ISO match in index-v1-nogeom.json, or
# comes from openstreetmap.fr / a composite extract.
PBF_OVERRIDES = {
    "hk": "https://download.openstreetmap.fr/extracts/asia/china/hong_kong.osm.pbf",
    "sa": "https://download.geofabrik.de/asia/gcc-states-latest.osm.pbf",
    "ae": "https://download.geofabrik.de/asia/gcc-states-latest.osm.pbf",
    "qa": "https://download.geofabrik.de/asia/gcc-states-latest.osm.pbf",
    "xk": "https://download.geofabrik.de/europe/kosovo-latest.osm.pbf",
    "xa": "https://download.geofabrik.de/europe/georgia-latest.osm.pbf",
}

# Countries that need --station-areas passed to extract.py.
STATION_AREAS = {
    "bg", "gr", "my", "vn", "il", "kp", "pk", "lk", "bd",
    "ma", "dz", "tn", "eg",
    "sa", "ae", "iq", "jo", "qa",
    "ng", "cm", "ao", "ga", "cg", "sn", "gh", "bf", "cd",
    "ke", "et", "dj", "mz", "zm", "zw", "tz", "mg", "mw", "ug", "mu",
    "kh", "la", "ph", "mm", "mn", "np",
}

# Countries that pass --bbox to extract.py.
EXTRACT_BBOX = {
    "sg": "103.6,1.2,104.05,1.452",
    "sa": "34.40,16.30,55.70,32.20",
    "ph": "120.5,12.9,124.0,15.5",
}

# Post-extract commands run after extract.py. "{pbf}" is replaced with the local .pbf path
# BEFORE it is deleted.
def post_extract_steps(cc):
    if cc == "cn":
        return [["cn_register.py", "--clip"]]
    if cc == "hk":
        return [["hk_register.py", "--clip"]]
    if cc == "sg":
        return [["sg_register.py", "--clip"]]
    if cc == "my":
        return [["my_register.py", "--clip"]]
    if cc == "fr":
        return [["fr_register.py", "--clip"]]
    if cc == "gb":
        return [["gb_register.py", "--clip"]]
    if cc == "ar":
        return [["ar_register.py", "--clip"]]
    if cc == "cl":
        return [["cl_register.py", "--clip"]]
    if cc == "il":
        return [["il_register.py", "--clip"]]
    if cc == "kp":
        return [["kp_register.py", "--clip"]]
    if cc == "vn":
        return [["vn_register.py", "--clip"]]
    if cc == "ba":
        return [["balkans_register.py", "--clip", "ba"]]
    if cc == "pk":
        return [["pk_register.py", "--fill"]]
    if cc == "lk":
        return [["lk_register.py", "--clip", "lk"], ["lk_register.py", "--convert", "lk"]]
    if cc == "bd":
        return [["bd_register.py", "--clip", "bd"], ["bd_register.py", "--fill", "bd"],
                ["bd_register.py", "--convert", "bd"]]
    if cc == "tr":
        return [["tr_register.py", "--construction", "{pbf}"], ["tr_register.py", "--clip"]]
    if cc == "ir":
        return [["ir_register.py", "--construction", "{pbf}"], ["ir_register.py", "--clip"]]
    if cc == "ua":
        return [["ua_register.py", "--outline", "--clip"]]
    if cc in ("by", "md"):
        return [["bymd_register.py", "--cc", cc, "--outline", "--clip"]]
    if cc in ("kz", "uz", "kg", "tj", "tm"):
        return [["casia_register.py", "--clip", cc]]
    if cc in ("ge", "am", "az", "xa"):
        return [["caucasus_register.py", "--clip", cc]]
    if cc in ("ma", "dz", "tn", "eg"):
        return [["nafrica_register.py", "--clip", cc], ["nafrica_register.py", "--fill", cc]]
    if cc in ("sa", "ae", "iq", "jo", "qa"):
        steps = [["mideast_register.py", "--clip", cc]]
        if cc == "iq":
            steps.append(["mideast_register.py", "--join", "iq"])
        if cc == "jo":
            steps.append(["mideast_register.py", "--fill", "jo"])
        return steps
    if cc in ("ng", "cm", "ao", "ga", "cg", "sn", "gh", "bf", "cd"):
        return [["wafrica_register.py", "--clip", cc], ["wafrica_register.py", "--fill", cc]]
    if cc in ("ke", "et", "dj", "mz", "zm", "zw", "tz", "mg", "mw", "ug", "mu"):
        steps = [["eafrica_register.py", "--clip", cc]]
        if cc in ("ke", "mg", "ug"):
            steps.append(["eafrica_register.py", "--fill", cc])
        return steps
    if cc in ("cr", "pa", "cu", "pe", "bo", "ec", "uy", "ve", "co", "do", "pr"):
        return [["latam_register.py", "--clip", cc]]
    if cc in ("kh", "la", "ph", "mm", "mn", "np"):
        steps = [["asia_register.py", "--clip", cc]]
        if cc in ("mm", "np"):
            steps.append(["asia_register.py", "--join", cc])
        return steps
    return []


def http_get(url, timeout=60, headers=None, data=None, method=None):
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers


def all_regions():
    reg = json.loads((DIST / "regions.json").read_text(encoding="utf-8"))["regions"]
    return sorted(reg)


def extract_date(cc):
    """Best-known YYYY-MM-DD extract date for a country."""
    meta = PROC / cc / "extract_meta.json"
    if meta.exists():
        try:
            d = json.loads(meta.read_text(encoding="utf-8")).get("date")
            if d:
                return d[:10]
        except Exception:
            pass
    wp = PROC / cc / "ways.pkl"
    if wp.exists():
        # Subtract 1 day from file mtime because extracts usually reflect the prior day's OSM.
        dt = datetime.datetime.fromtimestamp(wp.stat().st_mtime) - datetime.timedelta(days=1)
        return dt.strftime("%Y-%m-%d")
    return "2026-09-28"


def load_geofabrik_index():
    """Return {cc: pbf_url} from Geofabrik's index (cached 24h in data/logs/)."""
    if GEOFABRIK_CACHE.exists() and (time.time() - GEOFABRIK_CACHE.stat().st_mtime) < 86400:
        idx = json.loads(GEOFABRIK_CACHE.read_text(encoding="utf-8"))
    else:
        body, _ = http_get(GEOFABRIK_INDEX, timeout=30)
        GEOFABRIK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        GEOFABRIK_CACHE.write_bytes(body)
        idx = json.loads(body.decode("utf-8"))
    by_iso = {}
    for f in idx.get("features", []):
        p = f.get("properties", {})
        url = (p.get("urls") or {}).get("pbf")
        if not url:
            continue
        for iso in p.get("iso3166-1:alpha2", []):
            by_iso.setdefault(iso.lower(), url)
    by_iso.update(PBF_OVERRIDES)
    return by_iso


def resolve_pbf_url(url):
    """Prefer the dated Geofabrik URL if available (some -latest URLs redirect-loop)."""
    if "download.geofabrik.de" not in url or not url.endswith("-latest.osm.pbf"):
        return url
    # e.g. https://download.geofabrik.de/asia/china/china-latest.osm.pbf -> .../asia/china.html
    parent, fname = url.rsplit("/", 1)
    stem = fname[:-len("-latest.osm.pbf")]
    # Geofabrik puts country index pages at parent + "/" or parent.rsplit("/",1)[0] + "/" + stem + ".html"
    for page in (parent + "/", parent.rsplit("/", 1)[0] + f"/{stem}.html"):
        try:
            body, _ = http_get(page, timeout=20)
            html = body.decode("utf-8", errors="replace")
            dated = sorted(set(re.findall(rf"{re.escape(stem)}-(\d{{6}})\.osm\.pbf", html)))
            if dated:
                newest = f"{stem}-{dated[-1]}.osm.pbf"
                base = page if page.endswith("/") else page.rsplit("/", 1)[0] + "/"
                return base + newest
        except Exception:
            continue
    return url


# ---------- Country polygon lookup ----------

def build_country_index(regions_filter=None):
    """Build a shapely STRtree over dist/regions.json parts for fast lon/lat -> cc lookup."""
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.prepared import prep
    reg = json.loads((DIST / "regions.json").read_text(encoding="utf-8"))["regions"]
    # Sort smallest area first so enclaves / small territories (hk, sg, lu, ...) match before
    # bigger neighbours whose simplified 2 km outline overlaps slightly.
    items = []
    for cc, info in reg.items():
        if regions_filter and cc not in regions_filter:
            continue
        parts = info.get("parts") or []
        polys = [Polygon(ring) for ring in parts if len(ring) >= 3]
        if not polys:
            continue
        g = MultiPolygon(polys) if len(polys) > 1 else polys[0]
        if not g.is_valid:
            g = g.buffer(0)
        items.append((g.area, cc, g))
    if not items:
        raise RuntimeError("build_country_index: no country polygons loaded from dist/regions.json")
    items.sort(key=lambda x: x[0])
    geoms = [g for _, _, g in items]
    prepped = [prep(g) for g in geoms]
    ccs = [cc for _, cc, _ in items]
    tree = STRtree(geoms)
    return tree, geoms, prepped, ccs


def locate_point(lon, lat, tree, geoms, prepped, ccs):
    pt = Point(lon, lat)
    candidates = []
    for idx in tree.query(pt):
        i = int(idx)
        if prepped[i].contains(pt):
            candidates.append((i, ccs[i]))
    if candidates:
        candidates.sort(key=lambda x: x[0])  # smallest area first
        return candidates[0][1]
    # Small tolerance (~2.5 km) for coastal stations outside 2 km simplified outline
    buf = pt.buffer(0.025)
    best = None
    for idx in tree.query(buf):
        i = int(idx)
        d = geoms[i].distance(pt)
        if d <= 0.025 and (best is None or d < best[0]):
            best = (d, ccs[i])
    return best[1] if best else None


# ---------- QLever OSM Planet detector ----------

WKT_PT = re.compile(r"POINT\s*\(\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*\)", re.I)


def qlever_query(sparql, timeout=90):
    data = urllib.parse.urlencode({"query": sparql}).encode("utf-8")
    body, _ = http_get(
        QLEVER_API,
        timeout=timeout,
        headers={"Accept": "application/sparql-results+json"},
        data=data,
    )
    return json.loads(body.decode("utf-8"))["results"]["bindings"]


def qlever_freshness():
    try:
        body, _ = http_get(QLEVER_API + "?cmd=stats", timeout=15)
        st = json.loads(body.decode("utf-8"))
        return st.get("name-index", "unknown")
    except Exception as e:
        return f"(stats unavailable: {e})"


def parse_pt(binding, key):
    v = (binding.get(key) or {}).get("value", "")
    m = WKT_PT.search(v)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def dist_m_fast(lon1, lat1, lon2, lat2):
    dx = (lon1 - lon2) * math.cos(math.radians((lat1 + lat2) * 0.5)) * 111320.0
    dy = (lat1 - lat2) * 110570.0
    return math.hypot(dx, dy)


def check_external_registers(target_ccs):
    """Lightweight external register checks (no big downloads)."""
    notes = defaultdict(list)

    if "cn" in target_ccs:
        try:
            old_p = RAW / "cn" / "12306_station_name.js"
            old_st = set()
            if old_p.exists():
                old_txt = old_p.read_text(encoding="utf-8", errors="replace")
                old_st = {m.group(1) for m in re.finditer(r"@[^|]+\|([^|]+)\|", old_txt)}
            body, _ = http_get("https://kyfw.12306.cn/otn/resources/js/framework/station_name.js", timeout=25)
            new_txt = body.decode("utf-8", errors="replace")
            new_st = {m.group(1) for m in re.finditer(r"@[^|]+\|([^|]+)\|", new_txt)}
            added = sorted(new_st - old_st)
            if added:
                notes["cn"].append(f"12306 station_name.js: +{len(added)} new stations ({', '.join(added[:12])}{'...' if len(added) > 12 else ''})")
            else:
                notes["cn"].append("12306 station_name.js: unchanged")
        except Exception as e:
            notes["cn"].append(f"12306 check failed: {e}")

    if "jp" in target_ccs:
        try:
            cur_zips = sorted(RAW.glob("N02-*_GML.zip"))
            cur_yr = max((2000 + int(m.group(1)) for p in cur_zips for m in [re.search(r"N02-(\d{2})", p.name)] if m), default=2024)
            latest = cur_yr
            for y in range(cur_yr + 1, datetime.date.today().year + 1):
                try:
                    http_get(f"https://nlftp.mlit.go.jp/ksj/gml/datalist/KsjTmplt-N02-{y}.html", timeout=15, method="HEAD")
                    latest = y
                except Exception:
                    break
            if latest > cur_yr:
                notes["jp"].append(f"MLIT N02: NEW release available (N02-{latest % 100:02d}, built on N02-{cur_yr % 100:02d})")
            else:
                notes["jp"].append(f"MLIT N02: still N02-{cur_yr % 100:02d}")
        except Exception as e:
            notes["jp"].append(f"MLIT N02 check failed: {e}")

    if "in" in target_ccs:
        try:
            body, _ = http_get("https://api.github.com/repos/Neo2308/indianrailways-gtfs/commits?per_page=1", timeout=20)
            commits = json.loads(body.decode("utf-8"))
            if commits:
                dt = commits[0]["commit"]["committer"]["date"][:10]
                msg = commits[0]["commit"]["message"].splitlines()[0][:60]
                notes["in"].append(f"IR GTFS repo latest commit: {dt} ({msg})")
        except Exception as e:
            notes["in"].append(f"IR GTFS check failed: {e}")

    if "ch" in target_ccs:
        try:
            _, hdrs = http_get(
                "https://data.geo.admin.ch/ch.bav.schienennetz/schienennetz/schienennetz_2056_de.gdb.zip",
                timeout=20, method="HEAD"
            )
            lm = hdrs.get("Last-Modified", "unknown")
            notes["ch"].append(f"Schienennetz Last-Modified: {lm}")
        except Exception as e:
            notes["ch"].append(f"Schienennetz check failed: {e}")

    return notes


def cmd_check(args):
    targets = all_regions() if (args.all or not args.countries) else sorted(set(args.countries))
    dates = {cc: (args.since or extract_date(cc)) for cc in targets}
    min_date = min(dates.values())

    print(f"Checking {len(targets)} countries (earliest extract date: {min_date})")
    print(f"QLever index: {qlever_freshness()}", flush=True)

    t0 = time.time()
    # 1. Passenger rail routes modified since min_date (excluding proposed/construction/disused)
    q_routes = f"""PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osmmeta: <https://www.openstreetmap.org/meta/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?r ?rt ?name ?en ?ref ?net ?ts (geof:centroid(?wkt) AS ?c) WHERE {{
  ?r osmkey:type "route" .
  ?r osmkey:route ?rt .
  FILTER(?rt IN ("train", "subway", "light_rail", "tram", "monorail", "funicular"))
  ?r osmmeta:timestamp ?ts .
  FILTER(?ts >= "{min_date}T00:00:00"^^xsd:dateTime)
  FILTER NOT EXISTS {{ ?r osmkey:state ?st . FILTER(?st IN ("proposed", "construction", "disused", "abandoned")) }}
  FILTER NOT EXISTS {{ ?r osmkey:construction ?any1 }}
  FILTER NOT EXISTS {{ ?r osmkey:proposed ?any2 }}
  FILTER NOT EXISTS {{ ?r osmkey:disused ?any3 }}
  FILTER NOT EXISTS {{ ?r osmkey:abandoned ?any4 }}
  OPTIONAL {{ ?r osmkey:name ?name }}
  OPTIONAL {{ ?r osmkey:name:en ?en }}
  OPTIONAL {{ ?r osmkey:ref ?ref }}
  OPTIONAL {{ ?r osmkey:network ?net }}
  OPTIONAL {{ ?r geo:hasGeometry/geo:asWKT ?wkt }}
}}"""
    print("  querying QLever passenger rail routes...", flush=True)
    route_rows = qlever_query(q_routes)
    print(f"    {len(route_rows)} modified routes ({time.time()-t0:.1f}s)", flush=True)

    # 2. Infrastructure relations (route=railway|tracks) modified since min_date
    t1 = time.time()
    q_infra = f"""PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osmmeta: <https://www.openstreetmap.org/meta/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX geof: <http://www.opengis.net/def/function/geosparql/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?r ?rt ?name ?en ?ref ?ts (geof:centroid(?wkt) AS ?c) WHERE {{
  ?r osmkey:type "route" .
  ?r osmkey:route ?rt .
  FILTER(?rt IN ("railway", "tracks"))
  ?r osmmeta:timestamp ?ts .
  FILTER(?ts >= "{min_date}T00:00:00"^^xsd:dateTime)
  FILTER NOT EXISTS {{ ?r osmkey:state ?st . FILTER(?st IN ("proposed", "construction", "disused", "abandoned")) }}
  FILTER NOT EXISTS {{ ?r osmkey:construction ?any1 }}
  FILTER NOT EXISTS {{ ?r osmkey:proposed ?any2 }}
  FILTER NOT EXISTS {{ ?r osmkey:disused ?any3 }}
  FILTER NOT EXISTS {{ ?r osmkey:abandoned ?any4 }}
  OPTIONAL {{ ?r osmkey:name ?name }}
  OPTIONAL {{ ?r osmkey:name:en ?en }}
  OPTIONAL {{ ?r osmkey:ref ?ref }}
  OPTIONAL {{ ?r geo:hasGeometry/geo:asWKT ?wkt }}
}}"""
    print("  querying QLever infrastructure relations...", flush=True)
    infra_rows = qlever_query(q_infra)
    print(f"    {len(infra_rows)} modified infra relations ({time.time()-t1:.1f}s)", flush=True)

    # 3. railway=station nodes modified since min_date
    t2 = time.time()
    q_stations = f"""PREFIX osmkey: <https://www.openstreetmap.org/wiki/Key:>
PREFIX osmmeta: <https://www.openstreetmap.org/meta/>
PREFIX geo: <http://www.opengis.net/ont/geosparql#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?n ?name ?en ?st ?ts ?wkt WHERE {{
  ?n a <https://www.openstreetmap.org/node> .
  ?n osmkey:railway "station" .
  ?n osmmeta:timestamp ?ts .
  FILTER(?ts >= "{min_date}T00:00:00"^^xsd:dateTime)
  FILTER NOT EXISTS {{ ?n osmkey:construction ?any1 }}
  FILTER NOT EXISTS {{ ?n osmkey:proposed ?any2 }}
  FILTER NOT EXISTS {{ ?n osmkey:disused ?any3 }}
  FILTER NOT EXISTS {{ ?n osmkey:abandoned ?any4 }}
  OPTIONAL {{ ?n osmkey:name ?name }}
  OPTIONAL {{ ?n osmkey:name:en ?en }}
  OPTIONAL {{ ?n osmkey:station ?st }}
  OPTIONAL {{ ?n geo:hasGeometry/geo:asWKT ?wkt }}
}}"""
    print("  querying QLever modified railway=station nodes...", flush=True)
    station_rows = qlever_query(q_stations)
    print(f"    {len(station_rows)} modified stations ({time.time()-t2:.1f}s)", flush=True)

    # Map every candidate to a country using ALL regions.json parts so border points never
    # snap to the wrong country when checking a subset.
    target_set = set(targets)
    tree, geoms, prepped, ccs_idx = build_country_index()

    cand_routes = defaultdict(list)
    for row in route_rows:
        pt = parse_pt(row, "c")
        if not pt:
            continue
        cc = locate_point(pt[0], pt[1], tree, geoms, prepped, ccs_idx)
        if not cc or cc not in target_set:
            continue
        ts = row["ts"]["value"][:10]
        if ts < dates[cc]:
            continue
        rid = int(row["r"]["value"].rsplit("/", 1)[-1])
        cand_routes[cc].append({
            "id": rid,
            "kind": row["rt"]["value"],
            "name": (row.get("name") or {}).get("value") or (row.get("en") or {}).get("value") or (row.get("ref") or {}).get("value") or f"rel:{rid}",
            "name_en": (row.get("en") or {}).get("value") or "",
            "net": (row.get("net") or {}).get("value") or "",
            "ts": ts,
        })

    cand_infra = defaultdict(list)
    for row in infra_rows:
        pt = parse_pt(row, "c")
        if not pt:
            continue
        cc = locate_point(pt[0], pt[1], tree, geoms, prepped, ccs_idx)
        if not cc or cc not in target_set:
            continue
        ts = row["ts"]["value"][:10]
        if ts < dates[cc]:
            continue
        rid = int(row["r"]["value"].rsplit("/", 1)[-1])
        cand_infra[cc].append({
            "id": rid,
            "kind": row["rt"]["value"],
            "name": (row.get("name") or {}).get("value") or (row.get("en") or {}).get("value") or (row.get("ref") or {}).get("value") or f"rel:{rid}",
            "ts": ts,
        })

    cand_stations = defaultdict(list)
    for row in station_rows:
        pt = parse_pt(row, "wkt")
        if not pt:
            continue
        cc = locate_point(pt[0], pt[1], tree, geoms, prepped, ccs_idx)
        if not cc or cc not in target_set:
            continue
        ts = row["ts"]["value"][:10]
        if ts < dates[cc]:
            continue
        nid = int(row["n"]["value"].rsplit("/", 1)[-1])
        name = (row.get("name") or {}).get("value") or (row.get("en") or {}).get("value") or ""
        if not name:
            continue
        cand_stations[cc].append({
            "id": nid,
            "name": name,
            "name_en": (row.get("en") or {}).get("value") or "",
            "station": (row.get("st") or {}).get("value") or "",
            "lon": pt[0],
            "lat": pt[1],
            "ts": ts,
        })

    # External register checks
    ext_notes = check_external_registers(set(targets))

    # Diff against local data/proc/<cc>/
    report = {}
    for cc in targets:
        rp = PROC / cc / "rels.pkl"
        ip = PROC / cc / "infra.pkl"
        sp = PROC / cc / "stops.pkl"
        old_rels = pickle.load(open(rp, "rb")) if rp.exists() else {}
        old_infra = pickle.load(open(ip, "rb")) if ip.exists() else {}
        old_stops = pickle.load(open(sp, "rb")) if sp.exists() else {}

        # Index existing stop names -> coords to filter out routine node re-IDs
        old_stop_by_name = defaultdict(list)
        for _sid, (stags, lon, lat) in old_stops.items():
            nm = stags.get("name")
            if nm:
                old_stop_by_name[nm].append((lon, lat))

        new_urban = []
        new_train = []
        for r in cand_routes.get(cc, []):
            if r["id"] not in old_rels:
                if r["kind"] in URBAN_MODES:
                    new_urban.append(r)
                else:
                    new_train.append(r)

        # Earlier extracts (before 2026-09-30) had no infra.pkl; skip infra diff when empty.
        new_inf = [r for r in cand_infra.get(cc, []) if r["id"] not in old_infra] if old_infra else []

        new_st = []
        for s in cand_stations.get(cc, []):
            if s["id"] in old_stops:
                continue
            # Ignore if an existing station of the exact same name is within 400 m (re-mapped node)
            if any(dist_m_fast(s["lon"], s["lat"], ox, oy) <= 400
                   for ox, oy in old_stop_by_name.get(s["name"], ())):
                continue
            new_st.append(s)

        # Deduplicate route directions by normalized base name for readable summary
        report[cc] = {
            "since": dates[cc],
            "new_urban_routes": new_urban,
            "new_train_routes": new_train,
            "new_infra": new_inf,
            "new_stations": new_st,
            "external": ext_notes.get(cc, []),
        }

    # Print ranked summary
    def score(cc):
        r = report[cc]
        ext_hit = any("+" in x or "NEW release" in x for x in r["external"])
        return (len(r["new_urban_routes"]) * 5 + len(r["new_infra"]) * 2
                + len(r["new_stations"]) + len(r["new_train_routes"]) * 0.2
                + (20 if ext_hit else 0))

    changed = [cc for cc in targets if score(cc) > 0]
    quiet = [cc for cc in targets if score(cc) == 0]
    changed.sort(key=lambda cc: (-score(cc), cc))

    print(f"\n=== Refresh report ({len(changed)} with new items, {len(quiet)} quiet) ===")
    for cc in changed:
        r = report[cc]
        nu, nt, ni, ns = (len(r["new_urban_routes"]), len(r["new_train_routes"]),
                          len(r["new_infra"]), len(r["new_stations"]))
        print(f"\n{cc} (since {r['since']}): +{nu} urban routes, +{nt} train routes, +{ni} infra, +{ns} new stations")
        for note in r["external"]:
            print(f"  [register] {note}")
        if nu:
            seen_names = []
            for x in r["new_urban_routes"]:
                label = f"{x['kind']} {x['name']}" + (f" ({x['name_en']})" if x['name_en'] and x['name_en'] != x['name'] else "")
                if label not in seen_names:
                    seen_names.append(label)
            for s in seen_names[:10]:
                print(f"  [urban]    {s}")
            if len(seen_names) > 10:
                print(f"             ... +{len(seen_names) - 10} more")
        if ni:
            for x in r["new_infra"][:6]:
                print(f"  [infra]    {x['kind']} {x['name']} (rel:{x['id']})")
            if ni > 6:
                print(f"             ... +{ni - 6} more")
        if ns:
            names = [f"{x['name']}" + (f" [{x['station']}]" if x['station'] else "") for x in r["new_stations"][:12]]
            print(f"  [stations] {', '.join(names)}" + (f" ... +{ns - 12} more" if ns > 12 else ""))
        if nt and not nu and not ni and not ns:
            sample = [x["name"] for x in r["new_train_routes"][:6]]
            print(f"  [train]    {', '.join(sample)}" + (f" ... +{nt - 6} more" if nt > 6 else ""))

    if quiet:
        print(f"\nQuiet ({len(quiet)}): {', '.join(quiet)}")

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {out_p}")


# ---------- Plan & Run ----------

def snapshot_dist(cc):
    d = DIST / "data" / cc
    if not (d / "lines.json").exists():
        return {}, {}
    lines = {l["id"]: l for l in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]}
    stations = json.loads((d / "stations.json").read_text(encoding="utf-8"))["stations"]
    return lines, stations


def diff_dist(cc, old_lines, old_stations):
    new_lines, new_stations = snapshot_dist(cc)
    rows = []
    for k in sorted(set(old_lines) | set(new_lines)):
        a, b = old_lines.get(k), new_lines.get(k)
        if a is None:
            rows.append(f"new  {b.get('src'):4s} {b['name']} ({b.get('name_en','')}) {b['km']:.2f} km")
        elif b is None:
            rows.append(f"gone {a.get('src'):4s} {a['name']} ({a.get('name_en','')}) {a['km']:.2f} km")
        else:
            chg = []
            if round(a["km"], 2) != round(b["km"], 2):
                chg.append(f"km {a['km']:.2f}->{b['km']:.2f}")
            if sorted(tuple(s[:2]) for s in a["sections"]) != sorted(tuple(s[:2]) for s in b["sections"]):
                chg.append(f"sections {len(a['sections'])}->{len(b['sections'])}")
            for f in ("name", "name_en", "src", "service"):
                if a.get(f) != b.get(f):
                    chg.append(f)
            if chg:
                rows.append(f"chg  {b.get('src'):4s} {b['name']}: {', '.join(chg)}")
    st_gone = len(set(old_stations) - set(new_stations))
    st_new = len(set(new_stations) - set(old_stations))
    print(f"\n=== {cc} diff: {len(rows)} lines differ, stations {len(old_stations)}->{len(new_stations)} (-{st_gone}/+{st_new}) ===")
    for r in rows[:40]:
        print("  " + r)
    if len(rows) > 40:
        print(f"  ... +{len(rows) - 40} more")


def run_cmd(cmd, cwd=ROOT):
    print(f"  $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"command failed (exit {r.returncode}): {' '.join(cmd)}")


def download_pbf(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        cmd = [curl, "-sS", "-L", "--fail", "--retry", "3", "-A", USER_AGENT, "-o", str(part), url]
        run_cmd(cmd)
    else:
        body, _ = http_get(url, timeout=600)
        part.write_bytes(body)
    part.replace(dest)


def fetch_register_inputs(cc):
    if cc == "cn":
        dst = RAW / "cn" / "12306_station_name.js"
        bak = RAW / "cn" / f"12306_station_name.{datetime.date.today().isoformat()}.bak.js"
        if dst.exists() and not bak.exists():
            shutil.copy2(dst, bak)
        body, _ = http_get("https://kyfw.12306.cn/otn/resources/js/framework/station_name.js", timeout=30)
        dst.write_bytes(body)
        print(f"  updated {dst} ({len(body)} bytes, backup at {bak.name})")
    else:
        print(f"  no automatic register fetcher configured for {cc}; keeping existing data/raw/{cc}")


def plan_country(cc, gf_idx):
    raw_url = gf_idx.get(cc)
    url = resolve_pbf_url(raw_url) if raw_url else None
    pbf_name = url.rsplit("/", 1)[-1] if url else None
    ext_cmd = [sys.executable, "extract.py", "--region", cc, "--pbf", f"data/raw/{pbf_name}"]
    if cc in EXTRACT_BBOX:
        ext_cmd += ["--bbox", EXTRACT_BBOX[cc]]
    if cc in STATION_AREAS:
        ext_cmd.append("--station-areas")
    post = [[sys.executable] + [a.replace("{pbf}", f"data/raw/{pbf_name}") for a in s]
            for s in post_extract_steps(cc)]
    return {"cc": cc, "url": url, "pbf_name": pbf_name, "extract": ext_cmd, "post": post}


def cmd_plan(args):
    gf_idx = load_geofabrik_index()
    for cc in args.countries:
        p = plan_country(cc, gf_idx)
        print(f"\n[{cc}] current extract date: {extract_date(cc)}")
        if cc in ("ru", "es", "xa"):
            print(f"  NOTE: {cc} uses a multi-file extract (see {cc}_sources.md)")
        print(f"  URL:     {p['url']}")
        print(f"  extract: {' '.join(p['extract'])}")
        for s in p["post"]:
            print(f"  post:    {' '.join(s)}")
        print(f"  rebuild: {sys.executable} tools/rebuild.py -j 1 {cc}")
        print(f"  types:   {sys.executable} tools/line_types.py {cc}")


def cmd_run(args):
    ccs = args.countries
    if not ccs:
        sys.exit("specify one or more country codes to refresh")
    for k, v in (("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"),
                 ("OPENBLAS_NUM_THREADS", "1"), ("OSMIUM_POOL_THREADS", "2")):
        os.environ.setdefault(k, v)
    gf_idx = load_geofabrik_index()
    plans = [plan_country(cc, gf_idx) for cc in ccs]

    # Save before-snapshots
    snaps = {cc: snapshot_dist(cc) for cc in ccs}
    run_cmd([sys.executable, "tools/compare_lines.py", "save"] + ccs)

    # Track downloaded pbfs so shared extracts (e.g. my+sg) are downloaded once and cleaned up
    downloaded = {}
    try:
        for p in plans:
            cc = p["cc"]
            print(f"\n==================== REFRESH {cc} ====================", flush=True)
            if args.fetch_register:
                fetch_register_inputs(cc)
            if not args.skip_extract:
                if cc in ("ru", "es", "xa"):
                    sys.exit(f"{cc} needs its multi-file extract recipe (see {cc}_sources.md); run extract manually then --skip-extract")
                url = p["url"]
                if not url:
                    sys.exit(f"no PBF URL known for {cc}")
                pbf_path = RAW / p["pbf_name"]
                if url not in downloaded:
                    print(f"  downloading {url} -> {pbf_path}", flush=True)
                    download_pbf(url, pbf_path)
                    downloaded[url] = pbf_path
                else:
                    pbf_path = downloaded[url]
                ext_cmd = [sys.executable, "extract.py", "--region", cc, "--pbf", str(pbf_path)]
                if cc in EXTRACT_BBOX:
                    ext_cmd += ["--bbox", EXTRACT_BBOX[cc]]
                if cc in STATION_AREAS:
                    ext_cmd.append("--station-areas")
                run_cmd(ext_cmd)
                for step in post_extract_steps(cc):
                    run_cmd([sys.executable] + [a.replace("{pbf}", str(pbf_path)) for a in step])
                # Record extract metadata
                m_dt = re.search(r"-(\d{2})(\d{2})(\d{2})\.osm\.pbf$", pbf_path.name)
                ext_dt = f"20{m_dt.group(1)}-{m_dt.group(2)}-{m_dt.group(3)}" if m_dt else datetime.date.today().isoformat()
                (PROC / cc / "extract_meta.json").write_text(json.dumps({
                    "date": ext_dt,
                    "pbf_url": url,
                    "pbf_name": pbf_path.name,
                    "extracted_at": datetime.datetime.now().isoformat(timespec="seconds"),
                }, indent=2), encoding="utf-8")

            reb = [sys.executable, "tools/rebuild.py", "-j", "1"]
            if args.skip_tiles:
                reb.append("--model-only")
            reb.append(cc)
            run_cmd(reb)
            run_cmd([sys.executable, "tools/line_types.py", cc])
            run_cmd([sys.executable, "tools/compare_lines.py", "diff", cc])
            diff_dist(cc, *snaps[cc])
    finally:
        if not args.keep_pbf:
            for pbf_path in downloaded.values():
                if pbf_path.exists():
                    print(f"  deleting {pbf_path}", flush=True)
                    pbf_path.unlink()

    if not args.skip_regions:
        print("\n==================== BUILD REGIONS ====================", flush=True)
        run_cmd([sys.executable, "tools/build_regions.py"])

    if not args.skip_ride_check:
        print("\n==================== RIDE CHECK GATE ====================", flush=True)
        rc = [sys.executable, "tools/ride_check.py", str(RIDE_CACHE), "--only", ",".join(ccs)]
        if args.refresh_live:
            rc.append("--refresh")
        run_cmd(rc)
        print("\n==================== REGRESSION AUDIT ====================", flush=True)
        # Reuses the live snapshot just checked by ride_check (do not pass --refresh again).
        reg_cmd = [sys.executable, "tools/regression_check.py", str(RIDE_CACHE), "--only", ",".join(ccs)]
        subprocess.run(reg_cmd, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description="Detect and refresh countries with newly opened rail lines.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="scan countries for new rail lines/stations since last extract")
    p_chk.add_argument("countries", nargs="*", help="country codes (or --all)")
    p_chk.add_argument("--all", action="store_true", help="check all built countries")
    p_chk.add_argument("--since", help="override cutoff date YYYY-MM-DD")
    p_chk.add_argument("--json", help="write full JSON report to this path")

    p_pln = sub.add_parser("plan", help="show download/extract/rebuild commands for countries")
    p_pln.add_argument("countries", nargs="+")

    p_run = sub.add_parser("run", help="download, extract, rebuild, build_regions, and ride_check countries")
    p_run.add_argument("countries", nargs="+")
    p_run.add_argument("--keep-pbf", action="store_true", help="keep downloaded .osm.pbf files after extracting")
    p_run.add_argument("--skip-extract", action="store_true", help="skip download and extract.py")
    p_run.add_argument("--skip-tiles", action="store_true", help="skip build_tiles.py")
    p_run.add_argument("--skip-regions", action="store_true", help="skip build_regions.py")
    p_run.add_argument("--skip-ride-check", action="store_true", help="skip tools/ride_check.py gate")
    p_run.add_argument("--refresh-live", action="store_true", help="refresh cached live files in ride_check")
    p_run.add_argument("--fetch-register", action="store_true", help="refresh auto-fetchable register inputs (e.g. cn 12306)")

    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
