"""Build the release offline download list (`offline/<data version>.json`, T-8772).

Called by `tools/deploy.py` after uploading trip data and before dropping the staged
copies, so every size and SHA-256 is measured from the exact bytes players fetch and
store on disk.

    python trainworld/tools/offline_list.py build \\
        --version 2027-01-02 --packs <dist/packs> --stage-bin <stage/bin> \\
        --stage-gz <stage/gz> --registry <registry.json> --dest <list.json>

    python trainworld/tools/offline_list.py totals <list.json> sin tor nyc JP

Schema (v1):
  schema         1
  dataVersion    release data version string (e.g. "2027-01-02")
  terrainPrefix  terrain prefix from deploy.py (e.g. "terrain-world/v2")
  reaches        {"nextM": 4500, "nearM": 30000, "outlineM": 80000, "groundM": 40000}
  nearExts       extensions needed from `near` neighbours
  outlineExt     extension needed from `outlines` neighbours (".boundary.geojson")
  layers         present uploaded external layers -> {"date": "...", "uploaded": "..."}
  files          disk path (relative to files/) -> {url, fetch, disk, sha256, gzip?}
                 sha256 and disk are the unpacked bytes stored on disk; fetch is the
                 wire transfer size (gzipped size when gzip is true).
  zones          zone id -> {country, own, next, near, outlines, ground, layers}
  countries      country code -> sorted list of file paths (snapping + railways)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse

from shapely import STRtree
from shapely.affinity import scale
from shapely.geometry import box, shape
from shapely.ops import unary_union

_HERE = Path(__file__).resolve().parent
_TW = _HERE.parent
for _p in (_HERE, _TW / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import progress  # noqa: E402
import shared_lock  # noqa: E402

SCHEMA_VERSION = 1
OWN_EXTS = (".bin", ".boundary.geojson", ".json", ".market.json", ".places.json")
NEAR_EXTS = (".boundary.geojson", ".market.json", ".places.json")
OUTLINE_EXT = ".boundary.geojson"
ZONE_LAYERS = ("map", "hills", "satellite")
COUNTRY_LAYERS = ("railways",)
ALL_LAYERS = ZONE_LAYERS + COUNTRY_LAYERS

_TS_CONST_RE = re.compile(r"^(?:export\s+)?const\s+([A-Z][A-Z0-9_]*)\s*=\s*([0-9_A-Za-z+\s.-]+);", re.M)
_INACTIVE_MULT_RE = re.compile(r"zonesTouching\([^\n]*?(\d+)\s*\*\s*ZONE_REACH_M")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class Reaches(NamedTuple):
    next_m: int
    near_m: int
    outline_m: int
    ground_m: int
    m_per_deg: int


def _parse_ts_constants(path: Path) -> dict[str, float]:
    """Read numeric constants (and simple sums of earlier constants) from a TypeScript file."""
    text = path.read_text(encoding="utf-8")
    values: dict[str, float] = {}
    for name, expr in _TS_CONST_RE.findall(text):
        total = 0.0
        ok = True
        for part in expr.split("+"):
            tok = part.strip()
            if not tok:
                ok = False
                break
            if tok in values:
                total += values[tok]
            else:
                try:
                    total += float(tok.replace("_", ""))
                except ValueError:
                    ok = False
                    break
        if ok:
            values[name] = total
    return values


def read_reaches(tw_root: Path | None = None) -> Reaches:
    """Read reach constants from their TypeScript sources so they cannot drift."""
    root = tw_root or _TW
    src = root / "app" / "src"
    city_reach = _parse_ts_constants(src / "workers" / "cityReach.ts")
    demand_clusters = _parse_ts_constants(src / "workers" / "demandClusters.ts")
    cities = _parse_ts_constants(src / "game" / "cities.ts")
    frame = _parse_ts_constants(src / "game" / "frame.ts")
    for label, table, key in (
        ("cityReach.ts", city_reach, "REACH_M"),
        ("demandClusters.ts", demand_clusters, "MARKET_REACH_M"),
        ("cities.ts", cities, "ZONE_REACH_M"),
        ("frame.ts", frame, "M_PER_DEG"),
    ):
        if key not in table:
            raise ValueError(f"could not read {key} from {label}")
    inactive_src = (src / "workers" / "clockInactive.ts").read_text(encoding="utf-8")
    m = _INACTIVE_MULT_RE.search(inactive_src)
    if not m:
        raise ValueError("could not read outline reach multiplier from clockInactive.ts")
    zone_reach_m = int(round(cities["ZONE_REACH_M"]))
    return Reaches(
        next_m=int(round(city_reach["REACH_M"])),
        near_m=int(round(demand_clusters["MARKET_REACH_M"])),
        outline_m=int(m.group(1)) * zone_reach_m,
        ground_m=zone_reach_m,
        m_per_deg=int(round(frame["M_PER_DEG"])),
    )


def _deploy_constants() -> tuple[str, str]:
    """Read (PUBLIC, TERRAIN_PREFIX) from deploy.py."""
    import deploy

    return deploy.PUBLIC, deploy.TERRAIN_PREFIX


def _max_lat_cos(s: float, n: float) -> float:
    """Cosine at the box's highest latitude, capped at 85 deg, matching cities.ts#widenBox."""
    return math.cos(math.radians(min(85.0, max(abs(s), abs(n)))))


def widen_box(
    bbox: list[float] | tuple[float, float, float, float],
    margin_m: int,
    m_per_deg: int,
) -> tuple[float, float, float, float]:
    """Widen [w, s, e, n] by margin_m metres using the box's highest latitude (cities.ts#widenBox)."""
    w, s, e, n = bbox
    dy = margin_m / m_per_deg
    dx = dy / _max_lat_cos(s, n)
    return (w - dx, s - dy, e + dx, n + dy)


def _sha256_and_size(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _disk_path_from_url(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid file URL: {url!r}")
    return f"{parsed.netloc}{parsed.path}"


def _add_file(
    files: dict[str, dict[str, Any]],
    *,
    path: str,
    url: str,
    fetch: int,
    disk: int,
    sha256: str,
    gzipped: bool = False,
) -> str:
    rel = path.replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        raise ValueError(f"unsafe disk path: {path!r}")
    digest = sha256.lower()
    if not _SHA256_RE.match(digest):
        raise ValueError(f"invalid sha256 for {rel}: {sha256!r}")
    entry: dict[str, Any] = {
        "url": url,
        "fetch": int(fetch),
        "disk": int(disk),
        "sha256": digest,
    }
    if gzipped:
        entry["gzip"] = True
    prev = files.get(rel)
    if prev is not None and prev != entry:
        raise ValueError(f"conflicting entries for {rel}: {prev} vs {entry}")
    files[rel] = entry
    return rel


def _load_shapes(cities: list[dict[str, Any]], packs: Path) -> dict[str, Any]:
    shapes: dict[str, Any] = {}
    for c in cities:
        zid = c["id"]
        bpath = packs / f"{zid}.boundary.geojson"
        doc = json.loads(bpath.read_text(encoding="utf-8"))
        gs = [shape(feat["geometry"]).simplify(0.001) for feat in doc["features"]]
        shapes[zid] = gs[0] if len(gs) == 1 else unary_union([g.buffer(0) for g in gs])
    return shapes


def compute_neighbours(
    cities: list[dict[str, Any]],
    shapes: dict[str, Any],
    *,
    next_m: int,
    near_m: int,
    outline_m: int,
    m_per_deg: int,
) -> dict[str, tuple[list[str], list[str], list[str]]]:
    """For each zone, return (next_ids, near_ids, outline_ids) sorted.

    next: zones within next_m of the zone's footprint (whole pack needed).
    near: zones whose registry box is within near_m of the zone's footprint, excluding self and next.
    outlines: zones whose box widened by outline_m meets this zone's box (clockInactive.ts /
      zonePlace.ts), excluding self, next, and near (.boundary.geojson only).
    """
    ids = [c["id"] for c in cities]
    boxes = [c["box"] for c in cities]
    geom_boxes = [box(*b) for b in boxes]
    tree = STRtree(geom_boxes)
    outline_tree = STRtree([box(*widen_box(b, outline_m, m_per_deg)) for b in boxes])
    out: dict[str, tuple[list[str], list[str], list[str]]] = {}

    for idx, c in enumerate(cities):
        zid = c["id"]
        w, s, e, n = c["box"]
        cos_i = _max_lat_cos(s, n)
        dy = near_m / m_per_deg
        dx = dy / cos_i
        m_deg = next_m / m_per_deg
        m_dx = m_deg / cos_i
        g = shapes[zid]
        nxt: set[str] = set()
        near: set[str] = set()

        for cand in tree.query(box(w - dx, s - dy, e + dx, n + dy)):
            j = int(cand)
            if j == idx:
                continue
            jid = ids[j]
            b = boxes[j]
            if b[0] > e + dx or b[2] < w - dx or b[1] > n + dy or b[3] < s - dy:
                continue
            if g.intersects(box(b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy)):
                near.add(jid)
            if b[0] > e + m_dx or b[2] < w - m_dx or b[1] > n + m_deg or b[3] < s - m_deg:
                continue
            # Use the smaller cosine (higher latitude of the pair) so east-west distance is never overstated.
            cos_pair = min(cos_i, _max_lat_cos(b[1], b[3]))
            if scale(g, cos_pair, 1, origin=(0, 0)).distance(scale(shapes[jid], cos_pair, 1, origin=(0, 0))) <= m_deg:
                nxt.add(jid)

        near -= nxt
        outlines: set[str] = set()
        for cand in outline_tree.query(geom_boxes[idx]):
            j = int(cand)
            if j == idx:
                continue
            jid = ids[j]
            if jid not in nxt and jid not in near:
                outlines.add(jid)

        out[zid] = (sorted(nxt), sorted(near), sorted(outlines))
    return out


def ground_blocks_for_box(
    bbox: list[float] | tuple[float, float, float, float],
    *,
    reach_m: int,
    m_per_deg: int,
) -> list[str]:
    """Degree terrain block filenames (`<la>_<lo>.terrain`) within `reach_m` of `bbox`."""
    w0, s0, e0, n0 = widen_box(bbox, reach_m, m_per_deg)
    la0 = max(-90, math.floor(s0))
    la1 = min(89, math.floor(n0))
    lo0 = math.floor(w0)
    lo1 = math.floor(e0)
    blocks: set[str] = set()
    for la in range(la0, la1 + 1):
        for lo in range(lo0, lo1 + 1):
            wrapped_lo = ((lo + 180) % 360) - 180
            blocks.add(f"{la}_{wrapped_lo}.terrain")
    return sorted(blocks)


def _find_layer_table(layer: str, layers_dir: Path | None, explicit: dict[str, Path]) -> Path | None:
    if layer in explicit:
        p = Path(explicit[layer])
        if not p.is_file():
            raise FileNotFoundError(f"layer {layer!r} table not found: {p}")
        return p
    if layers_dir is None or not layers_dir.is_dir():
        return None
    for cand in (
        layers_dir / f"{layer}.json",
        layers_dir / layer / "manifest.json",
        layers_dir / layer / "report.json",
    ):
        if cand.is_file():
            return cand
    return None


def _layer_uploaded(doc: dict[str, Any]) -> str | None:
    """Return the storage folder string if the layer table marks itself uploaded, else None."""
    val = doc.get("uploaded")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _entry_sizes(entry: dict[str, Any], label: str) -> tuple[int, int]:
    if "disk" in entry:
        disk = int(entry["disk"])
    elif "disk_bytes" in entry:
        disk = int(entry["disk_bytes"])
    elif "size" in entry:
        disk = int(entry["size"])
    else:
        raise ValueError(f"layer entry {label} missing disk/size bytes")
    if "fetch" in entry:
        fetch = int(entry["fetch"])
    elif "fetch_bytes" in entry:
        fetch = int(entry["fetch_bytes"])
    else:
        fetch = disk
    return fetch, disk


def _read_zone_layer(
    layer: str,
    table_path: Path,
    doc: dict[str, Any],
    uploaded: str,
    zone_ids: list[str],
    public: str,
    files: dict[str, dict[str, Any]],
    *,
    quiet: bool = True,
) -> tuple[dict[str, str], dict[str, Any]]:
    table = doc.get("files")
    if not isinstance(table, dict):
        raise ValueError(f"layer {layer!r} table {table_path} has no 'files' mapping")
    missing = [z for z in zone_ids if z not in table]
    if missing:
        preview = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
        raise ValueError(f"layer {layer!r} is missing {len(missing)} zone(s): {preview}")
    folder = uploaded.strip("/")
    date = str(doc.get("date") or "")
    zone_map: dict[str, str] = {}
    for z in zone_ids:
        entry = table[z]
        url = entry.get("url") or f"{public}/{folder}/{z}.sqlite"
        disk_path = entry.get("path") or f"tiles/{layer}/{z}.sqlite"
        fetch, disk = _entry_sizes(entry, f"{layer}/{z}")
        if "sha256" not in entry:
            raise ValueError(f"layer {layer!r} zone {z!r} missing sha256")
        key = _add_file(
            files,
            path=disk_path,
            url=url,
            fetch=fetch,
            disk=disk,
            sha256=entry["sha256"],
            gzipped=bool(entry.get("gzip", False)),
        )
        zone_map[z] = key
    meta: dict[str, Any] = {"uploaded": uploaded}
    if date:
        meta["date"] = date
    world_entry = doc.get("world")
    if world_entry is not None:
        if not isinstance(world_entry, dict):
            raise ValueError(f"layer {layer!r} 'world' entry must be an object")
        w_url = world_entry.get("url") or f"{public}/{folder}/world.sqlite"
        w_path = world_entry.get("path") or f"tiles/{layer}/world.sqlite"
        w_fetch, w_disk = _entry_sizes(world_entry, f"{layer}/world")
        if "sha256" not in world_entry:
            raise ValueError(f"layer {layer!r} 'world' entry missing sha256")
        meta["world"] = _add_file(
            files,
            path=w_path,
            url=w_url,
            fetch=w_fetch,
            disk=w_disk,
            sha256=world_entry["sha256"],
            gzipped=bool(world_entry.get("gzip", False)),
        )
    elif layer in ("map", "satellite") and not quiet:
        print(f"offline_list: layer {layer!r} has no world file (zooms 0-6 missing offline)", flush=True)
    return zone_map, meta


def _read_railways_layer(
    table_path: Path,
    doc: dict[str, Any],
    uploaded: str,
    files: dict[str, dict[str, Any]],
    countries: dict[str, set[str]],
) -> dict[str, Any]:
    table = doc.get("countries") if "countries" in doc else doc.get("files")
    if not isinstance(table, dict):
        raise ValueError(f"layer 'railways' table {table_path} has no 'countries' mapping")
    for cc, entries in sorted(table.items()):
        code = cc.upper()
        for entry in entries:
            url = entry["url"]
            disk_path = entry.get("path") or _disk_path_from_url(url)
            fetch, disk = _entry_sizes(entry, f"railways/{code}")
            if "sha256" not in entry:
                raise ValueError(f"layer 'railways' country {code!r} entry missing sha256")
            key = _add_file(
                files,
                path=disk_path,
                url=url,
                fetch=fetch,
                disk=disk,
                sha256=entry["sha256"],
                gzipped=bool(entry.get("gzip", False)),
            )
            countries.setdefault(code, set()).add(key)
    meta: dict[str, Any] = {"uploaded": uploaded}
    date = str(doc.get("date") or "")
    if date:
        meta["date"] = date
    return meta


def check_layers(
    registry: Path,
    *,
    layers_dir: Path | None = None,
    layer_tables: dict[str, Path] | None = None,
    public: str | None = None,
) -> tuple[list[str], list[str]]:
    """Validate uploaded layer tables against `registry` without needing staged files (for deploy --dry-run).

    Returns (no_table_layers, unuploaded_layers). Raises ValueError on an incomplete or malformed uploaded layer.
    """
    reg_doc = json.loads(Path(registry).read_text(encoding="utf-8"))
    zone_ids = sorted(c["id"] for c in reg_doc["cities"])
    explicit_layers = {k: Path(v) for k, v in (layer_tables or {}).items()}
    default_public, _ = _deploy_constants()
    public_base = (public or default_public).rstrip("/")
    no_table: list[str] = []
    unuploaded: list[str] = []
    scratch_files: dict[str, dict[str, Any]] = {}
    scratch_countries: dict[str, set[str]] = {}

    for layer in ZONE_LAYERS:
        tpath = _find_layer_table(layer, layers_dir, explicit_layers)
        if tpath is None:
            no_table.append(layer)
            continue
        doc = json.loads(tpath.read_text(encoding="utf-8"))
        uploaded = _layer_uploaded(doc)
        if not uploaded:
            unuploaded.append(layer)
            continue
        _read_zone_layer(layer, tpath, doc, uploaded, zone_ids, public_base, scratch_files)

    rail_path = _find_layer_table("railways", layers_dir, explicit_layers)
    if rail_path is None:
        no_table.append("railways")
    else:
        doc = json.loads(rail_path.read_text(encoding="utf-8"))
        uploaded = _layer_uploaded(doc)
        if not uploaded:
            unuploaded.append("railways")
        else:
            _read_railways_layer(rail_path, doc, uploaded, scratch_files, scratch_countries)

    return no_table, unuploaded


def build_manifest(
    *,
    data_version: str,
    packs: Path,
    stage_bin: Path,
    stage_gz: Path,
    registry: Path,
    terrain_dir: Path | None = None,
    layers_dir: Path | None = None,
    layer_tables: dict[str, Path] | None = None,
    public: str | None = None,
    terrain_prefix: str | None = None,
    tw_root: Path | None = None,
    quiet: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Build the offline download manifest and return (manifest_dict, left_out_layers)."""
    packs = Path(packs)
    stage_bin = Path(stage_bin)
    stage_gz = Path(stage_gz)
    registry = Path(registry)
    terrain_dir = Path(terrain_dir) if terrain_dir is not None else packs / "terrain-world"
    explicit_layers = {k: Path(v) for k, v in (layer_tables or {}).items()}
    unknown = sorted(set(explicit_layers) - set(ALL_LAYERS))
    if unknown:
        raise ValueError(f"unknown layer name(s): {', '.join(unknown)}")

    default_public, default_terrain_prefix = _deploy_constants()
    public_base = (public or default_public).rstrip("/")
    t_prefix = (terrain_prefix or default_terrain_prefix).strip("/")
    reaches = read_reaches(tw_root)

    reg_doc = json.loads(registry.read_text(encoding="utf-8"))
    cities = sorted(reg_doc["cities"], key=lambda c: c["id"])
    zone_ids = [c["id"] for c in cities]

    with progress.Progress("offline_list", total=len(cities), every=60) as status:
        if not quiet:
            status.note("loading boundaries")
        shapes = _load_shapes(cities, packs)
        if not quiet:
            status.note("computing neighbours")
        nbrs = compute_neighbours(
            cities,
            shapes,
            next_m=reaches.next_m,
            near_m=reaches.near_m,
            outline_m=reaches.outline_m,
            m_per_deg=reaches.m_per_deg,
        )

        files: dict[str, dict[str, Any]] = {}
        terrain_cache: dict[str, str] = {}
        zones_out: dict[str, dict[str, Any]] = {}
        country_codes: set[str] = set()

        for i, c in enumerate(cities, 1):
            zid = c["id"]
            cc = str(c["country"]).upper()
            country_codes.add(cc)
            own_paths: list[str] = []

            for ext in OWN_EXTS:
                name = f"{zid}{ext}"
                url = f"{public_base}/{data_version}/{name}"
                disk_path = _disk_path_from_url(url)
                if ext == ".bin":
                    src_disk = stage_bin / name
                    if not src_disk.is_file():
                        raise FileNotFoundError(f"missing staged bin file: {src_disk}")
                    sha, disk_size = _sha256_and_size(src_disk)
                    fetch_size = disk_size
                    gzipped = False
                elif ext == ".json":
                    # Header with bin_gz lives in stage/bin, never raw packs/.
                    src_disk = stage_bin / name
                    src_gz = stage_gz / name
                    if not src_disk.is_file():
                        raise FileNotFoundError(f"missing staged header file: {src_disk}")
                    if not src_gz.is_file():
                        raise FileNotFoundError(f"missing staged gzipped file: {src_gz}")
                    raw_header = src_disk.read_bytes()
                    if b'"bin_gz"' not in raw_header:
                        raise ValueError(f"staged header {src_disk} has no bin_gz (expected stage/bin, not raw packs/)")
                    sha = hashlib.sha256(raw_header).hexdigest()
                    disk_size = len(raw_header)
                    fetch_size = src_gz.stat().st_size
                    gzipped = True
                else:
                    src_disk = packs / name
                    src_gz = stage_gz / name
                    if not src_disk.is_file():
                        raise FileNotFoundError(f"missing pack file: {src_disk}")
                    if not src_gz.is_file():
                        raise FileNotFoundError(f"missing staged gzipped file: {src_gz}")
                    sha, disk_size = _sha256_and_size(src_disk)
                    fetch_size = src_gz.stat().st_size
                    gzipped = True
                own_paths.append(
                    _add_file(files, path=disk_path, url=url, fetch=fetch_size, disk=disk_size, sha256=sha, gzipped=gzipped)
                )

            ground_paths: list[str] = []
            for block in ground_blocks_for_box(c["box"], reach_m=reaches.ground_m, m_per_deg=reaches.m_per_deg):
                bpath = terrain_dir / block
                if not bpath.is_file():
                    continue
                if block not in terrain_cache:
                    url = f"{public_base}/{t_prefix}/{block}"
                    sha, size = _sha256_and_size(bpath)
                    terrain_cache[block] = _add_file(
                        files, path=_disk_path_from_url(url), url=url, fetch=size, disk=size, sha256=sha, gzipped=False
                    )
                ground_paths.append(terrain_cache[block])

            nxt, near, outlines = nbrs[zid]
            zones_out[zid] = {
                "country": cc,
                "own": sorted(own_paths),
                "next": nxt,
                "near": near,
                "outlines": outlines,
                "ground": sorted(ground_paths),
                "layers": {},
            }
            status.count = i

    countries_sets: dict[str, set[str]] = {}
    for cc in sorted(country_codes):
        low = cc.lower()
        for ext in (".rgr", ".x.rgr"):
            rel = f"realgraph/{low}{ext}"
            src = packs / "realgraph" / f"{low}{ext}"
            if src.is_file():
                url = f"{public_base}/{data_version}/{rel}"
                sha, size = _sha256_and_size(src)
                key = _add_file(files, path=_disk_path_from_url(url), url=url, fetch=size, disk=size, sha256=sha, gzipped=False)
                countries_sets.setdefault(cc, set()).add(key)

    layers_meta: dict[str, Any] = {}
    no_table_layers: list[str] = []
    unuploaded_layers: list[str] = []

    for layer in ZONE_LAYERS:
        tpath = _find_layer_table(layer, layers_dir, explicit_layers)
        if tpath is None:
            no_table_layers.append(layer)
            continue
        doc = json.loads(tpath.read_text(encoding="utf-8"))
        uploaded = _layer_uploaded(doc)
        if not uploaded:
            unuploaded_layers.append(layer)
            continue
        zone_map, meta = _read_zone_layer(layer, tpath, doc, uploaded, zone_ids, public_base, files, quiet=quiet)
        layers_meta[layer] = meta
        for z, fpath in zone_map.items():
            zones_out[z]["layers"][layer] = fpath

    rail_path = _find_layer_table("railways", layers_dir, explicit_layers)
    if rail_path is None:
        no_table_layers.append("railways")
    else:
        doc = json.loads(rail_path.read_text(encoding="utf-8"))
        uploaded = _layer_uploaded(doc)
        if not uploaded:
            unuploaded_layers.append("railways")
        else:
            layers_meta["railways"] = _read_railways_layer(rail_path, doc, uploaded, files, countries_sets)

    if not quiet:
        if no_table_layers:
            print(f"offline_list: layers left out (no table): {', '.join(no_table_layers)}", flush=True)
        if unuploaded_layers:
            print(f"offline_list: layers packed but not uploaded (left out): {', '.join(unuploaded_layers)}", flush=True)

    left_out = [layer for layer in ALL_LAYERS if layer in no_table_layers or layer in unuploaded_layers]
    countries_out = {cc: sorted(paths) for cc, paths in sorted(countries_sets.items()) if paths}
    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "dataVersion": data_version,
        "terrainPrefix": t_prefix,
        "reaches": {
            "nextM": reaches.next_m,
            "nearM": reaches.near_m,
            "outlineM": reaches.outline_m,
            "groundM": reaches.ground_m,
        },
        "nearExts": list(NEAR_EXTS),
        "outlineExt": OUTLINE_EXT,
        "layers": layers_meta,
        "files": {k: files[k] for k in sorted(files)},
        "zones": zones_out,
        "countries": countries_out,
    }
    return manifest, left_out


def write_manifest(manifest: dict[str, Any], dest: Path, *, gzip_dest: Path | None = None) -> tuple[int, int | None]:
    """Write deterministic JSON (and optional deterministic gzip) atomically. Returns (raw_bytes, gz_bytes)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    shared_lock.write_atomic(dest, raw)
    gz_size: int | None = None
    if gzip_dest is not None:
        gz_path = Path(gzip_dest)
        gz_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
            gz.write(raw)
        gz_bytes = buf.getvalue()
        shared_lock.write_atomic(gz_path, gz_bytes)
        gz_size = len(gz_bytes)
    return len(raw), gz_size


def resolve_place_zones(manifest: dict[str, Any], place: str | list[str]) -> list[str]:
    """Resolve a zone id, 2-letter country code, comma-separated country codes, '*', or list of ids."""
    zones = manifest["zones"]
    if isinstance(place, list):
        return sorted(place)
    if place == "*":
        return sorted(zones)
    if place in zones:
        return [place]
    codes = {c.strip().upper() for c in place.split(",") if c.strip()}
    matched = sorted(z for z, info in zones.items() if info["country"] in codes)
    if not matched:
        raise KeyError(f"unknown place: {place!r}")
    return matched


def place_files(manifest: dict[str, Any], place: str | list[str], *, satellite: bool = False) -> list[str]:
    """Sorted unique disk paths needed for `place`."""
    own_zones = resolve_place_zones(manifest, place)
    zones = manifest["zones"]
    countries = manifest["countries"]
    near_exts = tuple(manifest["nearExts"])
    outline_ext = manifest.get("outlineExt", OUTLINE_EXT)
    layers_meta = manifest.get("layers", {})
    needed: set[str] = set()
    for z in own_zones:
        info = zones[z]
        needed.update(info["own"])
        for nb in info["next"]:
            needed.update(zones[nb]["own"])
        for nb in info["near"]:
            needed.update(p for p in zones[nb]["own"] if p.endswith(near_exts))
        for nb in info.get("outlines", ()):
            needed.update(p for p in zones[nb]["own"] if p.endswith(outline_ext))
        needed.update(info["ground"])
        for layer, p in info.get("layers", {}).items():
            if layer != "satellite" or satellite:
                needed.add(p)
                world_path = layers_meta.get(layer, {}).get("world")
                if world_path:
                    needed.add(world_path)
        needed.update(countries.get(info["country"], ()))
    return sorted(needed)


def place_totals(manifest: dict[str, Any], place: str | list[str], *, satellite: bool = False) -> dict[str, int]:
    """Return {'zones', 'files', 'fetch', 'disk'} for `place`."""
    own_zones = resolve_place_zones(manifest, place)
    paths = place_files(manifest, own_zones, satellite=satellite)
    files = manifest["files"]
    return {
        "zones": len(own_zones),
        "files": len(paths),
        "fetch": sum(files[p]["fetch"] for p in paths),
        "disk": sum(files[p]["disk"] for p in paths),
    }


def _parse_layer_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"expected <layer>=<path>, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    if name not in ALL_LAYERS:
        raise argparse.ArgumentTypeError(f"unknown layer {name!r}; expected one of {', '.join(ALL_LAYERS)}")
    return name, Path(raw_path)


def _read_manifest_file(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or inspect the release offline download list (T-8772).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build offline/<version>.json from a staged release")
    b.add_argument("--version", required=True, help="Release data version (e.g. 2027-01-02)")
    b.add_argument("--packs", required=True, type=Path, help="Build packs/ directory")
    b.add_argument("--stage-bin", required=True, type=Path, help="Staged bin/ directory (from packzip.py)")
    b.add_argument("--stage-gz", required=True, type=Path, help="Staged gz/ directory (from deploy.py)")
    b.add_argument("--registry", required=True, type=Path, help="Path to registry.json")
    b.add_argument("--terrain-dir", type=Path, help="Terrain blocks directory (default: <packs>/terrain-world)")
    b.add_argument("--layers-dir", type=Path, help="Optional folder holding per-layer tables")
    b.add_argument("--layer", action="append", default=[], type=_parse_layer_arg, help="Explicit <layer>=<path> table")
    b.add_argument("--dest", required=True, type=Path, help="Output JSON file path")
    b.add_argument("--gzip-dest", type=Path, help="Optional gzipped JSON file path")
    b.add_argument("--quiet", action="store_true")

    t = sub.add_parser("totals", help="Print file counts and byte totals for places from a built list")
    t.add_argument("list_path", type=Path, help="Path to offline/<version>.json (raw or .gz)")
    t.add_argument("places", nargs="+", help="Zone ids, country codes, or '*'")
    t.add_argument("--satellite", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "build":
        manifest, _ = build_manifest(
            data_version=args.version,
            packs=args.packs,
            stage_bin=args.stage_bin,
            stage_gz=args.stage_gz,
            registry=args.registry,
            terrain_dir=args.terrain_dir,
            layers_dir=args.layers_dir,
            layer_tables=dict(args.layer),
            quiet=args.quiet,
        )
        raw_n, gz_n = write_manifest(manifest, args.dest, gzip_dest=args.gzip_dest)
        if not args.quiet:
            gz_note = f", {gz_n / 1e6:.2f} MB gzipped" if gz_n is not None else ""
            print(
                f"offline_list: {len(manifest['zones'])} zones, {len(manifest['files'])} files -> "
                f"{args.dest} ({raw_n / 1e6:.2f} MB{gz_note})",
                flush=True,
            )
        return 0

    manifest = _read_manifest_file(args.list_path)
    for place in args.places:
        tot = place_totals(manifest, place, satellite=args.satellite)
        print(
            f"{place:12s} zones={tot['zones']:4d}  files={tot['files']:6d}  "
            f"disk={tot['disk'] / 1e6:8.2f} MB  fetch={tot['fetch'] / 1e6:8.2f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
