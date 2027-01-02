"""Offline real-railway and hill layer packer and checker (T-8740).

Landing 1 commands (no network, held files only):
    plan <country or zone>   count hill tiles/bytes and railway files + station plan
    rails <country>          pack a country's real railways (OSM names/places only)
    check <country or zone>  verify packed files against sources and draw comparison PNG
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import hashlib
import io
import json
import math
import pickle
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import shapely
import shapely.affinity
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from shapely.ops import unary_union

_TOOLS_DIR = Path(__file__).resolve().parent
for _p in (_TOOLS_DIR, _TOOLS_DIR.parent / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import progress  # noqa: E402
import shared_lock  # noqa: E402
import twpaths  # noqa: E402

# PMTiles v3 and MVT constants
PMTILES_HEADER_FMT = "<7sB11Q6B4iB2i"
PMTILES_HEADER_SIZE = 127
PMTILES_MAGIC = b"PMTiles"
COMP_NONE = 1
COMP_GZIP = 2
KEEP_TRACK_FIELDS = frozenset({b"k", b"r", b"n", b"x"})
TRACK_LAYER = b"track"

# Station matching & OSM-only refusal constants
SYNTHETIC_ID_FLOOR = -4_000_000_000
MATCH_RADIUS_M = 500.0
_NAME_NORM_RE = re.compile(r"[\s\-‐.·・()（）]")
_INT_KEY_RE = re.compile(r"-?\d+")

# Hill tile planning constants (Landing 2 will fetch these)
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
HILL_MAX_ZOOM = 12
EST_HILL_PACKED_BYTES_PER_TILE = 18_000
EST_HILL_FETCH_BYTES_PER_TILE = 40_000

# Default bbox for Toronto comparison picture when checking CA
TORONTO_BBOX = (-79.62, 43.58, -79.16, 43.82)

OSM_CREDITS = {
    "source": "OpenStreetMap",
    "licence": "ODbL",
    "credit": "© OpenStreetMap contributors, under the Open Database License",
    "link": "https://opendatacommons.org/licenses/odbl/",
    "open_data_note": "Packed railway files stay open with no lock; source extracts are from OpenStreetMap.",
}

OUTLINES_CREDITS = {
    "source": "Natural Earth",
    "licence": "Public Domain",
    "credit": "Region outlines from Natural Earth (public domain).",
    "link": "https://www.naturalearthdata.com/",
}


# ---------------------------------------------------------------------------
# Paths & atomic I/O
# ---------------------------------------------------------------------------

def _default_out_dir(target: str) -> Path:
    label = target.upper() if len(target) == 2 and target.isalpha() else target
    if twpaths.worker_run():
        base = twpaths.scratch(twpaths.worker_tree() or twpaths.tree().parent)
        return base / "offline" / label
    return twpaths.maps() / "artifacts" / "trainworld" / "offline" / label


def _default_noritetsu() -> Path:
    return twpaths.maps() / "noritetsu"


def _default_realgraph() -> Path:
    return twpaths.tree() / "data" / "packs" / "realgraph"


def _newest_frozen() -> Path:
    frozen_root = twpaths.tree() / "data" / "frozen"
    dirs = sorted(p for p in frozen_root.iterdir() if p.is_dir() and (p / "manifest.json").exists())
    if not dirs:
        raise FileNotFoundError(f"No frozen data folder with manifest.json in {frozen_root}")
    return dirs[-1]


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    shared_lock.write_atomic(path, text)


def _update_report(out_dir: Path, section: str, payload: dict[str, Any]) -> None:
    report_path = out_dir / "report.json"
    doc: dict[str, Any] = {}
    if report_path.exists():
        try:
            loaded = _read_json(report_path)
            if isinstance(loaded, dict):
                doc = loaded
        except (OSError, ValueError):
            doc = {}
    doc[section] = payload
    doc["last_command"] = section
    _write_json(report_path, doc)


def _clear_report_sections(out_dir: Path, *sections: str) -> None:
    report_path = out_dir / "report.json"
    if not report_path.exists():
        return
    try:
        loaded = _read_json(report_path)
        doc = loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        doc = {}
    changed = False
    for sec in sections:
        if sec in doc:
            del doc[sec]
            changed = True
    if doc.get("last_command") in sections:
        del doc["last_command"]
        changed = True
    if changed:
        _write_json(report_path, doc)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shared_lock.write_atomic(path, data)


# ---------------------------------------------------------------------------
# Standard-library MVT (Protobuf) & PMTiles v3 reader/writer
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def _encode_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Negative varint: {n}")
    out = bytearray()
    while n > 0x7F:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _pb_fields(buf: bytes | memoryview) -> Iterator[tuple[int, int, Any]]:
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        wire = tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            val = buf[pos : pos + ln]
            pos += ln
        elif wire == 5:
            val = buf[pos : pos + 4]
            pos += 4
        elif wire == 1:
            val = buf[pos : pos + 8]
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield tag >> 3, wire, val


def _pb_bytes(field_no: int, val: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(val)) + val


def _pb_varint(field_no: int, val: int) -> bytes:
    return _encode_varint(field_no << 3) + _encode_varint(val)


def _packed_uints(buf: bytes | memoryview) -> list[int]:
    out: list[int] = []
    pos = 0
    end = len(buf)
    while pos < end:
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def mvt_layers(tile_bytes: bytes) -> dict[bytes, bytes]:
    layers: dict[bytes, bytes] = {}
    for fno, wire, val in _pb_fields(tile_bytes):
        if fno == 3 and wire == 2:
            name = next((bytes(v) for a, w, v in _pb_fields(val) if a == 1 and w == 2), b"")
            layers[name] = bytes(val)
    return layers


def mvt_layer_meta(layer_bytes: bytes) -> tuple[int, int]:
    version = 1
    extent = 4096
    for fno, wire, val in _pb_fields(layer_bytes):
        if fno == 15 and wire == 0:
            version = val
        elif fno == 5 and wire == 0:
            extent = val
    return version, extent


def mvt_features(layer_bytes: bytes) -> list[tuple[int, bytes, dict[bytes, bytes]]]:
    keys: list[bytes] = []
    vals: list[bytes] = []
    raw_feats: list[bytes] = []
    for fno, wire, val in _pb_fields(layer_bytes):
        if fno == 3 and wire == 2:
            keys.append(bytes(val))
        elif fno == 4 and wire == 2:
            vals.append(bytes(val))
        elif fno == 2 and wire == 2:
            raw_feats.append(bytes(val))
    out: list[tuple[int, bytes, dict[bytes, bytes]]] = []
    for feat in raw_feats:
        tags_raw = b""
        geom_type = 0
        geom_raw = b""
        for a, w, v in _pb_fields(feat):
            if a == 2 and w == 2:
                tags_raw = bytes(v)
            elif a == 3 and w == 0:
                geom_type = v
            elif a == 4 and w == 2:
                geom_raw = bytes(v)
        t_ids = _packed_uints(tags_raw)
        props = {keys[a]: vals[b] for a, b in zip(t_ids[::2], t_ids[1::2])}
        out.append((geom_type, geom_raw, props))
    return out


def decode_mvt_value(val_bytes: bytes) -> Any:
    for fno, wire, val in _pb_fields(val_bytes):
        if fno == 1 and wire == 2:
            return bytes(val).decode("utf-8", errors="replace")
        if fno == 2 and wire == 5:
            return struct.unpack("<f", val)[0]
        if fno == 3 and wire == 1:
            return struct.unpack("<d", val)[0]
        if fno in (4, 5) and wire == 0:
            return val
        if fno == 6 and wire == 0:
            return (val >> 1) ^ -(val & 1)
        if fno == 7 and wire == 0:
            return bool(val)
    return None


def decode_mvt_lines(geom_bytes: bytes) -> list[list[tuple[int, int]]]:
    """Decode MVT LineString / MultiLineString command stream into tile-grid polylines."""
    ints = _packed_uints(geom_bytes)
    lines: list[list[tuple[int, int]]] = []
    cur: list[tuple[int, int]] = []
    cx = cy = 0
    i = 0
    n = len(ints)
    while i < n:
        cmd_int = ints[i]
        i += 1
        cmd = cmd_int & 7
        count = cmd_int >> 3
        if cmd == 1:  # MoveTo
            for _ in range(count):
                dx, dy = ints[i], ints[i + 1]
                i += 2
                cx += (dx >> 1) ^ -(dx & 1)
                cy += (dy >> 1) ^ -(dy & 1)
                if cur:
                    lines.append(cur)
                cur = [(cx, cy)]
        elif cmd == 2:  # LineTo
            for _ in range(count):
                dx, dy = ints[i], ints[i + 1]
                i += 2
                cx += (dx >> 1) ^ -(dx & 1)
                cy += (dy >> 1) ^ -(dy & 1)
                cur.append((cx, cy))
        elif cmd == 7:  # ClosePath
            if cur:
                cur.append(cur[0])
    if cur:
        lines.append(cur)
    return lines


def slim_mvt_tile(tile_bytes: bytes) -> bytes | None:
    """Keep only the `track` layer and KEEP_TRACK_FIELDS; copy each feature's shape bytes verbatim."""
    layers = mvt_layers(tile_bytes)
    layer = layers.get(TRACK_LAYER)
    if layer is None:
        return None
    ver, ext = mvt_layer_meta(layer)
    key_map: dict[bytes, int] = {}
    val_map: dict[bytes, int] = {}
    feats_out = bytearray()
    for geom_type, geom_raw, props in mvt_features(layer):
        tags = bytearray()
        for k, v in props.items():
            if k in KEEP_TRACK_FIELDS:
                ki = key_map.setdefault(k, len(key_map))
                vi = val_map.setdefault(v, len(val_map))
                tags += _encode_varint(ki)
                tags += _encode_varint(vi)
        feat = bytearray()
        if tags:
            feat += _pb_bytes(2, bytes(tags))
        feat += _pb_varint(3, geom_type)
        feat += _pb_bytes(4, geom_raw)
        feats_out += _pb_bytes(2, bytes(feat))
    body = bytearray()
    body += _pb_varint(15, ver)
    body += _pb_bytes(1, TRACK_LAYER)
    body += feats_out
    for k in key_map:
        body += _pb_bytes(3, k)
    for v in val_map:
        body += _pb_bytes(4, v)
    body += _pb_varint(5, ext)
    return _pb_bytes(3, bytes(body))


def _decompress(data: bytes, comp: int) -> bytes:
    if comp == COMP_NONE:
        return data
    if comp == COMP_GZIP:
        return gzip.decompress(data)
    raise ValueError(f"Unsupported PMTiles compression: {comp}")


def _compress_gzip(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def _decode_pmtiles_dir(raw: bytes, comp: int) -> list[tuple[int, int, int, int]]:
    b = _decompress(raw, comp)
    n, pos = _read_varint(b, 0)
    cols: list[list[int]] = []
    for _ in range(4):
        col: list[int] = []
        for _ in range(n):
            v, pos = _read_varint(b, pos)
            col.append(v)
        cols.append(col)
    tile_id = 0
    entries: list[tuple[int, int, int, int]] = []
    for k in range(n):
        tile_id += cols[0][k]
        run_len = cols[1][k]
        length = cols[2][k]
        off_raw = cols[3][k]
        offset = (entries[-1][3] + entries[-1][2]) if off_raw == 0 else (off_raw - 1)
        entries.append((tile_id, run_len, length, offset))
    return entries


def _encode_pmtiles_dir(entries: list[tuple[int, int, int, int]]) -> bytes:
    out = bytearray(_encode_varint(len(entries)))
    prev_tid = 0
    for tid, _, _, _ in entries:
        out += _encode_varint(tid - prev_tid)
        prev_tid = tid
    for _, run_len, _, _ in entries:
        out += _encode_varint(run_len)
    for _, _, length, _ in entries:
        out += _encode_varint(length)
    for i, (_, _, _, off) in enumerate(entries):
        if i > 0 and off == entries[i - 1][3] + entries[i - 1][2]:
            out += _encode_varint(0)
        else:
            out += _encode_varint(off + 1)
    return _compress_gzip(bytes(out))


def read_pmtiles_header(f) -> tuple[tuple[Any, ...], dict[str, Any]]:
    f.seek(0)
    raw_h = f.read(PMTILES_HEADER_SIZE)
    if len(raw_h) != PMTILES_HEADER_SIZE:
        raise ValueError("PMTiles file shorter than 127-byte header")
    h = struct.unpack(PMTILES_HEADER_FMT, raw_h)
    if h[0] != PMTILES_MAGIC or h[1] != 3:
        raise ValueError(f"Not a PMTiles v3 archive: magic={h[0]!r}, version={h[1]}")
    f.seek(h[4])
    meta_raw = _decompress(f.read(h[5]), h[14])
    meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}
    return h, meta


def iter_pmtiles(path: Path) -> tuple[tuple[Any, ...], dict[str, Any], Iterator[tuple[int, int, bytes]]]:
    """Open a PMTiles v3 file and return (header, metadata, iterator of (tile_id, run_len, uncompressed_tile_bytes))."""
    f = open(path, "rb")
    try:
        h, meta = read_pmtiles_header(f)
    except Exception:
        f.close()
        raise
    int_comp = h[14]
    tile_comp = h[15]
    leaf_base = h[6]
    data_base = h[8]

    def _walk(off: int, ln: int) -> Iterator[tuple[int, int, bytes]]:
        f.seek(off)
        for tid, run_len, length, rel_off in _decode_pmtiles_dir(f.read(ln), int_comp):
            if run_len == 0:
                yield from _walk(leaf_base + rel_off, length)
            else:
                f.seek(data_base + rel_off)
                yield tid, run_len, _decompress(f.read(length), tile_comp)

    def _gen() -> Iterator[tuple[int, int, bytes]]:
        try:
            yield from _walk(h[2], h[3])
        finally:
            f.close()

    return h, meta, _gen()


def write_pmtiles(path: Path, src_header: tuple[Any, ...], tiles: Iterator[tuple[int, int, bytes]]) -> int:
    """Write a PMTiles v3 archive atomically from (tile_id, run_len, uncompressed_tile_bytes). Returns tile count."""
    entries: list[tuple[int, int, int, int]] = []
    seen: dict[bytes, int] = {}
    data = bytearray()
    n_addressed = 0
    for tid, run_len, raw_tile in tiles:
        comp_tile = _compress_gzip(raw_tile)
        digest = hashlib.sha256(comp_tile).digest()
        n_addressed += run_len
        if digest not in seen:
            seen[digest] = len(data)
            data += comp_tile
        entries.append((tid, run_len, len(comp_tile), seen[digest]))
    root = _encode_pmtiles_dir(entries)
    leaves = bytearray()
    leaf_size = 4096
    while len(root) > 16384 - PMTILES_HEADER_SIZE:
        leaves = bytearray()
        root_entries: list[tuple[int, int, int, int]] = []
        for i in range(0, len(entries), leaf_size):
            chunk = _encode_pmtiles_dir(entries[i : i + leaf_size])
            root_entries.append((entries[i][0], 0, len(chunk), len(leaves)))
            leaves += chunk
        root = _encode_pmtiles_dir(root_entries)
        leaf_size *= 2
    meta_bytes = _compress_gzip(
        json.dumps({"vector_layers": [{"id": "track", "fields": {}}]}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    a = PMTILES_HEADER_SIZE
    b = a + len(root)
    c = b + len(meta_bytes)
    d = c + len(leaves)
    header = struct.pack(
        PMTILES_HEADER_FMT,
        PMTILES_MAGIC,
        3,
        a, len(root),
        b, len(meta_bytes),
        c, len(leaves),
        d, len(data),
        n_addressed,
        len(entries),
        len(seen),
        1,          # clustered
        COMP_GZIP,  # internal_compression
        COMP_GZIP,  # tile_compression
        *src_header[16:],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with shared_lock.staged(path) as part:
        with open(part, "wb") as f:
            f.write(header)
            f.write(root)
            f.write(meta_bytes)
            f.write(leaves)
            f.write(data)
            f.flush()
    return len(entries)


# PMTiles v3 Hilbert curve (z, x, y) <-> tile_id
def _hilbert_rot(n: int, x: int, y: int, rx: int, ry: int) -> tuple[int, int]:
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        return y, x
    return x, y


def zxy_to_tile_id(z: int, x: int, y: int) -> int:
    acc = 0
    for k in range(z):
        acc += 1 << (2 * k)
    n = 1 << z
    d = 0
    s = n >> 1
    cx, cy = x, y
    while s > 0:
        rx = 1 if (cx & s) > 0 else 0
        ry = 1 if (cy & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        cx, cy = _hilbert_rot(s, cx, cy, rx, ry)
        s >>= 1
    return acc + d


def tile_id_to_zxy(tile_id: int) -> tuple[int, int, int]:
    acc = 0
    z = 0
    while True:
        num = 1 << (2 * z)
        if tile_id < acc + num:
            break
        acc += num
        z += 1
    pos = tile_id - acc
    n = 1 << z
    x = y = 0
    t = pos
    s = 1
    while s < n:
        rx = 1 & (t >> 1)
        ry = 1 & (t ^ rx)
        x, y = _hilbert_rot(s, x, y, rx, ry)
        x += s * rx
        y += s * ry
        t >>= 2
        s <<= 1
    return z, x, y


# ---------------------------------------------------------------------------
# OSM-only station matching & refusals
# ---------------------------------------------------------------------------

def _norm_name(s: str | None) -> str:
    return _NAME_NORM_RE.sub("", s or "").casefold()


def is_allowed_osm_stop(osm_id: Any, tags: dict[str, Any]) -> tuple[bool, str]:
    """Return (allowed, refusal_reason) for a stops.pkl entry."""
    if not isinstance(osm_id, int) or isinstance(osm_id, bool):
        return False, "non_int_id"
    if osm_id == 0 or osm_id <= SYNTHETIC_ID_FLOOR:
        return False, "refused_register"
    if "source" in tags:
        return False, "refused_register"
    name = tags.get("name")
    if not isinstance(name, str) or not name.strip():
        return False, "unnamed_osm_stop"
    return True, ""


def _dist_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    kx = 111_320.0 * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return math.hypot((lon1 - lon2) * kx, (lat1 - lat2) * 111_320.0)


def _stop_name_norms(tags: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for k, v in tags.items():
        if "name" in k and isinstance(v, str) and v:
            out.add(_norm_name(v))
    return out


def _nearby_cells(lon: float, lat: float, radius_m: float = MATCH_RADIUS_M) -> Iterator[tuple[int, int]]:
    """Grid cells (0.01 deg) that can hold a point within radius_m of (lon, lat)."""
    gx = int(math.floor(lon * 100.0))
    gy = int(math.floor(lat * 100.0))
    dy_cells = max(1, int(math.ceil(radius_m / (111_320.0 * 0.01))))
    cos_lat = max(0.05, math.cos(math.radians(lat)))
    dx_cells = max(1, int(math.ceil(radius_m / (111_320.0 * cos_lat * 0.01))))
    for dx in range(-dx_cells, dx_cells + 1):
        for dy in range(-dy_cells, dy_cells + 1):
            yield gx + dx, gy + dy


def pack_stations_from_stops(
    pub_stations: dict[str, dict[str, Any]],
    stops: dict[Any, tuple[dict[str, Any], float, float]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Match published stations to allowed OSM stops within 500 m.

    Returns (packed_stations_dict, stats_dict).
    """
    allowed: dict[int, tuple[dict[str, Any], float, float]] = {}
    refused_stops: dict[int, tuple[str, float, float]] = {}
    grid_allowed: dict[tuple[int, int], list[tuple[int, float, float, dict[str, Any], set[str]]]] = collections.defaultdict(list)
    grid_refused: dict[tuple[int, int], list[tuple[str, float, float]]] = collections.defaultdict(list)

    for osm_id, (tags, lon, lat) in stops.items():
        ok, why = is_allowed_osm_stop(osm_id, tags)
        gx, gy = int(math.floor(lon * 100.0)), int(math.floor(lat * 100.0))
        if ok:
            allowed[osm_id] = (tags, float(lon), float(lat))
            grid_allowed[(gx, gy)].append((osm_id, float(lon), float(lat), tags, _stop_name_norms(tags)))
        else:
            refused_stops[osm_id] = (why, float(lon), float(lat))
            grid_refused[(gx, gy)].append((why, float(lon), float(lat)))

    left_out: collections.Counter[str] = collections.Counter()
    matched_lines: dict[int, set[str]] = collections.defaultdict(set)
    match_count: collections.Counter[int] = collections.Counter()
    total_pub = 0
    same_name = 0
    other_name = 0

    for pub_key in sorted(pub_stations):
        entry = pub_stations[pub_key]
        if entry.get("j"):
            left_out["junction"] += 1
            continue
        total_pub += 1
        px, py = float(entry["x"]), float(entry["y"])
        pub_norm = _norm_name(entry.get("n"))
        hit: int | None = None

        if _INT_KEY_RE.fullmatch(pub_key):
            cand_id = int(pub_key)
            if cand_id in allowed:
                _, sx, sy = allowed[cand_id]
                if _dist_m(px, py, sx, sy) <= MATCH_RADIUS_M:
                    hit = cand_id

        if hit is None:
            best: tuple[int, float, int] | None = None
            for cell in _nearby_cells(px, py):
                for sid, sx, sy, _stags, snorms in grid_allowed.get(cell, ()):
                    d = _dist_m(px, py, sx, sy)
                    if d <= MATCH_RADIUS_M:
                        mismatch = 0 if (pub_norm and pub_norm in snorms) else 1
                        cand = (mismatch, d, sid)
                        if best is None or cand < best:
                            best = cand
            if best is not None:
                hit = best[2]

        if hit is None:
            # Classify why no allowed OSM stop matched within 500 m.
            near_reasons: set[str] = set()
            for cell in _nearby_cells(px, py):
                for why, sx, sy in grid_refused.get(cell, ()):
                    if _dist_m(px, py, sx, sy) <= MATCH_RADIUS_M:
                        near_reasons.add(why)
            if "refused_register" in near_reasons:
                left_out["refused_register"] += 1
            elif "unnamed_osm_stop" in near_reasons:
                left_out["unnamed_osm_stop"] += 1
            else:
                left_out["no_osm_stop_within_500m"] += 1
            continue

        match_count[hit] += 1
        for lid in entry.get("l") or ():
            matched_lines[hit].add(str(lid))
        stags = allowed[hit][0]
        if pub_norm and pub_norm in _stop_name_norms(stags):
            same_name += 1
        else:
            other_name += 1

    packed: dict[str, dict[str, Any]] = {}
    for sid in sorted(matched_lines):
        tags, sx, sy = allowed[sid]
        name = str(tags["name"])
        name_en = str(tags.get("name:en") or "")
        packed[str(sid)] = {
            "n": name,
            "e": name_en,
            "x": round(sx, 5),
            "y": round(sy, 5),
            "l": sorted(matched_lines[sid]),
        }

    merged = sum(c - 1 for c in match_count.values())
    stats = {
        "published_entries": len(pub_stations),
        "published_non_junction": total_pub,
        "matched_published": sum(match_count.values()),
        "packed_stations": len(packed),
        "merged_same_stop": merged,
        "same_name": same_name,
        "other_name": other_name,
        "left_out_total": sum(left_out.values()),
        "left_out_non_junction": sum(v for k, v in left_out.items() if k != "junction"),
        "left_out_by_reason": dict(sorted(left_out.items())),
        "allowed_osm_stops": len(allowed),
        "refused_stops_in_pkl": len(refused_stops),
    }
    return packed, stats


# ---------------------------------------------------------------------------
# Zone geometry & hill tile planning (zoom 0..12, zone + 10 km ring)
# ---------------------------------------------------------------------------

def _tile_y(lat: float, z: int) -> float:
    r = math.radians(max(-85.05112878, min(85.05112878, lat)))
    return (1.0 - math.asinh(math.tan(r)) / math.pi) / 2.0 * (1 << z)


def _tile_lat(y: int, z: int) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / (1 << z)))))


def _tiles_touching(geom, z: int) -> set[tuple[int, int]]:
    w, s, e, n = geom.bounds
    scale = 1 << z
    x0 = max(0, min(scale - 1, int(math.floor((w + 180.0) / 360.0 * scale))))
    x1 = max(0, min(scale - 1, int(math.floor((e + 180.0) / 360.0 * scale))))
    y0 = max(0, min(scale - 1, int(math.floor(_tile_y(n, z)))))
    y1 = max(0, min(scale - 1, int(math.floor(_tile_y(s, z)))))
    coords = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    if not coords:
        return set()
    xs = np.array([c[0] for c in coords], dtype=float)
    ys = np.array([c[1] for c in coords], dtype=float)
    boxes = shapely.box(
        xs / scale * 360.0 - 180.0,
        np.array([_tile_lat(int(y) + 1, z) for y in ys]),
        (xs + 1.0) / scale * 360.0 - 180.0,
        np.array([_tile_lat(int(y), z) for y in ys]),
    )
    shapely.prepare(geom)
    hits = shapely.intersects(geom, boxes)
    return {t for t, hit in zip(coords, hits) if hit}


def _zone_polygon(rings_encoded: list[list[int]], q: float):
    polys = [
        Polygon(np.c_[np.cumsum(np.array(r[0::2], float)) / q, np.cumsum(np.array(r[1::2], float)) / q]).buffer(0)
        for r in rings_encoded
        if len(r) > 6
    ]
    return unary_union(polys) if polys else Polygon()


def _resolve_target(target: str, registry_path: Path | None, outlines_path: Path | None) -> tuple[str, list[str], dict[str, Any]]:
    """Resolve a country code (e.g. SG, CA) or zone id (e.g. ca-toronto) into (cc_lower, zone_ids, ctx)."""
    if registry_path is None or outlines_path is None:
        frozen = _newest_frozen()
        registry_path = registry_path or (frozen / "game" / "registry.json")
        outlines_path = outlines_path or (frozen / "packs" / "outlines.json")
    outlines = _read_json(outlines_path)
    cities = _read_json(registry_path)["cities"]
    zones_map = outlines["zones"]
    by_id = {c["id"]: c for c in cities if c["id"] in zones_map}

    if target in by_id:
        cc = str(by_id[target].get("country", "")).lower()
        return cc, [target], {"outlines": outlines, "by_id": by_id}
    cc_up = target.upper()
    zids = [c["id"] for c in cities if c["id"] in zones_map and str(c.get("country", "")).upper() == cc_up]
    return target.lower(), zids, {"outlines": outlines, "by_id": by_id}


def plan_hill_tiles(zone_ids: list[str], outlines: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Count zoom 0..12 hill tiles per zone (zone + 10 km ring where no other zone lies)."""
    q = outlines["q"]
    zones_map = outlines["zones"]
    poly_cache: dict[str, Any] = {}

    def get_poly(zid: str):
        if zid not in poly_cache:
            poly_cache[zid] = _zone_polygon(zones_map[zid], q)
        return poly_cache[zid]

    per_zone: dict[str, dict[str, Any]] = {}
    unique_by_z: dict[int, set[tuple[int, int]]] = collections.defaultdict(set)
    total_in_files = 0

    for zid in zone_ids:
        zp = get_poly(zid)
        if zp.is_empty:
            continue
        z_cos = max(0.05, math.cos(math.radians(0.5 * (zp.bounds[1] + zp.bounds[3]))))
        rg = shapely.affinity.scale(
            shapely.affinity.scale(zp, z_cos, 1.0, origin=(0, 0)).buffer(10.0 / 111.32),
            1.0 / z_cos,
            1.0,
            origin=(0, 0),
        )
        rbb = rg.bounds
        others = [
            get_poly(j)
            for j, c in by_id.items()
            if j != zid
            and c.get("box")
            and c["box"][0] < rbb[2]
            and c["box"][2] > rbb[0]
            and c["box"][1] < rbb[3]
            and c["box"][3] > rbb[1]
        ]
        need = zp.union(rg.difference(unary_union(others))) if others else rg
        z_counts: dict[str, int] = {}
        z_total = 0
        for z in range(0, HILL_MAX_ZOOM + 1):
            ts = _tiles_touching(need, z)
            z_counts[str(z)] = len(ts)
            z_total += len(ts)
            unique_by_z[z] |= ts
        total_in_files += z_total
        per_zone[zid] = {
            "tiles": z_total,
            "by_zoom": z_counts,
            "bounds": [round(v, 5) for v in need.bounds],
            "est_packed_bytes": z_total * EST_HILL_PACKED_BYTES_PER_TILE,
        }

    unique_total = sum(len(ts) for ts in unique_by_z.values())
    return {
        "url_template": TERRARIUM_URL,
        "zoom_range": [0, HILL_MAX_ZOOM],
        "zone_count": len(per_zone),
        "tiles_in_files": total_in_files,
        "unique_tiles": unique_total,
        "unique_by_zoom": {str(z): len(unique_by_z[z]) for z in range(0, HILL_MAX_ZOOM + 1)},
        "est_packed_bytes": total_in_files * EST_HILL_PACKED_BYTES_PER_TILE,
        "est_fetch_bytes": unique_total * EST_HILL_FETCH_BYTES_PER_TILE,
        "zones": per_zone,
    }


# ---------------------------------------------------------------------------
# Subcommand: plan
# ---------------------------------------------------------------------------

def cmd_plan(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    target = args.target
    out_dir = Path(args.out) if args.out else _default_out_dir(target)
    noritetsu = Path(args.noritetsu) if args.noritetsu else _default_noritetsu()
    realgraph = Path(args.realgraph) if args.realgraph else _default_realgraph()
    outlines_p = Path(args.outlines) if args.outlines else None
    registry_p = Path(args.registry) if args.registry else None

    cc, zone_ids, ctx = _resolve_target(target, registry_p, outlines_p)
    print(f"plan {target} (country={cc.upper()}, {len(zone_ids)} zones) -> {out_dir}", flush=True)

    hills_plan = plan_hill_tiles(zone_ids, ctx["outlines"], ctx["by_id"])

    # Railway files & station matching plan
    src_pmtiles = noritetsu / "dist" / "data" / f"{cc}.pmtiles"
    src_stations = noritetsu / "dist" / "data" / cc / "stations.json"
    src_lines = noritetsu / "dist" / "data" / cc / "lines.json"
    src_regions = noritetsu / "dist" / "regions.json"
    src_stops = noritetsu / "data" / "proc" / cc / "stops.pkl"
    src_rgr = realgraph / f"{cc}.rgr"
    src_rgr_idx = realgraph / "index.json"

    rail_files = {}
    for key, p in (
        ("track_pmtiles", src_pmtiles),
        ("stations_json", src_stations),
        ("lines_json", src_lines),
        ("regions_json", src_regions),
        ("stops_pkl", src_stops),
        ("realgraph_rgr", src_rgr),
        ("realgraph_index", src_rgr_idx),
    ):
        rail_files[key] = {
            "path": str(p),
            "exists": p.exists(),
            "bytes": p.stat().st_size if p.exists() else 0,
        }

    station_stats: dict[str, Any]
    if not src_stops.exists():
        station_stats = {"error": f"Missing stops.pkl: {src_stops}"}
    elif not src_stations.exists():
        station_stats = {"error": f"Missing stations.json: {src_stations}"}
    else:
        pub = _read_json(src_stations)["stations"]
        with open(src_stops, "rb") as f:
            stops = pickle.load(f)
        _, station_stats = pack_stations_from_stops(pub, stops)

    elapsed = round(time.monotonic() - t0, 3)
    plan_doc = {
        "target": target,
        "country": cc.upper(),
        "date": datetime.date.today().isoformat(),
        "seconds": elapsed,
        "hills": hills_plan,
        "railways": {
            "region": cc,
            "sources": rail_files,
            "web_base": "https://data.anita.garden/noritetsu/",
            "outputs": [
                "rails/data.anita.garden/noritetsu/regions.json",
                f"rails/data.anita.garden/noritetsu/data/{cc}.pmtiles",
                f"rails/data.anita.garden/noritetsu/data/{cc}/stations.json",
                f"rails/data.anita.garden/noritetsu/data/{cc}/lines.json",
                "rails/realgraph/index.json",
                f"rails/realgraph/{cc}.rgr",
            ],
            "stations": station_stats,
        },
    }
    _write_json(out_dir / "plan.json", plan_doc)
    _update_report(out_dir, "plan", {"target": target, "seconds": elapsed, "hills": {k: v for k, v in hills_plan.items() if k != "zones"}, "stations": station_stats})

    print(
        f"  hills: {hills_plan['zone_count']} zones, {hills_plan['tiles_in_files']} tiles in files "
        f"({hills_plan['unique_tiles']} unique), est packed {hills_plan['est_packed_bytes'] / 1e6:.2f} MB",
        flush=True,
    )
    if "error" in station_stats:
        print(f"  stations: ERROR {station_stats['error']}", flush=True)
    else:
        print(
            f"  stations: {station_stats['packed_stations']} packed "
            f"(from {station_stats['published_non_junction']} non-junction, "
            f"merged {station_stats['merged_same_stop']}, other_name {station_stats['other_name']}), "
            f"left out: {station_stats['left_out_by_reason']}",
            flush=True,
        )
    print(f"plan {target} done in {elapsed:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# Subcommand: rails
# ---------------------------------------------------------------------------

def cmd_rails(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    target = args.target
    cc = target.lower()
    if len(cc) != 2 or not cc.isalpha():
        raise SystemExit(f"rails expects a 2-letter country code, got {target!r}")
    out_dir = Path(args.out) if args.out else _default_out_dir(target)
    noritetsu = Path(args.noritetsu) if args.noritetsu else _default_noritetsu()
    realgraph = Path(args.realgraph) if args.realgraph else _default_realgraph()

    src_pmtiles = noritetsu / "dist" / "data" / f"{cc}.pmtiles"
    src_stations = noritetsu / "dist" / "data" / cc / "stations.json"
    src_lines = noritetsu / "dist" / "data" / cc / "lines.json"
    src_regions = noritetsu / "dist" / "regions.json"
    src_stops = noritetsu / "data" / "proc" / cc / "stops.pkl"
    src_rgr = realgraph / f"{cc}.rgr"
    src_rgr_idx = realgraph / "index.json"

    # Explicit refusal: no stops.pkl -> stop with error, never fall back to published stations.
    if not src_stops.exists():
        raise FileNotFoundError(f"Refused: missing OSM stops file {src_stops} (never falls back to published stations)")
    for req_p in (src_pmtiles, src_stations, src_lines, src_regions, src_rgr, src_rgr_idx):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required held source file: {req_p}")

    print(f"rails {cc.upper()} -> {out_dir}", flush=True)
    # Clear any earlier rails/check verdicts before writing the first file so a stopped rerun never looks checked.
    _clear_report_sections(out_dir, "rails", "check")
    rails_nor = out_dir / "rails" / "data.anita.garden" / "noritetsu"
    rails_rgr = out_dir / "rails" / "realgraph"

    # 1. Slim track PMTiles
    t_track0 = time.monotonic()
    src_h, _src_meta, tile_iter = iter_pmtiles(src_pmtiles)
    kept_tiles = 0
    dropped_tiles = 0

    def _slim_gen() -> Iterator[tuple[int, int, bytes]]:
        nonlocal kept_tiles, dropped_tiles
        for tid, run_len, raw_tile in tile_iter:
            slimmed = slim_mvt_tile(raw_tile)
            if slimmed is not None:
                kept_tiles += 1
                yield tid, run_len, slimmed
            else:
                dropped_tiles += 1

    dst_pmtiles = rails_nor / "data" / f"{cc}.pmtiles"
    write_pmtiles(dst_pmtiles, src_h, _slim_gen())
    t_track = round(time.monotonic() - t_track0, 2)
    print(
        f"  track: {kept_tiles} tiles ({dropped_tiles} dropped), "
        f"{src_pmtiles.stat().st_size / 1e6:.2f} -> {dst_pmtiles.stat().st_size / 1e6:.2f} MB ({t_track:.2f}s)",
        flush=True,
    )

    # 2. Stations (OSM-only)
    pub_stations = _read_json(src_stations)["stations"]
    with open(src_stops, "rb") as f:
        stops = pickle.load(f)
    packed_stations, station_stats = pack_stations_from_stops(pub_stations, stops)
    dst_stations = rails_nor / "data" / cc / "stations.json"
    _write_json(dst_stations, {"region": cc, "stations": packed_stations}, compact=True)
    print(
        f"  stations: {station_stats['packed_stations']} packed "
        f"(left out: {station_stats['left_out_by_reason']}), "
        f"{src_stations.stat().st_size / 1e6:.2f} -> {dst_stations.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )

    # 3. Lines (id and kind only)
    src_lines_doc = _read_json(src_lines)
    packed_lines = [{"id": str(l["id"]), "kind": str(l.get("kind", ""))} for l in src_lines_doc.get("lines", [])]
    dst_lines = rails_nor / "data" / cc / "lines.json"
    _write_json(dst_lines, {"region": cc, "lines": packed_lines}, compact=True)

    # 4. regions.json (parts only for all regions)
    src_regions_doc = _read_json(src_regions)
    packed_regions = {r_cc: {"parts": r["parts"]} for r_cc, r in sorted(src_regions_doc["regions"].items())}
    dst_regions = rails_nor / "regions.json"
    _write_json(dst_regions, {"regions": packed_regions}, compact=True)

    # 5. Snapping (.rgr and index.json copied whole)
    dst_rgr = rails_rgr / f"{cc}.rgr"
    dst_rgr_idx = rails_rgr / "index.json"
    _write_bytes(dst_rgr, src_rgr.read_bytes())
    _write_bytes(dst_rgr_idx, src_rgr_idx.read_bytes())

    # 6. Credits & report
    _write_json(out_dir / "credits.json", {"railways": OSM_CREDITS, "outlines": OUTLINES_CREDITS})

    sizes = {
        "track_src_bytes": src_pmtiles.stat().st_size,
        "track_packed_bytes": dst_pmtiles.stat().st_size,
        "stations_src_bytes": src_stations.stat().st_size,
        "stations_packed_bytes": dst_stations.stat().st_size,
        "lines_src_bytes": src_lines.stat().st_size,
        "lines_packed_bytes": dst_lines.stat().st_size,
        "regions_packed_bytes": dst_regions.stat().st_size,
        "rgr_bytes": dst_rgr.stat().st_size,
        "rgr_index_bytes": dst_rgr_idx.stat().st_size,
    }
    sizes["total_packed_bytes"] = (
        sizes["track_packed_bytes"]
        + sizes["stations_packed_bytes"]
        + sizes["lines_packed_bytes"]
        + sizes["regions_packed_bytes"]
        + sizes["rgr_bytes"]
        + sizes["rgr_index_bytes"]
    )
    elapsed = round(time.monotonic() - t0, 3)
    report = {
        "command": "rails",
        "country": cc.upper(),
        "date": datetime.date.today().isoformat(),
        "seconds": elapsed,
        "track_tiles_kept": kept_tiles,
        "track_tiles_dropped": dropped_tiles,
        "stations": station_stats,
        "sizes": sizes,
    }
    _update_report(out_dir, "rails", report)
    print(
        f"rails {cc.upper()} done in {elapsed:.2f}s: total packed {sizes['total_packed_bytes'] / 1e6:.2f} MB",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Comparison picture (drawn by check from source vs packed files)
# ---------------------------------------------------------------------------

def _lonlat_to_merc(lon: float, lat: float) -> tuple[float, float]:
    x = (lon + 180.0) / 360.0
    lat_r = math.radians(max(-85.05112878, min(85.05112878, lat)))
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0
    return x, y


def _collect_track_lines_in_bbox(
    pmtiles_path: Path, bbox: tuple[float, float, float, float], target_z: int
) -> list[tuple[str, int, list[tuple[float, float]]]]:
    """Read track polylines in normalized Web Mercator [0,1]x[0,1] coords for tiles intersecting bbox at target_z."""
    w, s, e, n = bbox
    h, _meta, tile_iter = iter_pmtiles(pmtiles_path)
    z = max(h[17], min(h[18], target_z))
    scale = 1 << z
    x0 = max(0, min(scale - 1, int(math.floor((w + 180.0) / 360.0 * scale))))
    x1 = max(0, min(scale - 1, int(math.floor((e + 180.0) / 360.0 * scale))))
    y0 = max(0, min(scale - 1, int(math.floor(_tile_y(n, z)))))
    y1 = max(0, min(scale - 1, int(math.floor(_tile_y(s, z)))))
    wanted: dict[int, tuple[int, int]] = {
        zxy_to_tile_id(z, tx, ty): (tx, ty)
        for tx in range(x0, x1 + 1)
        for ty in range(y0, y1 + 1)
    }
    lines_out: list[tuple[str, int, list[tuple[float, float]]]] = []
    for tid, run_len, raw_tile in tile_iter:
        for t in range(tid, tid + run_len):
            if t not in wanted:
                continue
            tx, ty = wanted[t]
            layer = mvt_layers(raw_tile).get(TRACK_LAYER)
            if layer is None:
                continue
            _ver, ext = mvt_layer_meta(layer)
            for geom_type, geom_raw, props in mvt_features(layer):
                if geom_type != 2:  # LineString
                    continue
                k_val = decode_mvt_value(props[b"k"]) if b"k" in props else ""
                r_val = decode_mvt_value(props[b"r"]) if b"r" in props else 1
                for poly in decode_mvt_lines(geom_raw):
                    if len(poly) < 2:
                        continue
                    pts = [((tx + px / ext) / scale, (ty + py / ext) / scale) for px, py in poly]
                    lines_out.append((str(k_val), int(r_val) if isinstance(r_val, int) else 1, pts))
    return lines_out


def draw_comparison_png(
    out_path: Path,
    src_pmtiles: Path,
    dst_pmtiles: Path,
    src_stations_path: Path,
    dst_stations_path: Path,
    bbox: tuple[float, float, float, float],
    title: str,
) -> dict[str, int]:
    """Draw side-by-side comparison PNG of today's vs packed track and stations."""
    w, s, e, n = bbox
    mx0, my0 = _lonlat_to_merc(w, n)
    mx1, my1 = _lonlat_to_merc(e, s)
    panel_w, panel_h = 720, 560
    pad_top, pad_bot, gap = 40, 28, 16
    img_w = panel_w * 2 + gap
    img_h = panel_h + pad_top + pad_bot

    sx = panel_w / max(1e-9, mx1 - mx0)
    sy = panel_h / max(1e-9, my1 - my0)
    sc = min(sx, sy)
    ox = (panel_w - (mx1 - mx0) * sc) * 0.5
    oy = (panel_h - (my1 - my0) * sc) * 0.5

    def to_px(mx: float, my: float) -> tuple[float, float]:
        return ox + (mx - mx0) * sc, oy + (my - my0) * sc

    src_lines = _collect_track_lines_in_bbox(src_pmtiles, bbox, target_z=11)
    dst_lines = _collect_track_lines_in_bbox(dst_pmtiles, bbox, target_z=11)
    src_st = [
        st for st in _read_json(src_stations_path)["stations"].values()
        if not st.get("j") and w <= st["x"] <= e and s <= st["y"] <= n
    ]
    dst_st = [
        st for st in _read_json(dst_stations_path)["stations"].values()
        if w <= st["x"] <= e and s <= st["y"] <= n
    ]

    img = Image.new("RGB", (img_w, img_h), (248, 249, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img_w, pad_top], fill=(236, 239, 242))
    draw.rectangle([panel_w, 0, panel_w + gap, img_h], fill=(220, 224, 228))

    def _line_style(k: str, r: int) -> tuple[tuple[int, int, int], int]:
        if k == "subway":
            return (142, 68, 173), 2
        if k == "rail" and r == 0:
            return (36, 98, 168), 2
        if k in ("rail", "light_rail"):
            return (92, 134, 176), 1
        return (168, 176, 184), 1

    def _render_panel(x_off: int, label: str, lines, stations) -> None:
        draw.text((x_off + 12, 12), f"{title} - {label} ({len(lines)} segs, {len(stations)} stations)", fill=(25, 30, 36))
        panel = Image.new("RGB", (panel_w, panel_h), (248, 249, 250))
        pdraw = ImageDraw.Draw(panel)
        for k, r, pts in lines:
            col, width = _line_style(k, r)
            px_pts = [to_px(mx, my) for mx, my in pts]
            pdraw.line(px_pts, fill=col, width=width)
        for st in stations:
            mx, my = _lonlat_to_merc(float(st["x"]), float(st["y"]))
            px, py = to_px(mx, my)
            pdraw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(214, 48, 49), outline=(255, 255, 255))
        img.paste(panel, (x_off, pad_top))

    _render_panel(0, "Today (online)", src_lines, src_st)
    _render_panel(panel_w + gap, "Packed (OSM only)", dst_lines, dst_st)
    draw.text(
        (12, img_h - 20),
        "Purple: subway | Blue: main rail | Grey: tram/other | Red dots: stations",
        fill=(80, 88, 96),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    _write_bytes(out_path, buf.getvalue())
    return {
        "src_segments": len(src_lines),
        "packed_segments": len(dst_lines),
        "src_stations_in_view": len(src_st),
        "packed_stations_in_view": len(dst_st),
    }


# ---------------------------------------------------------------------------
# Subcommand: check
# ---------------------------------------------------------------------------

def _verify_rails(
    cc: str,
    out_dir: Path,
    noritetsu: Path,
    realgraph: Path,
    bbox: tuple[float, float, float, float] | None,
) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    rails_nor = out_dir / "rails" / "data.anita.garden" / "noritetsu"
    rails_rgr = out_dir / "rails" / "realgraph"

    src_pmtiles = noritetsu / "dist" / "data" / f"{cc}.pmtiles"
    dst_pmtiles = rails_nor / "data" / f"{cc}.pmtiles"
    src_stations = noritetsu / "dist" / "data" / cc / "stations.json"
    dst_stations = rails_nor / "data" / cc / "stations.json"
    src_lines = noritetsu / "dist" / "data" / cc / "lines.json"
    dst_lines = rails_nor / "data" / cc / "lines.json"
    src_regions = noritetsu / "dist" / "regions.json"
    dst_regions = rails_nor / "regions.json"
    src_stops = noritetsu / "data" / "proc" / cc / "stops.pkl"
    src_rgr = realgraph / f"{cc}.rgr"
    dst_rgr = rails_rgr / f"{cc}.rgr"
    src_rgr_idx = realgraph / "index.json"
    dst_rgr_idx = rails_rgr / "index.json"

    for p in (dst_pmtiles, dst_stations, dst_lines, dst_regions, dst_rgr, dst_rgr_idx, out_dir / "credits.json"):
        if not p.exists():
            errors.append(f"missing output file: {p}")
    if errors:
        return False, {"errors": errors}

    # 1. Track PMTiles: piece-by-piece against source
    src_h, _src_meta, src_iter = iter_pmtiles(src_pmtiles)
    dst_h, dst_meta, dst_iter = iter_pmtiles(dst_pmtiles)

    if dst_meta != {"vector_layers": [{"id": "track", "fields": {}}]}:
        errors.append(f"unexpected PMTiles metadata: {dst_meta!r}")
    if dst_h[16:] != src_h[16:]:
        errors.append(f"PMTiles header bounds/zooms mismatch: {dst_h[16:]} != {src_h[16:]}")

    expected_tiles: dict[tuple[int, int], bytes] = {}
    for tid, run_len, raw_tile in src_iter:
        if TRACK_LAYER in mvt_layers(raw_tile):
            expected_tiles[(tid, run_len)] = raw_tile

    checked_tiles = 0
    checked_features = 0
    seen_keys: set[tuple[int, int]] = set()
    for tid, run_len, dst_raw in dst_iter:
        key = (tid, run_len)
        seen_keys.add(key)
        src_raw = expected_tiles.get(key)
        if src_raw is None:
            errors.append(f"extra tile in packed PMTiles: {key}")
            continue
        dst_layers = mvt_layers(dst_raw)
        if set(dst_layers.keys()) != {TRACK_LAYER}:
            errors.append(f"tile {key} has unexpected layers: {sorted(dst_layers.keys())}")
            continue
        src_layer = mvt_layers(src_raw)[TRACK_LAYER]
        dst_layer = dst_layers[TRACK_LAYER]
        if mvt_layer_meta(src_layer) != mvt_layer_meta(dst_layer):
            errors.append(f"tile {key} version/extent mismatch")
            continue
        src_feats = mvt_features(src_layer)
        dst_feats = mvt_features(dst_layer)
        if len(src_feats) != len(dst_feats):
            errors.append(f"tile {key} feature count {len(dst_feats)} != {len(src_feats)}")
            continue
        for idx, ((st, sg, sp), (dt, dg, dp)) in enumerate(zip(src_feats, dst_feats)):
            want_props = {k: v for k, v in sp.items() if k in KEEP_TRACK_FIELDS}
            if st != dt or sg != dg or dp != want_props:
                errors.append(f"tile {key} feature {idx} mismatch (type/shape/fields)")
                break
        checked_tiles += 1
        checked_features += len(dst_feats)

    missing_tiles = set(expected_tiles.keys()) - seen_keys
    if missing_tiles:
        errors.append(f"{len(missing_tiles)} source track tiles missing from packed PMTiles")

    # 2. Stations: rebuild from stops.pkl + published stations and require exact equality,
    #    plus the independent allowed-stop licence check on every packed entry.
    if not src_stops.exists():
        errors.append(f"missing stops.pkl for verification: {src_stops}")
    elif not src_stations.exists():
        errors.append(f"missing published stations.json for verification: {src_stations}")
    else:
        with open(src_stops, "rb") as f:
            stops = pickle.load(f)
        pub_stations = _read_json(src_stations)["stations"]
        expected_stations, _ = pack_stations_from_stops(pub_stations, stops)
        dst_st_doc = _read_json(dst_stations)
        dst_st_map = dst_st_doc.get("stations", {})
        if dst_st_doc.get("region") != cc:
            errors.append(f"stations.json region {dst_st_doc.get('region')!r} != {cc!r}")
        if dst_st_map != expected_stations:
            missing_st = set(expected_stations) - set(dst_st_map)
            extra_st = set(dst_st_map) - set(expected_stations)
            diff_st = [k for k in set(expected_stations) & set(dst_st_map) if dst_st_map[k] != expected_stations[k]]
            errors.append(
                f"stations.json differs from rebuilt OSM table "
                f"(missing={len(missing_st)}, extra={len(extra_st)}, changed={len(diff_st)})"
            )
        allowed_fields = {"n", "e", "x", "y", "l"}
        for skey, srec in dst_st_map.items():
            if not _INT_KEY_RE.fullmatch(skey):
                errors.append(f"station key is not an OSM integer id: {skey!r}")
                break
            sid = int(skey)
            if sid not in stops:
                errors.append(f"station key {sid} not in stops.pkl")
                break
            tags, lon, lat = stops[sid]
            ok, why = is_allowed_osm_stop(sid, tags)
            if not ok:
                errors.append(f"station {sid} is a refused stop ({why})")
                break
            if "j" in srec or set(srec.keys()) != allowed_fields:
                errors.append(f"station {sid} has unexpected fields: {sorted(srec.keys())}")
                break
            want_n = str(tags["name"])
            want_e = str(tags.get("name:en") or "")
            if (
                srec["n"] != want_n
                or srec["e"] != want_e
                or srec["x"] != round(float(lon), 5)
                or srec["y"] != round(float(lat), 5)
            ):
                errors.append(f"station {sid} fields do not match OSM stop")
                break

    # 3. Lines: id and kind only
    src_lines_list = _read_json(src_lines).get("lines", [])
    dst_lines_list = _read_json(dst_lines).get("lines", [])
    want_lines = [{"id": str(l["id"]), "kind": str(l.get("kind", ""))} for l in src_lines_list]
    if dst_lines_list != want_lines:
        errors.append("lines.json does not match stripped id/kind list")

    # 4. regions.json: parts only
    src_regs = _read_json(src_regions)["regions"]
    dst_regs = _read_json(dst_regions)["regions"]
    if set(src_regs.keys()) != set(dst_regs.keys()):
        errors.append("regions.json keys mismatch")
    else:
        for r_cc, r_val in dst_regs.items():
            if set(r_val.keys()) != {"parts"} or r_val["parts"] != src_regs[r_cc]["parts"]:
                errors.append(f"regions.json mismatch for {r_cc}")
                break

    # 5. Snapping files byte-equal
    if dst_rgr.read_bytes() != src_rgr.read_bytes():
        errors.append(f"{cc}.rgr bytes differ from source")
    if dst_rgr_idx.read_bytes() != src_rgr_idx.read_bytes():
        errors.append("realgraph/index.json bytes differ from source")

    # 6. Comparison picture
    pic_info: dict[str, Any] = {}
    if not errors:
        pic_bbox = bbox
        pic_title = cc.upper()
        if pic_bbox is None:
            if cc == "ca":
                pic_bbox = TORONTO_BBOX
                pic_title = "Toronto (CA)"
            else:
                st_vals = list(_read_json(dst_stations).get("stations", {}).values())
                if st_vals:
                    xs = [float(s["x"]) for s in st_vals]
                    ys = [float(s["y"]) for s in st_vals]
                    cx = float(np.median(xs))
                    cy = float(np.median(ys))
                    span = 0.22
                    pic_bbox = (cx - span, cy - span * 0.7, cx + span, cy + span * 0.7)
        if pic_bbox is not None:
            pic_path = out_dir / ("toronto_compare.png" if cc == "ca" and bbox is None else f"{cc}_compare.png")
            pic_info = draw_comparison_png(pic_path, src_pmtiles, dst_pmtiles, src_stations, dst_stations, pic_bbox, pic_title)
            pic_info["path"] = str(pic_path)

    return len(errors) == 0, {
        "checked_tiles": checked_tiles,
        "checked_features": checked_features,
        "checked_stations": len(_read_json(dst_stations).get("stations", {})),
        "checked_lines": len(dst_lines_list),
        "picture": pic_info,
        "errors": errors,
    }


def cmd_check(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    target = args.target
    out_dir = Path(args.out) if args.out else _default_out_dir(target)
    noritetsu = Path(args.noritetsu) if args.noritetsu else _default_noritetsu()
    realgraph = Path(args.realgraph) if args.realgraph else _default_realgraph()
    cc = target.lower() if len(target) == 2 and target.isalpha() else target.split("-", 1)[0].lower()

    bbox = None
    if args.bbox:
        parts = [float(v) for v in args.bbox.split(",")]
        if len(parts) != 4:
            raise SystemExit("--bbox expects w,s,e,n")
        bbox = (parts[0], parts[1], parts[2], parts[3])

    ok, summary = _verify_rails(cc, out_dir, noritetsu, realgraph, bbox)
    elapsed = round(time.monotonic() - t0, 3)
    report = {
        "command": "check",
        "target": target,
        "country": cc.upper(),
        "ok": ok,
        "seconds": elapsed,
        "summary": summary,
    }
    _update_report(out_dir, "check", report)
    if ok:
        print(
            f"CHECK {target}: PASS ({summary['checked_tiles']} tiles, "
            f"{summary['checked_features']} features, {summary['checked_stations']} stations) in {elapsed:.2f}s",
            flush=True,
        )
        if summary.get("picture"):
            print(f"  picture: {summary['picture']['path']}", flush=True)
    else:
        print(f"CHECK {target}: FAIL ({len(summary['errors'])} errors)", flush=True)
        for err in summary["errors"]:
            print(f"  - {err}", flush=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="offline_layers.py", description="Offline railway and hill layer packer")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("plan", cmd_plan), ("rails", cmd_rails), ("check", cmd_check)):
        sp = sub.add_parser(name)
        sp.add_argument("target", help="2-letter country code (e.g. SG, CA, JP) or zone id")
        sp.add_argument("--out", help="Output folder (defaults to worker scratch or artifacts/trainworld/offline/<CC>)")
        sp.add_argument("--noritetsu", help="Override noritetsu root folder")
        sp.add_argument("--realgraph", help="Override realgraph folder")
        if name == "plan":
            sp.add_argument("--outlines", help="Override outlines.json path")
            sp.add_argument("--registry", help="Override registry.json path")
        if name == "check":
            sp.add_argument("--bbox", help="Optional w,s,e,n bbox for comparison picture")
        sp.set_defaults(func=fn)
    return p


def main(argv: list[str] | None = None) -> None:
    progress.line_buffered()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
