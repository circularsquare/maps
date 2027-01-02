"""Offline Earth Genome satellite tile builder, checker and world estimator (T-8741).

Commands:
    plan <country|world>   plan squares, 512 px blocks, zoom 11 cells and land tiles
    small <country>        fetch 80 m overviews, score squares and measure neighbour colour steps
    years <country>        jointly pick 2025-26 vs 2023 per square and fetch 2022 overviews where needed
    cells <country>        build zoom 14..11 WebP tiles per cell into tiles.sqlite (z13 max above lat 50)
    low <country>          build zoom 10..0 WebP tiles from stored z11 PNGs in one transaction
    report <country>       print measured bytes, requests, times and tile counts
    world <country>        extrapolate world download, storage and CPU time from a country run
    sheet <country>        build a review PNG (e.g. Kowloon, 114E border and Lantau for HK)
    check [country]        verify rule against the 44 samples, or verify a built country's tiles
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
import datetime
import hashlib
import io
import json
import math
import re
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyogrio
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.errors import WindowError
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform as warp_transform, transform_bounds
from rasterio.windows import Window, from_bounds as window_from_bounds
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from shapely.geometry import Polygon, box, mapping, shape as shp_shape
from shapely.ops import transform as shp_transform, unary_union

_TOOLS_DIR = Path(__file__).resolve().parent
for _p in (_TOOLS_DIR, _TOOLS_DIR.parent / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import progress  # noqa: E402
import satellite_look as look  # noqa: E402
import shared_lock  # noqa: E402
import twpaths  # noqa: E402

DEFAULT_BASE = "https://data.source.coop/earthgenome"
USER_AGENT = "tile-maker/1.0"
DEFAULT_CAP_MB, DEFAULT_MIN_GAP_S, DEFAULT_MAX_MBPS, DEFAULT_EXTRA_HOLE_MB = 480.0, 0.5, 2.0, 30.0
HIGH_LAT_CUTOFF, CELL_ZOOM, TILE_PX, MARGIN_PX, WEBP_QUALITY, CHECK_WEBP_QUALITY = 50.0, 11, 256, 64, 85, 75
COALESCE_GAP, MAX_CHUNK_BYTES = 16384, 2 * 1024 * 1024
MIN_STRIP_LAND_PX = 3000

ATTRIBUTION = "Earth Genome (CC BY 4.0), changed. Contains modified Copernicus Sentinel data 2022-2026."
ATTRIBUTION_LINKS = "https://earthgenome.org | https://creativecommons.org/licenses/by/4.0/"
WATER_ATTRIBUTION = "OpenStreetMap water polygons (ODbL), used only for transparent sea mask."

# 34-place random inland tile-size sample at q=75 (2.9 / 4.3 KB) scaled to q=85 by HK inland ratios (x1.53 / x1.46).
WORLD_Z14_KB, WORLD_Z14_REL_ERR = 4.4, 0.13
WORLD_Z13_KB, WORLD_Z13_REL_ERR = 6.3, 0.14
AVG_SQ_MB = {"25": 331.0, "23": 393.0, "22": 398.0}

MGRS_COL = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
MGRS_ROW, MGRS_BAND = "ABCDEFGHJKLMNPQRSTUV", "CDEFGHJKLMNPQRSTUVWX"
COLLECTIONS = {
    "25": "earthindeximagery-v7/{sq}_2025-08-16_2026-08-16/TCI.tif",
    "23": "sentinel2-temporal-mosaics/{sq}_2023-01-01_2024-01-01/TCI.tif",
    "22": "sentinel2-temporal-mosaics/{sq}_2022-01-01_2023-01-01/TCI.tif",
}
EXPECTED_40_2023 = frozenset({
    "Osaka", "Manila", "Bengaluru", "London", "Jakarta", "Ho Chi Minh City",
    "Abidjan", "Lagos", "Mumbai", "Paris", "Singapore", "Berlin",
    "Sao Paulo", "Delhi", "Kuala Lumpur", "Bogota", "Belem", "Chongqing",
})
SEAM_CITIES = [
    ("Johannesburg", -26.2, 28.03, ["35JNL", "35JNM", "35JPL", "35JPM"],
     {"35JNL": False, "35JNM": False, "35JPL": False, "35JPM": False}),
    ("Mumbai (Navi Mumbai)", 18.92, 73.02, ["42QZF", "42QZG", "43QBA", "43QBB"],
     {"42QZF": False, "42QZG": True, "43QBA": False, "43QBB": True}),
    ("Sao Paulo", -23.55, -46.63, ["23KLP", "23KLQ"], {"23KLP": True, "23KLQ": True}),
    ("Chengdu", 30.55, 103.97, ["48RUU", "48RVU"], {"48RUU": False, "48RVU": False}),
]
_CR_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")


class FetchError(RuntimeError): pass
class CapReached(FetchError): pass
class AuthError(FetchError): pass
class RateLimitError(FetchError): pass
class ETagChangedError(FetchError): pass
class NotFoundError(FetchError): pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so requests never leave the configured host or bypass pacing."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise FetchError(f"HTTP {code} redirect to {newurl} refused")


_HTTP_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shared_lock.write_atomic(path, json.dumps(data, indent=2))

def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _newest_frozen() -> Path:
    dirs = sorted(p for p in (twpaths.tree() / "data" / "frozen").iterdir() if p.is_dir() and (p / "manifest.json").exists())
    if not dirs:
        raise FileNotFoundError("No frozen data folder with manifest.json")
    return dirs[-1]

def _default_water() -> Path: return twpaths.tree() / "data" / "raw" / "osmdata" / "water-polygons-split-4326.fgb"
def _default_v7names() -> Path: return twpaths.maps() / "artifacts" / "trainworld" / "satellite" / "v7names.json"
def _default_samples() -> Path: return twpaths.maps() / "artifacts" / "trainworld" / "satellite" / "samples"
def _default_out_dir(country: str) -> Path: return twpaths.maps() / "artifacts" / "trainworld" / "satellite" / country
def mgrs_crs(sq: str) -> str: return f"EPSG:{(32600 if sq[2] >= 'N' else 32700) + int(sq[:2])}"
def _today_str() -> str: return datetime.date.today().isoformat()


def mgrs_origin(sq: str) -> tuple[float, float]:
    zi, north = int(sq[:2]), sq[2] >= "N"
    k = MGRS_COL[(zi - 1) % 3].index(sq[3]) + 1
    j0 = (MGRS_ROW.index(sq[4]) - (5 if zi % 2 == 0 else 0)) % 20
    want = (MGRS_BAND.index(sq[2]) * 8 - 76) * 1.1057 + (0 if north else 100)
    j = min((j0 + 20 * m for m in range(6)), key=lambda v: abs(v + 0.5 - want))
    return k * 1e5, (j + 1) * 1e5


def mgrs_approx_bbox(sq: str) -> tuple[float, float, float, float]:
    lon_c = (int(sq[:2]) - 1) * 6.0 - 177.0
    lat_s = MGRS_BAND.index(sq[2]) * 8.0 - 80.0
    return (lon_c - 6.0, lat_s - 2.0, lon_c + 6.0, lat_s + (14.0 if sq[2] == "X" else 10.0))


def _tile_bounds_3857(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    origin = 20037508.342789244
    span = (2.0 * origin) / (2 ** z)
    x0, y1 = -origin + x * span, origin - y * span
    return (x0, y1 - span, x0 + span, y1)


def _tile_bounds_4326(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    n = 2 ** z
    lat1 = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    lat0 = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
    return (x / n * 360.0 - 180.0, lat0, (x + 1) / n * 360.0 - 180.0, lat1)


def _lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(max(-85.05112878, min(85.05112878, lat)))
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def _parse_retry_after(header_val: str | None, attempt: int) -> float:
    if header_val:
        val = header_val.strip()
        try:
            return max(0.0, float(val))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(val).timestamp() - time.time())
            except Exception:
                pass
    return float(60 * (2 ** (attempt - 1)))


class FetchSession:
    """Polite single-request HTTP client with persistent daily cap, strict 206, no redirects, pacing and backoff."""

    def __init__(self, *, cap_mb: float = DEFAULT_CAP_MB, min_gap: float = DEFAULT_MIN_GAP_S,
                 max_mbps: float = DEFAULT_MAX_MBPS, timeout: float = 60.0,
                 ledger_path: Path | None = None, sleep_fn=time.sleep, clock_fn=time.monotonic,
                 date_fn=_today_str) -> None:
        self.cap_bytes = int(cap_mb * 1_000_000)
        self.min_gap, self.max_bps, self.timeout = float(min_gap), float(max_mbps) * 1_000_000.0, float(timeout)
        self.ledger_path, self.sleep_fn, self.clock_fn, self.date_fn = ledger_path, sleep_fn, clock_fn, date_fn
        self.bytes_received = self.requests = self._consecutive_429 = 0
        self.wait_seconds = self.pace_seconds = 0.0
        self._start_t, self._last_req_t = self.clock_fn(), None
        self.daily_date = self.date_fn()
        self.daily_bytes = self._load_daily_bytes()

    def _load_daily_bytes(self) -> int:
        if self.ledger_path is None or not self.ledger_path.exists():
            return 0
        d = _read_json(self.ledger_path)
        return int(d.get("bytes", 0)) if d.get("date") == self.daily_date else 0

    def _save_daily_bytes(self) -> None:
        if self.ledger_path is not None:
            _write_json_atomic(self.ledger_path, {"date": self.daily_date, "bytes": self.daily_bytes})

    def _refresh_day(self) -> None:
        today = self.date_fn()
        if today != self.daily_date:
            self.daily_date, self.daily_bytes = today, 0

    def _pace(self) -> None:
        now = self.clock_fn()
        wait = 0.0
        if self._last_req_t is not None and self.min_gap > 0:
            wait = max(wait, self._last_req_t + self.min_gap - now)
        if self.bytes_received > 0 and self.max_bps > 0:
            wait = max(wait, self._start_t + self.bytes_received / self.max_bps - now)
        if wait > 0:
            self.sleep_fn(wait)
            self.pace_seconds += wait

    def get_range(self, url: str, start: int, length: int) -> tuple[int, bytes, str, int | None]:
        self._refresh_day()
        if self.daily_bytes + length > self.cap_bytes:
            raise CapReached(
                f"Daily cap {self.cap_bytes / 1e6:.1f} MB would be exceeded by {length} B request "
                f"(already {self.daily_bytes / 1e6:.2f} MB today)"
            )
        end = start + length - 1
        while True:
            self._pace()
            # Fix 3: record the requested bytes BEFORE sending so dropped/truncated/failed answers still count toward the daily cap.
            self.daily_bytes += length
            self._save_daily_bytes()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"})
            t0 = self.clock_fn()
            try:
                with _HTTP_OPENER.open(req, timeout=self.timeout) as resp:
                    status = resp.status
                    if status != 206:
                        raise FetchError(f"Expected HTTP 206 Partial Content, got {status} for {url}")
                    cr = resp.headers.get("Content-Range", "") or ""
                    m = _CR_RE.match(cr.strip())
                    if not m:
                        raise FetchError(f"Missing or invalid Content-Range {cr!r} for {url}")
                    cr_start, cr_end = int(m.group(1)), int(m.group(2))
                    total_len = int(m.group(3)) if m.group(3) != "*" else None
                    if cr_start != start or cr_end < cr_start:
                        raise FetchError(f"Unexpected Content-Range {cr!r} for requested start {start}")
                    expected_len = cr_end - cr_start + 1
                    if expected_len > length:
                        raise FetchError(f"Server returned {expected_len} B, exceeding requested {length} B")
                    cl_hdr = resp.headers.get("Content-Length")
                    if cl_hdr and cl_hdr.isdigit() and int(cl_hdr) > length:
                        raise FetchError(f"Content-Length {cl_hdr} exceeds requested {length} B")
                    body = resp.read(length + 1)
                    if len(body) > length or len(body) != expected_len:
                        raise FetchError(f"Body length {len(body)} != Content-Range length {expected_len}")
                    etag = resp.headers.get("ETag", "") or ""
            except urllib.error.HTTPError as exc:
                self._last_req_t = self.clock_fn()
                self.wait_seconds += self._last_req_t - t0
                # HTTP error responses carry no tile body; release the pre-request reservation.
                self.daily_bytes -= length
                self._save_daily_bytes()
                if exc.code in (401, 403):
                    raise AuthError(f"HTTP {exc.code} from {url}") from exc
                if exc.code == 404:
                    raise NotFoundError(f"HTTP 404 for {url}") from exc
                if exc.code in (429, 503):
                    self._consecutive_429 += 1
                    if self._consecutive_429 >= 4:
                        raise RateLimitError(f"4th consecutive HTTP {exc.code} from {url}") from exc
                    delay = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None, self._consecutive_429)
                    self.sleep_fn(delay)
                    self.wait_seconds += delay
                    continue
                raise FetchError(f"HTTP {exc.code} from {url}") from exc
            except urllib.error.URLError as exc:
                raise FetchError(f"Network error for {url}: {exc}") from exc

            self._last_req_t = self.clock_fn()
            self.wait_seconds += self._last_req_t - t0
            self._consecutive_429 = 0
            self.bytes_received += len(body)
            self.requests += 1
            if len(body) != length:
                self.daily_bytes -= (length - len(body))
                self._save_daily_bytes()
            return cr_start, body, etag, total_len


class RangeCache:
    """SQLite byte-range cache (one SQLite file per source, never requests any cached byte twice)."""

    def __init__(self, db_path: Path, session: FetchSession | None = None) -> None:
        self.db_path, self.session = db_path, session
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        with self.conn:
            self.conn.execute("CREATE TABLE IF NOT EXISTS meta (address TEXT PRIMARY KEY, etag TEXT, content_length INTEGER)")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS ranges (address TEXT NOT NULL, first_byte INTEGER NOT NULL, "
                "length INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY (address, first_byte, length))"
            )

    def close(self) -> None:
        self.conn.close()

    def _missing_spans(self, address: str, start: int, length: int) -> list[tuple[int, int]]:
        """Exact uncached sub-intervals within [start, start + length)."""
        if length <= 0:
            return []
        end = start + length
        rows = self.conn.execute(
            "SELECT first_byte, length FROM ranges WHERE address = ? AND first_byte < ? AND first_byte + length > ? ORDER BY first_byte ASC",
            (address, end, start),
        ).fetchall()
        cur, out = start, []
        for fb, rlen in rows:
            if fb > cur:
                out.append((cur, fb - cur))
            cur = max(cur, fb + rlen)
            if cur >= end:
                return out
        if cur < end:
            out.append((cur, end - cur))
        return out

    def _has_cached_overlap(self, address: str, start: int, length: int) -> bool:
        if length <= 0:
            return False
        row = self.conn.execute(
            "SELECT 1 FROM ranges WHERE address = ? AND first_byte < ? AND first_byte + length > ? LIMIT 1",
            (address, start + length, start),
        ).fetchone()
        return row is not None

    def _lookup_cached(self, address: str, start: int, length: int) -> bytes | None:
        if length <= 0:
            return b""
        end = start + length
        row = self.conn.execute(
            "SELECT first_byte, data FROM ranges WHERE address = ? AND first_byte <= ? AND first_byte + length >= ? LIMIT 1",
            (address, start, end),
        ).fetchone()
        if row is not None:
            return bytes(row[1][start - row[0] : start - row[0] + length])
        rows = self.conn.execute(
            "SELECT first_byte, length, data FROM ranges WHERE address = ? AND first_byte < ? AND first_byte + length > ? ORDER BY first_byte ASC",
            (address, end, start),
        ).fetchall()
        cur, parts = start, []
        for fb, rlen, blob in rows:
            if fb > cur:
                return None
            rend = min(end, fb + rlen)
            if rend > cur:
                parts.append(bytes(blob[cur - fb : rend - fb]))
                cur = rend
                if cur >= end:
                    return b"".join(parts)
        return None

    def _fetch_one(self, address: str, start: int, length: int) -> None:
        if self.session is None:
            raise FetchError(f"Range [{start}, {start + length}) not in cache for {address} (offline)")
        meta = self.conn.execute("SELECT etag, content_length FROM meta WHERE address = ?", (address,)).fetchone()
        req_len = min(length, max(0, meta[1] - start)) if (meta and meta[1] is not None) else length
        if req_len <= 0:
            return
        actual_start, data, etag, content_length = self.session.get_range(address, start, req_len)
        if meta and meta[0] and etag and meta[0] != etag:
            raise ETagChangedError(f"ETag changed for {address}: cached {meta[0]!r}, server {etag!r}")
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta (address, etag, content_length) VALUES (?, ?, ?)",
                (address, etag or (meta[0] if meta else ""), content_length if content_length is not None else (meta[1] if meta else None)),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO ranges (address, first_byte, length, data) VALUES (?, ?, ?, ?)",
                (address, actual_start, len(data), sqlite3.Binary(data)),
            )

    def get(self, address: str, start: int, length: int) -> bytes:
        meta = self.conn.execute("SELECT content_length FROM meta WHERE address = ?", (address,)).fetchone()
        req_len = min(length, max(0, meta[0] - start)) if (meta and meta[0] is not None) else length
        if req_len <= 0:
            return b""
        for ms, ml in self._missing_spans(address, start, req_len):
            self._fetch_one(address, ms, ml)
        meta2 = self.conn.execute("SELECT content_length FROM meta WHERE address = ?", (address,)).fetchone()
        eff_len = min(req_len, max(0, meta2[0] - start)) if (meta2 and meta2[0] is not None) else req_len
        out = self._lookup_cached(address, start, eff_len)
        if out is None:
            raise FetchError(f"Cache readback failed for {address} [{start}, {start + eff_len})")
        return out

    def _coalesce_missing(self, address: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Uncached sub-spans coalesced across gaps only when no cached bytes lie in the gap."""
        raw_missing: list[tuple[int, int]] = []
        for s, l in sorted(set(spans)):
            raw_missing.extend(self._missing_spans(address, s, l))
        if not raw_missing:
            return []
        norm: list[tuple[int, int]] = []
        for s, l in sorted(raw_missing):
            e = s + l
            if norm and s <= norm[-1][1]:
                norm[-1] = (norm[-1][0], max(norm[-1][1], e))
            else:
                norm.append((s, e))
        merged: list[tuple[int, int]] = []
        cur_s, cur_e = norm[0]
        for s, e in norm[1:]:
            gap = s - cur_e
            if gap <= COALESCE_GAP and (e - cur_s) <= MAX_CHUNK_BYTES and not self._has_cached_overlap(address, cur_e, gap):
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e - cur_s))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e - cur_s))
        return merged

    def planned_fetch_bytes(self, address: str, spans: list[tuple[int, int]]) -> int:
        return sum(l for _, l in self._coalesce_missing(address, spans))

    def prefetch_ranges(self, address: str, spans: list[tuple[int, int]]) -> None:
        for s, l in self._coalesce_missing(address, spans):
            self._fetch_one(address, s, l)


_TIFF_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
_TIFF_TYPE_FMT = {1: "B", 3: "H", 4: "I", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q", 17: "q", 18: "Q"}
_GEOTIFF_TAGS = (33550, 33922, 34264, 34735, 34736, 34737)


class RemoteCOG:
    """Cloud-Optimized GeoTIFF reader backed strictly by RangeCache + rasterio.MemoryFile."""

    def __init__(self, cache: RangeCache, address: str) -> None:
        self.cache, self.address, self.endian, self.bigtiff = cache, address, "<", False
        self.ifds: list[dict[str, Any]] = []
        self._parse_headers()
        self.crs, self.transform = self._read_geo(0)

    def _read(self, offset: int, length: int) -> bytes: return self.cache.get(self.address, offset, length)

    def _parse_headers(self) -> None:
        hdr = self._read(0, 65536)
        if len(hdr) < 8:
            raise FetchError(f"Truncated TIFF header for {self.address}")
        self.endian = "<" if hdr[:2] == b"II" else ">"
        magic = struct.unpack(self.endian + "H", hdr[2:4])[0]
        if magic not in (42, 43):
            raise FetchError(f"Not a TIFF (magic={magic}) for {self.address}")
        self.bigtiff = magic == 43
        ifd_off = struct.unpack(self.endian + ("Q" if self.bigtiff else "I"), hdr[8:16] if self.bigtiff else hdr[4:8])[0]
        while ifd_off:
            esz, vinl, hfmt, nfmt = (20, 8, "Q", "Q") if self.bigtiff else (12, 4, "H", "I")
            hsz = 8 if self.bigtiff else 2
            n_ent = struct.unpack(self.endian + hfmt, self._read(ifd_off, hsz))[0]
            raw = self._read(ifd_off + hsz, n_ent * esz + vinl)
            next_off = struct.unpack(self.endian + nfmt, raw[n_ent * esz :])[0]
            tags: dict[int, tuple[int, int, bytes]] = {}
            for i in range(n_ent):
                ent = raw[i * esz : (i + 1) * esz]
                tag, ttype, count = struct.unpack(self.endian + ("HHQ" if self.bigtiff else "HHI"), ent[: esz - vinl])
                vf = ent[esz - vinl :]
                total = count * _TIFF_TYPE_SIZE.get(ttype, 1)
                tags[tag] = (ttype, count, vf[:total] if total <= vinl else self._read(struct.unpack(self.endian + nfmt, vf)[0], total))
            def _vals(tid: int) -> list[Any]:
                if tid not in tags or tags[tid][0] not in _TIFF_TYPE_FMT:
                    return []
                ttype, count, vb = tags[tid]
                return list(struct.unpack(self.endian + f"{count}{_TIFF_TYPE_FMT[ttype]}", vb))
            w, h = _vals(256)[0], _vals(257)[0]
            tw, th = (_vals(322)[0] if 322 in tags else w), (_vals(323)[0] if 323 in tags else h)
            self.ifds.append({
                "width": w, "height": h, "tile_w": tw, "tile_h": th,
                "spp": _vals(277)[0] if 277 in tags else 1, "planar": _vals(284)[0] if 284 in tags else 1,
                "offsets": _vals(324), "counts": _vals(325), "tags": tags, "nx": math.ceil(w / tw), "ny": math.ceil(h / th),
            })
            ifd_off = next_off

    def _build_memory_tiff(self, level: int, fetched_tiles: dict[int, bytes]) -> bytes:
        ifd, base_tags = self.ifds[level], self.ifds[0]["tags"]
        tags: dict[int, tuple[int, int, bytes]] = {}
        for tid, (ttype, count, vb) in ifd["tags"].items():
            if tid in (254, 324, 325, 330):
                continue
            if ttype == 16:
                ttype, vb = 4, struct.pack(self.endian + f"{count}I", *struct.unpack(self.endian + f"{count}Q", vb))
            tags[tid] = (ttype, count, vb)
        for gtid in _GEOTIFF_TAGS:
            if gtid not in tags and gtid in base_tags:
                ttype, count, vb = base_tags[gtid]
                if gtid == 33550 and level > 0:
                    sx, sy, sz = struct.unpack(self.endian + "3d", vb)
                    vb = struct.pack(self.endian + "3d", sx * self.ifds[0]["width"] / ifd["width"],
                                     sy * self.ifds[0]["height"] / ifd["height"], sz)
                tags[gtid] = (ttype, count, vb)

        n_tiles = len(ifd["offsets"])
        out_offsets, out_counts = [0] * n_tiles, [0] * n_tiles
        all_tids = sorted(list(tags.keys()) + [324, 325])
        cursor = 8 + 2 + len(all_tids) * 12 + 4
        payload_start = cursor + sum(
            (n_tiles * 4 if n_tiles * 4 > 4 else 0) if tid in (324, 325)
            else (len(tags[tid][2]) + (len(tags[tid][2]) & 1) if len(tags[tid][2]) > 4 else 0)
            for tid in all_tids
        )
        tile_blob, tile_cursor = bytearray(), payload_start
        for idx, raw_tile in sorted(fetched_tiles.items()):
            out_offsets[idx], out_counts[idx] = tile_cursor, len(raw_tile)
            tile_blob.extend(raw_tile)
            tile_cursor += len(raw_tile)

        tags[324] = (4, n_tiles, struct.pack(self.endian + f"{n_tiles}I", *out_offsets))
        tags[325] = (4, n_tiles, struct.pack(self.endian + f"{n_tiles}I", *out_counts))
        overflow, buf = bytearray(), bytearray(b"II" if self.endian == "<" else b"MM")
        buf.extend(struct.pack(self.endian + "HIH", 42, 8, len(all_tids)))
        for tid in all_tids:
            ttype, count, vb = tags[tid]
            if len(vb) <= 4:
                vf = vb + b"\x00" * (4 - len(vb))
            else:
                vf = struct.pack(self.endian + "I", cursor + len(overflow))
                overflow.extend(vb)
                if tid not in (324, 325) and (len(vb) & 1):
                    overflow.append(0)
            buf.extend(struct.pack(self.endian + "HHI", tid, ttype, count))
            buf.extend(vf)
        buf.extend(struct.pack(self.endian + "I", 0))
        buf.extend(overflow)
        buf.extend(tile_blob)
        return bytes(buf)

    def _read_geo(self, level: int) -> tuple[Any, Affine]:
        with MemoryFile(self._build_memory_tiff(level, {})) as mf, mf.open() as ds:
            return ds.crs, ds.transform

    def overview_for_res(self, want_m: float) -> int:
        res0, best = abs(self.transform.a), 0
        for lvl, ifd in enumerate(self.ifds):
            if res0 * (self.ifds[0]["width"] / ifd["width"]) <= want_m * 1.15:
                best = lvl
        return best

    def _tile_indices_for_blocks(self, level: int, blocks: list[tuple[int, int]] | set[tuple[int, int]]) -> list[int]:
        ifd = self.ifds[level]
        nx, ny = ifd["nx"], ifd["ny"]
        bands = min(3, ifd["spp"]) if ifd["planar"] == 2 else 1
        return sorted({
            b * nx * ny + by * nx + bx
            for bx, by in blocks if 0 <= bx < nx and 0 <= by < ny
            for b in range(bands)
        })

    def block_bytes(self, level: int, blocks: list[tuple[int, int]] | set[tuple[int, int]]) -> int:
        counts = self.ifds[level]["counts"]
        return sum(counts[i] for i in self._tile_indices_for_blocks(level, blocks))

    def planned_fetch_bytes(self, level: int, blocks: list[tuple[int, int]] | set[tuple[int, int]]) -> int:
        ifd = self.ifds[level]
        idxs = self._tile_indices_for_blocks(level, blocks)
        spans = [(ifd["offsets"][i], ifd["counts"][i]) for i in idxs if ifd["counts"][i] > 0]
        return self.cache.planned_fetch_bytes(self.address, spans)

    def land_blocks_for_geom(self, level: int, land_geom_4326: Any) -> list[tuple[int, int]]:
        """Compute planned land blocks directly on this file's own grid (Fix 2: no guessed 100 km origin)."""
        if land_geom_4326 is None or land_geom_4326.is_empty:
            return []
        ifd = self.ifds[level]
        crs, tr = self._read_geo(level)
        h, w, tw, th, nx, ny = ifd["height"], ifd["width"], ifd["tile_w"], ifd["tile_h"], ifd["nx"], ifd["ny"]
        bb_ll = transform_bounds(crs, "EPSG:4326", tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)
        clipped = land_geom_4326.intersection(box(bb_ll[0] - 0.05, bb_ll[1] - 0.05, bb_ll[2] + 0.05, bb_ll[3] + 0.05))
        if clipped.is_empty:
            return []
        g_crs = shp_transform(Transformer.from_crs(4326, crs, always_xy=True).transform, clipped.segmentize(0.02))
        if g_crs.is_empty:
            return []
        shapely.prepare(g_crs)
        out: list[tuple[int, int]] = []
        for by in range(ny):
            y1 = tr.f + tr.e * (by * th)
            y0 = tr.f + tr.e * min(h, (by + 1) * th)
            for bx in range(nx):
                x0 = tr.c + tr.a * (bx * tw)
                x1 = tr.c + tr.a * min(w, (bx + 1) * tw)
                if shapely.intersects(g_crs, box(x0, y0, x1, y1)):
                    out.append((bx, by))
        return out

    def blocks_overlapping_80m_mask(self, level: int, mask_80: np.ndarray, tr_80: Affine, crs_80: Any,
                                    allowed_blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Subset of this file's allowed_blocks where an 80 m mask is active."""
        if not allowed_blocks or not np.any(mask_80 > 1e-3):
            return []
        ifd = self.ifds[level]
        crs, tr = self._read_geo(level)
        h, w, tw, th = ifd["height"], ifd["width"], ifd["tile_w"], ifd["tile_h"]
        mh, mw = mask_80.shape[:2]
        same = crs.to_string() == str(crs_80)
        out: list[tuple[int, int]] = []
        for bx, by in allowed_blocks:
            b = (tr.c + tr.a * (bx * tw), tr.f + tr.e * min(h, (by + 1) * th),
                 tr.c + tr.a * min(w, (bx + 1) * tw), tr.f + tr.e * (by * th))
            bb = b if same else transform_bounds(crs, crs_80, *b)
            c0, c1 = max(0, int(math.floor((bb[0] - tr_80.c) / tr_80.a))), min(mw, int(math.ceil((bb[2] - tr_80.c) / tr_80.a)))
            r0, r1 = max(0, int(math.floor((tr_80.f - bb[3]) / abs(tr_80.e)))), min(mh, int(math.ceil((tr_80.f - bb[1]) / abs(tr_80.e))))
            if r1 > r0 and c1 > c0 and bool((mask_80[r0:r1, c0:c1] > 1e-3).any()):
                out.append((bx, by))
        return out

    def blocks_for_pixel_mask(self, level: int, hole_mask: np.ndarray, tr_cell: Affine,
                              allowed_blocks: set[tuple[int, int]]) -> list[tuple[int, int]]:
        """Exact file blocks containing True pixels of hole_mask (Fix 1: per-pixel, never one bounding box)."""
        ys, xs = np.nonzero(hole_mask)
        if len(ys) == 0 or not allowed_blocks:
            return []
        ifd = self.ifds[level]
        crs, tr = self._read_geo(level)
        tw, th = ifd["tile_w"], ifd["tile_h"]
        cx = tr_cell.c + (xs.astype(np.float64) + 0.5) * tr_cell.a
        cy = tr_cell.f + (ys.astype(np.float64) + 0.5) * tr_cell.e
        ux, uy = warp_transform("EPSG:3857", crs, cx, cy)
        bxs = np.floor((np.asarray(ux) - tr.c) / (tr.a * tw)).astype(int)
        bys = np.floor((np.asarray(uy) - tr.f) / (tr.e * th)).astype(int)
        return sorted({(int(bx), int(by)) for bx, by in zip(bxs, bys) if (int(bx), int(by)) in allowed_blocks})

    def read_window(self, level: int, bounds_in_crs: tuple[float, float, float, float] | None = None,
                    allowed_blocks: set[tuple[int, int]] | None = None
                    ) -> tuple[np.ndarray, np.ndarray, Affine, Any, int]:
        """Read RGB and a fetched_mask (1 only inside actually fetched blocks, 0 outside) (Fix 1)."""
        ifd = self.ifds[level]
        crs, tr = self._read_geo(level)
        full_win = Window(0, 0, ifd["width"], ifd["height"])
        if bounds_in_crs is not None:
            try:
                win = window_from_bounds(*bounds_in_crs, transform=tr).round_offsets().round_lengths().intersection(full_win)
            except WindowError:
                return np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), tr, crs, 0
        else:
            win = full_win
        if win.width <= 0 or win.height <= 0:
            return np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), tr, crs, 0
        tw, th = ifd["tile_w"], ifd["tile_h"]
        blocks = [
            (bx, by)
            for by in range(int(win.row_off // th), int((win.row_off + win.height - 1) // th) + 1)
            for bx in range(int(win.col_off // tw), int((win.col_off + win.width - 1) // tw) + 1)
        ]
        if allowed_blocks is not None:
            blocks = [b for b in blocks if b in allowed_blocks]
        if not blocks:
            return np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8), tr, crs, 0
        idxs = self._tile_indices_for_blocks(level, blocks)
        spans = [(ifd["offsets"][i], ifd["counts"][i]) for i in idxs if ifd["counts"][i] > 0]
        self.cache.prefetch_ranges(self.address, spans)
        fetched = {i: self._read(ifd["offsets"][i], ifd["counts"][i]) for i in idxs if ifd["counts"][i] > 0}
        with MemoryFile(self._build_memory_tiff(level, fetched)) as mf, mf.open() as ds:
            rgb = np.moveaxis(ds.read(window=win, indexes=[1, 2, 3]), 0, 2)
            wtr = ds.window_transform(win)
        fmask = np.zeros((int(win.height), int(win.width)), dtype=np.uint8)
        c0_w, r0_w = int(win.col_off), int(win.row_off)
        for bx, by in blocks:
            x0, x1 = max(0, bx * tw - c0_w), min(int(win.width), (bx + 1) * tw - c0_w)
            y0, y1 = max(0, by * th - r0_w), min(int(win.height), (by + 1) * th - r0_w)
            if y1 > y0 and x1 > x0:
                fmask[y0:y1, x0:x1] = 1
        return rgb, fmask, wtr, crs, len(blocks)


def _open_cog(out_dir: Path, sq: str, yr: str, base_url: str, session: FetchSession | None) -> tuple[RangeCache, RemoteCOG]:
    url = base_url.rstrip("/") + "/" + COLLECTIONS[yr].format(sq=sq)
    cache = RangeCache(out_dir / "cache" / f"{sq}_{yr}.sqlite", session=session)
    try:
        return cache, RemoteCOG(cache, url)
    except Exception:
        cache.close()
        raise


_ADDITIVE_KEYS = ("bytes", "requests", "wait_s", "pace_s", "cpu_s", "wall_s", "blocks_unpacked", "mpix_bent", "tiles_packed")


def _record_step_report(out_dir: Path, step: str, session: FetchSession | None, t0: float, cpu0: float, **extra: Any) -> None:
    """Accumulate step totals so interrupted + resumed runs keep full measurements."""
    rp = out_dir / "report.json"
    rep = _read_json(rp) if rp.exists() else {"steps": {}}
    prev = rep.setdefault("steps", {}).get(step, {})
    cur = {
        "bytes": session.bytes_received if session else 0,
        "requests": session.requests if session else 0,
        "wait_s": round(session.wait_seconds, 2) if session else 0.0,
        "pace_s": round(session.pace_seconds, 2) if session else 0.0,
        "cpu_s": round(time.process_time() - cpu0, 3),
        "wall_s": round(time.monotonic() - t0, 2),
        **extra,
    }
    if step == "plan":
        rep["steps"][step] = cur
    else:
        merged = dict(prev)
        for k, v in cur.items():
            if k in _ADDITIVE_KEYS and isinstance(v, (int, float)):
                merged[k] = round(prev.get(k, 0) + v, 3) if isinstance(v, float) else prev.get(k, 0) + v
            else:
                merged[k] = v
        rep["steps"][step] = merged
    _write_json_atomic(rp, rep)


def _read_water_polys(water_path: Path, bbox: tuple[float, float, float, float]):
    df = pyogrio.read_dataframe(str(water_path), bbox=bbox, columns=[])
    if len(df) == 0:
        return Polygon()
    clipped = [g for g in df.geometry.clip_by_rect(*bbox) if g is not None and not g.is_empty]
    return unary_union(clipped) if clipped else Polygon()


def _rasterize_sea(water_path: Path, tr: Affine, crs: Any, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    bb = transform_bounds(crs, "EPSG:4326", tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)
    pad = (bb[0] - 0.05, bb[1] - 0.05, bb[2] + 0.05, bb[3] + 0.05)
    df = pyogrio.read_dataframe(str(water_path), bbox=pad, columns=[])
    if len(df) == 0:
        return np.zeros((h, w), dtype=np.uint8)
    geoms = [(g, 255) for g in df.geometry.clip_by_rect(*pad).to_crs(crs) if g is not None and not g.is_empty]
    return rasterize(geoms, out_shape=(h, w), transform=tr, dtype="uint8") if geoms else np.zeros((h, w), dtype=np.uint8)


def _reproject_array(src: np.ndarray, src_tr: Affine, src_crs: Any, dst_tr: Affine, dst_crs: Any,
                     dst_shape: tuple[int, int], resampling: Resampling = Resampling.bilinear) -> np.ndarray:
    a = np.asarray(src, dtype=np.float32)
    is_2d = a.ndim == 2
    a = a[None, ...] if is_2d else np.moveaxis(a, 2, 0)
    out = np.zeros((a.shape[0], dst_shape[0], dst_shape[1]), dtype=np.float32)
    reproject(a, out, src_transform=src_tr, src_crs=src_crs, dst_transform=dst_tr, dst_crs=dst_crs, resampling=resampling)
    return out[0] if is_2d else np.moveaxis(out, 0, 2)


def _cog_file_plan(out_dir: Path, sq: str, yr: str, base_url: str, want_cell_m: float, lat_mid: float, land_geom: Any) -> tuple[int, list[tuple[int, int]], int]:
    """Read cached COG header to compute (read_level, file_blocks, exact_uncached_bytes) on that file's own grid."""
    rc, cog = _open_cog(out_dir, sq, yr, base_url, session=None)
    try:
        wm = want_cell_m if cog.crs.to_string() != "EPSG:3857" else want_cell_m / max(0.2, math.cos(math.radians(lat_mid)))
        lvl = cog.overview_for_res(wm)
        blks = cog.land_blocks_for_geom(lvl, land_geom)
        return lvl, blks, cog.planned_fetch_bytes(lvl, blks)
    finally:
        rc.close()


def _server_state_dir() -> Path: return twpaths.maps() / "artifacts" / "trainworld" / "satellite"
def _daily_ledger_path() -> Path: return _server_state_dir() / "daily_bytes.json"
def _server_lock(args: argparse.Namespace):
    return contextlib.nullcontext() if getattr(args, "offline", False) else shared_lock.held("satellite-server", f"satellite.py {args.cmd}", root=_server_state_dir())
def _make_session(args: argparse.Namespace) -> FetchSession | None:
    return None if getattr(args, "offline", False) else FetchSession(cap_mb=args.cap, min_gap=args.min_gap, max_mbps=args.max_mbps, ledger_path=_daily_ledger_path())


def _plan_land_geom(plan: dict[str, Any], out_dir: Path | None = None):
    if plan.get("land_file") and out_dir is not None:
        return shp_shape(_read_json(out_dir / plan["land_file"]))
    if plan.get("land_geojson"):
        return shp_shape(plan["land_geojson"])
    raise ValueError("plan.json has no planned land geometry (land_geojson / land_file)")


def _delete_cell_tiles(conn: sqlite3.Connection, cx: int, cy: int) -> None:
    for z in range(CELL_ZOOM, 15):
        s = 2 ** (z - CELL_ZOOM)
        conn.execute("DELETE FROM tiles WHERE z = ? AND x BETWEEN ? AND ? AND y BETWEEN ? AND ?",
                     (z, cx * s, (cx + 1) * s - 1, cy * s, (cy + 1) * s - 1))


def _rasterize_land_mask(land_geom: Any, tr: Affine, crs: Any, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    bb = transform_bounds(crs, "EPSG:4326", tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)
    clipped = land_geom.intersection(box(bb[0] - 0.05, bb[1] - 0.05, bb[2] + 0.05, bb[3] + 0.05))
    if clipped.is_empty:
        return np.zeros((h, w), dtype=bool)
    g_crs = shp_transform(Transformer.from_crs(4326, crs, always_xy=True).transform, clipped.segmentize(0.02))
    return rasterize([(g_crs, 1)], out_shape=(h, w), transform=tr, dtype="uint8") > 0


def _fetch_overview_on_grid(out_dir: Path, sq: str, yr: str, base_url: str, session: FetchSession,
                            tr_dst: Affine, crs_dst: Any, shape_dst: tuple[int, int],
                            want_m: float = 80.0) -> tuple[np.ndarray, int, RemoteCOG]:
    h, w = shape_dst
    bb_ll = transform_bounds(crs_dst, "EPSG:4326", tr_dst.c, tr_dst.f + tr_dst.e * h, tr_dst.c + tr_dst.a * w, tr_dst.f)
    lat_mid = 0.5 * (bb_ll[1] + bb_ll[3])
    rc, cog = _open_cog(out_dir, sq, yr, base_url, session)
    try:
        want = want_m if cog.crs.to_string() == str(crs_dst) else want_m / max(0.2, math.cos(math.radians(lat_mid)))
        lvl = cog.overview_for_res(want)
        bb_src = transform_bounds(crs_dst, cog.crs, tr_dst.c, tr_dst.f + tr_dst.e * h, tr_dst.c + tr_dst.a * w, tr_dst.f)
        raw, _, tr_s, crs_s, bun = cog.read_window(lvl, bb_src)
        arr = np.rint(np.clip(_reproject_array(raw, tr_s, crs_s, tr_dst, crs_dst, (h, w), Resampling.average), 0, 255)).astype(np.uint8)
        return arr, bun, cog
    finally:
        rc.close()


def _square_outline_geom(info: dict[str, Any]) -> Polygon:
    tr = Affine(*info["T"])
    h, w = info["shape"]
    return box(tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)


def neighbour_pairs(sq_infos: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Shared side-neighbour rule for both small and check (same-CRS and cross-UTM, no corners)."""
    names = sorted(sq_infos)
    # Precompute outlines in WGS84 for fast overlap filtering.
    wgs_polys: dict[str, Any] = {}
    utm_boxes: dict[str, Polygon] = {}
    for sq in names:
        ub = _square_outline_geom(sq_infos[sq])
        utm_boxes[sq] = ub
        tr_to_ll = Transformer.from_crs(sq_infos[sq]["crs"], 4326, always_xy=True).transform
        wgs_polys[sq] = shp_transform(tr_to_ll, ub.segmentize(10000.0))

    pairs: list[tuple[str, str]] = []
    for i, a in enumerate(names):
        ia, ba = sq_infos[a], utm_boxes[a]
        wa_m, ha_m = ba.bounds[2] - ba.bounds[0], ba.bounds[3] - ba.bounds[1]
        for b in names[i + 1 :]:
            if not wgs_polys[a].intersects(wgs_polys[b]):
                continue
            ib, bb_utm = sq_infos[b], utm_boxes[b]
            wb_m, hb_m = bb_utm.bounds[2] - bb_utm.bounds[0], bb_utm.bounds[3] - bb_utm.bounds[1]
            if ia["crs"] == ib["crs"]:
                ov = ba.intersection(bb_utm)
            else:
                tr_b_to_a = Transformer.from_crs(ib["crs"], ia["crs"], always_xy=True).transform
                ov = ba.intersection(shp_transform(tr_b_to_a, bb_utm.segmentize(10000.0)))
            if ov.is_empty:
                continue
            ob = ov.bounds
            ov_w, ov_h = ob[2] - ob[0], ob[3] - ob[1]
            # Same-CRS side neighbours share a full N-S or E-W edge (>= 40% of square side).
            # Cross-UTM grids meet along a N-S meridian, so side neighbours share a N-S edge (ov_h), not a diagonal row overlap.
            shared = max(ov_w, ov_h) if ia["crs"] == ib["crs"] else ov_h
            if shared >= 0.4 * min(wa_m, ha_m, wb_m, hb_m):
                pairs.append((a, b))
    return pairs


def cmd_plan(args: argparse.Namespace) -> None:
    t0, cpu0 = time.monotonic(), time.process_time()
    country = args.country
    out_dir = Path(args.dir) if args.dir else _default_out_dir(country)
    frozen = None if (args.outlines and args.registry) else _newest_frozen()
    outlines = _read_json(Path(args.outlines) if args.outlines else frozen / "packs" / "outlines.json")
    q, zones_map = outlines["q"], outlines["zones"]
    cities = _read_json(Path(args.registry) if args.registry else frozen / "game" / "registry.json")["cities"]
    v7names: list[str] = _read_json(Path(args.v7names) if args.v7names else _default_v7names())
    water_path = Path(args.water) if args.water else _default_water()

    def zone_poly(zid: str):
        rings = [Polygon(np.c_[np.cumsum(np.array(r[0::2], float)) / q, np.cumsum(np.array(r[1::2], float)) / q]).buffer(0)
                 for r in zones_map[zid] if len(r) > 6]
        return unary_union(rings) if rings else Polygon()

    target_ccs = None if country == "world" else set(country.split(","))
    ids = [c["id"] for c in cities if c["id"] in zones_map and (target_ccs is None or c.get("country") in target_ccs)]
    if not ids:
        raise SystemExit(f"No zones found for country {country!r}")
    sq_meta = {sq: (mgrs_approx_bbox(sq), mgrs_crs(sq), mgrs_origin(sq)) for sq in sorted(v7names)}
    sq_buckets: dict[tuple[int, int], list[str]] = {}
    for sq, (sbb, _, _) in sq_meta.items():
        for bx in range(int(math.floor(sbb[0] / 4.0)), int(math.floor(sbb[2] / 4.0)) + 1):
            for by in range(int(math.floor(sbb[1] / 4.0)), int(math.floor(sbb[3] / 4.0)) + 1):
                sq_buckets.setdefault((bx, by), []).append(sq)
    other_cities = [] if target_ccs is None else [c for c in cities if c.get("country") not in target_ccs and c["id"] in zones_map and c.get("box")]
    tr_4326_3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
    sq_block_sets: dict[str, set[tuple[int, int]]] = {}
    cell_land_pieces: dict[tuple[int, int], list[Any]] = {}
    cell_sea_pieces: dict[tuple[int, int], list[Any]] = {}
    zone_lands, land_km2, all_bb = [], 0.0, [180.0, 90.0, -180.0, -90.0]

    # Process per zone so whole-world sea/land is never merged into one geometry.
    for zid in ids:
        zp = zone_poly(zid)
        if zp.is_empty:
            continue
        z_cos = max(0.05, math.cos(math.radians(0.5 * (zp.bounds[1] + zp.bounds[3]))))
        rg = shapely.affinity.scale(shapely.affinity.scale(zp, z_cos, 1.0, origin=(0, 0)).buffer(10.0 / 111.32), 1.0 / z_cos, 1.0, origin=(0, 0))
        rbb = rg.bounds
        all_bb = [min(all_bb[0], rbb[0]), min(all_bb[1], rbb[1]), max(all_bb[2], rbb[2]), max(all_bb[3], rbb[3])]
        others = [zone_poly(c["id"]) for c in other_cities if c["box"][0] < rbb[2] and c["box"][2] > rbb[0] and c["box"][1] < rbb[3] and c["box"][3] > rbb[1]] if other_cities else []
        z_need = zp.union(rg.difference(unary_union(others))) if others else rg
        z_sea = _read_water_polys(water_path, rbb)
        z_land = z_need.difference(z_sea)
        if z_land.is_empty:
            continue
        zone_lands.append(z_land)
        land_km2 += float(shapely.area(z_land) * (111.32 ** 2) * z_cos)
        cand_sqs = {sq for bx in range(int(math.floor(rbb[0] / 4.0)), int(math.floor(rbb[2] / 4.0)) + 1)
                    for by in range(int(math.floor(rbb[1] / 4.0)), int(math.floor(rbb[3] / 4.0)) + 1) for sq in sq_buckets.get((bx, by), ())}
        for sq in cand_sqs:
            sbb, crs, (gx, gy) = sq_meta[sq]
            if sbb[2] < rbb[0] or sbb[0] > rbb[2] or sbb[3] < rbb[1] or sbb[1] > rbb[3]:
                continue
            local = z_land.intersection(box(*sbb))
            if local.is_empty:
                continue
            g_utm = shp_transform(Transformer.from_crs(4326, crs, always_xy=True).transform, local.segmentize(0.02))
            if g_utm.is_empty or not g_utm.intersects(box(gx, gy - 109800.0, gx + 109800.0, gy)):
                continue
            shapely.prepare(g_utm)
            bset = sq_block_sets.setdefault(sq, set())
            for ix in range(22):
                for iy in range(22):
                    if (ix, iy) not in bset and shapely.intersects(g_utm, box(gx + ix * 5120.0, gy - (iy + 1) * 5120.0, gx + (ix + 1) * 5120.0, gy - iy * 5120.0)):
                        bset.add((ix, iy))
        cx0, cy0, cx1, cy1 = *_lonlat_to_tile(rbb[0], rbb[3], CELL_ZOOM), *_lonlat_to_tile(rbb[2], rbb[1], CELL_ZOOM)
        shapely.prepare(z_land)
        shapely.prepare(z_sea)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                cbox = box(*_tile_bounds_4326(CELL_ZOOM, cx, cy))
                if shapely.intersects(z_land, cbox) and not (cl := z_land.intersection(cbox)).is_empty:
                    cell_land_pieces.setdefault((cx, cy), []).append(cl)
                    if not z_sea.is_empty and shapely.intersects(z_sea, cbox) and not (cs := z_sea.intersection(cbox)).is_empty:
                        cell_sea_pieces.setdefault((cx, cy), []).append(cs)

    squares_out: dict[str, Any] = {}
    cell_sq_index: dict[tuple[int, int], list[str]] = {}
    for sq, bset in sorted(sq_block_sets.items()):
        if not bset:
            continue
        _, crs, (gx, gy) = sq_meta[sq]
        b4 = list(transform_bounds(crs, "EPSG:4326", gx, gy - 109800.0, gx + 109800.0, gy))
        squares_out[sq] = {"crs": crs, "origin": [gx, gy], "blocks": sorted([list(b) for b in bset]), "bounds_4326": b4}
        scx0, scy0 = _lonlat_to_tile(max(-180.0, b4[0] - 0.02), min(85.0, b4[3] + 0.02), CELL_ZOOM)
        scx1, scy1 = _lonlat_to_tile(min(180.0, b4[2] + 0.02), max(-85.0, b4[1] - 0.02), CELL_ZOOM)
        for cx in range(scx0, scx1 + 1):
            for cy in range(scy0, scy1 + 1):
                if (cx, cy) in cell_land_pieces:
                    cell_sq_index.setdefault((cx, cy), []).append(sq)

    cells_out: list[dict[str, Any]] = []
    tile_counts = {"z14_inland": 0, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}
    for (cx, cy), lpieces in sorted(cell_land_pieces.items()):
        cell_sqs = sorted(cell_sq_index.get((cx, cy), ()))
        if not cell_sqs:
            continue
        cb = _tile_bounds_4326(CELL_ZOOM, cx, cy)
        max_z = 13 if abs(0.5 * (cb[1] + cb[3])) > HIGH_LAT_CUTOFF else 14
        scale = 2 ** (max_z - CELL_ZOOM)
        inner_px = scale * TILE_PX
        bx0, by0, bx1, by1 = _tile_bounds_3857(CELL_ZOOM, cx, cy)
        res_3857 = (bx1 - bx0) / inner_px
        tr_c = Affine(res_3857, 0.0, bx0, 0.0, -res_3857, by1)
        land_px = rasterize([(shp_transform(tr_4326_3857, g), 1) for g in lpieces], out_shape=(inner_px, inner_px), transform=tr_c, dtype="uint8")
        spieces = cell_sea_pieces.get((cx, cy), [])
        sea_px = rasterize([(shp_transform(tr_4326_3857, g), 1) for g in spieces], out_shape=(inner_px, inner_px), transform=tr_c, dtype="uint8") if spieces else None
        tiles = []
        for dx in range(scale):
            for dy in range(scale):
                if not land_px[dy * TILE_PX : (dy + 1) * TILE_PX, dx * TILE_PX : (dx + 1) * TILE_PX].any():
                    continue
                is_coast = bool(sea_px is not None and sea_px[dy * TILE_PX : (dy + 1) * TILE_PX, dx * TILE_PX : (dx + 1) * TILE_PX].any())
                tiles.append([cx * scale + dx, cy * scale + dy, 1 if is_coast else 0])
                tile_counts[f"z{max_z}_{'coast' if is_coast else 'inland'}"] += 1
        if tiles:
            cells_out.append({"x": cx, "y": cy, "max_zoom": max_z, "squares": cell_sqs, "tiles": tiles})

    total_blocks, n_sq = sum(len(v["blocks"]) for v in squares_out.values()), len(squares_out)
    est_mb = {
        "small": round(n_sq * (AVG_SQ_MB["25"] + AVG_SQ_MB["23"]) / 64.0, 1),
        "years_max": round(n_sq * AVG_SQ_MB["22"] / 64.0, 1),
        "cells_base_25": round(total_blocks * AVG_SQ_MB["25"] * 0.75 / 484.0, 1),
        "cells_base_23": round(total_blocks * AVG_SQ_MB["23"] * 0.75 / 484.0, 1),
    }
    plan_obj: dict[str, Any] = {
        "country": country, "zones": ids, "land_km2": round(land_km2, 1), "bounds_4326": all_bb,
        "squares": squares_out, "cells": cells_out, "tile_counts": tile_counts, "total_blocks": total_blocks, "est_mb": est_mb,
    }
    if country.lower() != "world" and zone_lands:
        land_geo = mapping(unary_union(zone_lands))
        if len(zone_lands) <= 50:
            plan_obj["land_geojson"] = land_geo
        else:
            _write_json_atomic(out_dir / "land.geojson", land_geo)
            plan_obj["land_file"] = "land.geojson"
    _write_json_atomic(out_dir / "plan.json", plan_obj)
    _record_step_report(out_dir, "plan", None, t0, cpu0, squares=n_sq, blocks=total_blocks, cells=len(cells_out), tile_counts=tile_counts, est_mb=est_mb)
    print(f"plan {country}: {len(ids)} zones, {land_km2:.0f} km2 land, {n_sq} squares, {total_blocks} blocks, {len(cells_out)} cells, "
          f"z14={tile_counts['z14_inland']}+{tile_counts['z14_coast']}c, z13(hi-lat)={tile_counts['z13_inland']}+{tile_counts['z13_coast']}c | "
          f"est MB: small ~{est_mb['small']}, years 0..{est_mb['years_max']}, cells base {est_mb['cells_base_25']}..{est_mb['cells_base_23']}", flush=True)


def _measure_edge_steps(info_a: dict[str, Any], arrs_a: tuple[np.ndarray, np.ndarray, np.ndarray],
                        sc_a: look.SquareScore | None, info_b: dict[str, Any],
                        arrs_b: tuple[np.ndarray, np.ndarray, np.ndarray],
                        sc_b: look.SquareScore | None, *, min_ok: int = MIN_STRIP_LAND_PX) -> dict[str, float] | None:
    tr_a, crs_a = Affine(*info_a["T"]), info_a["crs"]
    tr_b, crs_b = Affine(*info_b["T"]), info_b["crs"]
    h_a, w_a = arrs_a[0].shape[:2]
    h_b, w_b = arrs_b[0].shape[:2]

    def _composed(arrs, sc, pix, use_23: bool) -> np.ndarray:
        n25, r23, s = arrs
        return n25.astype(np.float32) if sc is None else look.compose_overview(sc, n25, r23, s, pix, use_23, dilate_holes=False)

    if crs_a == crs_b and abs(tr_a.a - tr_b.a) < 1e-3 and abs(tr_a.e - tr_b.e) < 1e-3:
        dx, dy = round((tr_b.c - tr_a.c) / tr_a.a), round((tr_a.f - tr_b.f) / abs(tr_a.e))
        y0, y1, x0, x1 = max(0, dy), min(h_a, dy + h_b), max(0, dx), min(w_a, dx + w_b)
        if y1 <= y0 or x1 <= x0:
            return None
        sea_ov = arrs_a[2][y0:y1, x0:x1] < 20
        comp_a = {w: _composed(arrs_a, sc_a, abs(tr_a.a), w)[y0:y1, x0:x1] for w in (False, True)}
        comp_b = {w: _composed(arrs_b, sc_b, abs(tr_b.a), w)[y0 - dy : y1 - dy, x0 - dx : x1 - dx] for w in (False, True)}
    else:
        bb_b = transform_bounds(crs_b, crs_a, tr_b.c, tr_b.f + tr_b.e * h_b, tr_b.c + tr_b.a * w_b, tr_b.f)
        ax0, ax1 = max(0, int(math.floor((bb_b[0] - tr_a.c) / tr_a.a))), min(w_a, int(math.ceil((bb_b[2] - tr_a.c) / tr_a.a)))
        ay0, ay1 = max(0, int(math.floor((tr_a.f - bb_b[3]) / abs(tr_a.e)))), min(h_a, int(math.ceil((tr_a.f - bb_b[1]) / abs(tr_a.e))))
        if ay1 <= ay0 or ax1 <= ax0:
            return None
        sub_tr = Affine(tr_a.a, 0.0, tr_a.c + ax0 * tr_a.a, 0.0, tr_a.e, tr_a.f + ay0 * tr_a.e)
        sub_shape = (ay1 - ay0, ax1 - ax0)
        sea_ov = arrs_a[2][ay0:ay1, ax0:ax1] < 20
        comp_a = {w: _composed(arrs_a, sc_a, abs(tr_a.a), w)[ay0:ay1, ax0:ax1] for w in (False, True)}
        comp_b = {w: _reproject_array(_composed(arrs_b, sc_b, abs(tr_b.a), w), tr_b, crs_b, sub_tr, crs_a, sub_shape)
                  for w in (False, True)}

    out: dict[str, float] = {}
    for wa in (False, True):
        for wb in (False, True):
            pa, pb = comp_a[wa], comp_b[wb]
            ok = sea_ov & (pa.max(axis=2) > 0) & (pb.max(axis=2) > 0)
            if int(ok.sum()) < min_ok:
                return None
            out[f"{int(wa)}{int(wb)}"] = round(float(np.abs(np.median(pa[ok], axis=0) - np.median(pb[ok], axis=0)).max()), 3)
    return out


def cmd_small(args: argparse.Namespace) -> None:
    country = args.country
    out_dir = Path(args.dir) if args.dir else _default_out_dir(country)
    with _server_lock(args):
        t0, cpu0 = time.monotonic(), time.process_time()
        plan = _read_json(out_dir / "plan.json")
        land_geom = _plan_land_geom(plan, out_dir)
        water_path = Path(args.water) if args.water else _default_water()
        session = _make_session(args)
        small_dir = out_dir / "small"
        small_dir.mkdir(parents=True, exist_ok=True)

        # Determine each square's finest cell zoom (z13 above lat 50 reads 20 m overview, else z14 reads 10 m).
        sq_max_z: dict[str, int] = {}
        for cell in plan.get("cells", []):
            for sq in cell["squares"]:
                sq_max_z[sq] = max(sq_max_z.get(sq, 13), cell["max_zoom"])

        sq_info: dict[str, Any] = {}
        sq_arrs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        sq_scores: dict[str, look.SquareScore | None] = {}
        blocks_unpacked = 0

        try:
            with progress.Progress(f"small {country}", total=len(plan["squares"])) as prog:
                for sq, sv in sorted(plan["squares"].items()):
                    prog.step(sq)
                    want_cell_m = 20.0 if sq_max_z.get(sq, 14) == 13 else 10.0
                    c25, cog25 = _open_cog(out_dir, sq, "25", args.base, session)
                    try:
                        rgb25, _, tr25, crs25, bun = cog25.read_window(cog25.overview_for_res(80.0))
                        blocks_unpacked += bun
                    finally:
                        c25.close()
                    h, w = rgb25.shape[:2]
                    bb_ll = transform_bounds(crs25, "EPSG:4326", tr25.c, tr25.f + tr25.e * h, tr25.c + tr25.a * w, tr25.f)
                    lat_mid = 0.5 * (bb_ll[1] + bb_ll[3])
                    lvl25, fblks_25, b25_10m = _cog_file_plan(out_dir, sq, "25", args.base, want_cell_m, lat_mid, land_geom)
                    rgb23, bun23, _ = _fetch_overview_on_grid(out_dir, sq, "23", args.base, session, tr25, crs25, (h, w))
                    blocks_unpacked += bun23
                    lvl23, fblks_23, b23_10m = _cog_file_plan(out_dir, sq, "23", args.base, want_cell_m, lat_mid, land_geom)
                    sea = _rasterize_sea(water_path, tr25, crs25, (h, w))
                    for suf, arr in (("25", rgb25), ("23", rgb23), ("sea", sea)):
                        Image.fromarray(arr).save(small_dir / f"{sq}_{suf}.png")

                    pix_m = abs(tr25.a)
                    sc = look.score_square(rgb25, rgb23, sea, pix_m)
                    sq_arrs[sq], sq_scores[sq] = (rgb25, rgb23, sea), sc
                    sq_info[sq] = {
                        "T": list(tr25)[:6], "crs": crs25.to_string(), "shape": [h, w], "pixel_m": pix_m,
                        "bytes_10m_25": b25_10m, "bytes_10m_23": b23_10m,
                        "read_level": {"25": lvl25, "23": lvl23},
                        "file_blocks": {"25": [list(b) for b in fblks_25], "23": [list(b) for b in fblks_23]},
                        "score": None if sc is None else {
                            "value": round(sc.value, 3), "patch": round(sc.patch, 4), "green": round(sc.green, 3),
                            "washed_out": sc.washed_out, "stats_23_to_25": sc.stats_23_to_25.to_dict(),
                            "stats_25_to_toned23": sc.stats_25_to_toned23.to_dict(),
                        },
                    }

            edge_steps: dict[str, dict[str, float]] = {}
            for a, b in neighbour_pairs(sq_info):
                st = _measure_edge_steps(sq_info[a], sq_arrs[a], sq_scores[a], sq_info[b], sq_arrs[b], sq_scores[b])
                if st is not None:
                    edge_steps[f"{a}:{b}"] = st

            _write_json_atomic(out_dir / "small.json", {"country": country, "squares": sq_info, "edge_steps": edge_steps})
        finally:
            _record_step_report(out_dir, "small", session, t0, cpu0, blocks_unpacked=blocks_unpacked)

        print(f"small {country}: fetched {(session.bytes_received if session else 0) / 1e6:.2f} MB in {session.requests if session else 0} reqs, "
              f"{len(edge_steps)} side pairs. Exact uncached land: 2025-26={sum(v['bytes_10m_25'] for v in sq_info.values()) / 1e6:.2f} MB, "
              f"2023={sum(v['bytes_10m_23'] for v in sq_info.values()) / 1e6:.2f} MB", flush=True)


def cmd_years(args: argparse.Namespace) -> None:
    country = args.country
    out_dir = Path(args.dir) if args.dir else _default_out_dir(country)
    with _server_lock(args):
        t0, cpu0 = time.monotonic(), time.process_time()
        plan, small = _read_json(out_dir / "plan.json"), _read_json(out_dir / "small.json")
        land_geom = _plan_land_geom(plan, out_dir)
        session = _make_session(args)

        scores = {sq: (v["score"]["value"] if v["score"] is not None else 0.0) for sq, v in small["squares"].items()}
        locked_25 = frozenset(sq for sq, v in small["squares"].items() if v["score"] and v["score"]["washed_out"])
        edge_steps = {
            tuple(k.split(":")): {(False, False): st["00"], (False, True): st["01"], (True, False): st["10"], (True, True): st["11"]}
            for k, st in small["edge_steps"].items()
        }
        chosen = look.choose_years(scores, edge_steps, locked_25=locked_25)
        small_dir, fill_22_info, needed_blocks = out_dir / "small", {}, {}
        exact_bytes = {"base": 0, "fill_23": 0, "fill_22": 0, "fill_25": 0}
        blocks_unpacked = 0

        try:
            for sq, use_23 in sorted(chosen.items()):
                sv = small["squares"][sq]
                tr80, crs80 = Affine(*sv["T"]), sv["crs"]
                h80, w80 = sv["shape"]
                bb_ll = transform_bounds(crs80, "EPSG:4326", tr80.c, tr80.f + tr80.e * h80, tr80.c + tr80.a * w80, tr80.f)
                lat_mid = 0.5 * (bb_ll[1] + bb_ll[3])
                want_cell_m = 20.0 if any(c["max_zoom"] == 13 for c in plan.get("cells", []) if sq in c["squares"]) else 10.0

                fblks_22: list[tuple[int, int]] = []
                lvl22 = 0
                if use_23:
                    try:
                        rgb22, bun, _ = _fetch_overview_on_grid(out_dir, sq, "22", args.base, session, tr80, crs80, (h80, w80))
                        blocks_unpacked += bun
                    except NotFoundError:
                        fill_22_info[sq] = {"available": False}
                    else:
                        Image.fromarray(rgb22).save(small_dir / f"{sq}_22.png")
                        rgb23 = np.asarray(Image.open(small_dir / f"{sq}_23.png"), dtype=np.uint8)
                        sea = np.asarray(Image.open(small_dir / f"{sq}_sea.png"), dtype=np.uint8)
                        res = look.score_2022_fill(rgb23, rgb22, sea, sv["pixel_m"])
                        lvl22, fblks_22, _ = _cog_file_plan(out_dir, sq, "22", args.base, want_cell_m, lat_mid, land_geom)
                        fill_22_info[sq] = {
                            "available": True, "stats_22_to_23": None if res is None else res[2].to_dict(),
                            "read_level": lvl22, "file_blocks": [list(b) for b in fblks_22],
                        }

                # Fix 2 & 4: compute ONE exact list of needed blocks on each file's own grid, and exact uncached bytes.
                has_22 = bool(fill_22_info.get(sq, {}).get("available", False))
                sm = _load_square_masks(out_dir, sq, sv, use_23, has_22)
                rgb25 = np.asarray(Image.open(small_dir / f"{sq}_25.png"), dtype=np.uint8)
                rgb23 = np.asarray(Image.open(small_dir / f"{sq}_23.png"), dtype=np.uint8)
                fblks_25 = [tuple(b) for b in sv["file_blocks"]["25"]]
                fblks_23 = [tuple(b) for b in sv["file_blocks"]["23"]]
                lvl25, lvl23 = sv["read_level"]["25"], sv["read_level"]["23"]

                def _mask_file_blocks(yr: str, lvl: int, mask_80: np.ndarray, allowed: list[tuple[int, int]]) -> list[tuple[int, int]]:
                    if not allowed or not np.any(mask_80 > 1e-3):
                        return []
                    rc, cog = _open_cog(out_dir, sq, yr, args.base, session=None)
                    try:
                        return cog.blocks_overlapping_80m_mask(lvl, mask_80, tr80, crs80, allowed)
                    finally:
                        rc.close()

                def _planned_bytes(yr: str, lvl: int, blks: list[tuple[int, int]]) -> int:
                    if not blks:
                        return 0
                    rc, cog = _open_cog(out_dir, sq, yr, args.base, session=None)
                    try:
                        return cog.planned_fetch_bytes(lvl, blks)
                    finally:
                        rc.close()

                # Findings 2 & 3 (R3): one hole definition (on planned land) + blocks chosen from 200 m widened hole.
                land_80 = _rasterize_land_mask(land_geom, tr80, crs80, (h80, w80))
                pix_80 = sv["pixel_m"]
                sq_need: dict[str, list[list[int]]] = {"base": [], "fill_23": [], "fill_22": [], "fill_25": []}
                if not use_23:
                    sq_need["base"] = [list(b) for b in fblks_25]
                    if not sm["washed_out"]:
                        wh25 = look.widened_hole_mask(rgb25, pix_80, land_mask=land_80).astype(np.float32)
                        m_need_23 = np.maximum(sm["m25_flag"], wh25)
                        sq_need["fill_23"] = [list(b) for b in _mask_file_blocks("23", lvl23, m_need_23, fblks_23)]
                else:
                    sq_need["base"] = [list(b) for b in fblks_23]
                    wh23 = look.widened_hole_mask(rgb23, pix_80, land_mask=land_80).astype(np.float32)
                    if has_22:
                        m_need_22 = np.maximum(sm["m23_from_22"], wh23)
                        sq_need["fill_22"] = [list(b) for b in _mask_file_blocks("22", lvl22, m_need_22, fblks_22)]
                        rgb22_80 = np.asarray(Image.open(small_dir / f"{sq}_22.png"), dtype=np.uint8)
                        rem_h = (look.hole_mask(rgb23, land_mask=land_80) & (rgb22_80.max(axis=2) == 0))
                        rem_wh = (look.soft_hole_mask(rem_h, pix_80) > 1e-3).astype(np.float32)
                    else:
                        rem_wh = wh23
                    m_need_25 = np.maximum(sm["m23_from_25"], rem_wh)
                    sq_need["fill_25"] = [list(b) for b in _mask_file_blocks("25", lvl25, m_need_25, fblks_25)]
                needed_blocks[sq] = sq_need

                exact_bytes["base"] += _planned_bytes("23" if use_23 else "25", lvl23 if use_23 else lvl25, [tuple(b) for b in sq_need["base"]])
                exact_bytes["fill_23"] += _planned_bytes("23", lvl23, [tuple(b) for b in sq_need["fill_23"]])
                exact_bytes["fill_22"] += _planned_bytes("22", lvl22, [tuple(b) for b in sq_need["fill_22"]])
                exact_bytes["fill_25"] += _planned_bytes("25", lvl25, [tuple(b) for b in sq_need["fill_25"]])

            extra_cap_bytes = int(args.extra_hole_mb * 1_000_000)
            years_data = {
                "country": country, "rule_version": look.RULE_VERSION,
                "chosen": {sq: ("2023" if u else "2025-26") for sq, u in sorted(chosen.items())},
                "fill_22": fill_22_info, "needed_blocks": needed_blocks, "exact_bytes": exact_bytes,
                "extra_hole_cap_bytes": extra_cap_bytes,
            }
            _write_json_atomic(out_dir / "years.json", years_data)
            _write_json_atomic(out_dir / "extra_hole_bytes.json", {"bytes": 0})
        finally:
            _record_step_report(out_dir, "years", session, t0, cpu0, blocks_unpacked=blocks_unpacked)

        tot_mb = sum(exact_bytes.values()) / 1e6
        print(f"years {country}: {years_data['chosen']} | 2022 overviews {(session.bytes_received if session else 0) / 1e6:.2f} MB | "
              f"exact cells uncached (from 80 m): base {exact_bytes['base'] / 1e6:.2f} + fill23 {exact_bytes['fill_23'] / 1e6:.2f} + "
              f"fill22 {exact_bytes['fill_22'] / 1e6:.2f} + fill25 {exact_bytes['fill_25'] / 1e6:.2f} = {tot_mb:.2f} MB", flush=True)
        print(f"  cells may add up to {extra_cap_bytes / 1e6:.1f} MB for smaller holes visible only at 10 m.", flush=True)


def _open_tiles_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS cells (z INTEGER NOT NULL, x INTEGER NOT NULL, y INTEGER NOT NULL, hash TEXT NOT NULL, z11_png BLOB, PRIMARY KEY (z, x, y))")
        conn.execute("CREATE TABLE IF NOT EXISTS tiles (z INTEGER NOT NULL, x INTEGER NOT NULL, y INTEGER NOT NULL, coast INTEGER NOT NULL, webp BLOB NOT NULL, PRIMARY KEY (z, x, y))")
        for k, v in (("attribution", ATTRIBUTION), ("attribution_links", ATTRIBUTION_LINKS),
                     ("water_attribution", WATER_ATTRIBUTION), ("rule_version", look.RULE_VERSION)):
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (k, v))
    return conn


def _cell_hash(cell_squares: list[str], years: dict[str, Any]) -> str:
    payload = [look.RULE_VERSION, WEBP_QUALITY, [(sq, years["chosen"][sq], years["fill_22"].get(sq, {}).get("available", False)) for sq in sorted(cell_squares)]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _low_hash(cell_hashes: list[tuple[int, int, str]]) -> str:
    return hashlib.sha256(json.dumps(sorted(cell_hashes), separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _encode_img(rgba: np.ndarray, fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format=fmt, **({"quality": WEBP_QUALITY} if fmt == "WEBP" else {}))
    return buf.getvalue()


_downsample_rgba_2x = look.downsample_rgba_2x
_composite_over_sea = look.composite_over_sea


def _load_square_masks(out_dir: Path, sq: str, sv: dict[str, Any], use_23: bool, has_22: bool) -> dict[str, Any]:
    small_dir = out_dir / "small"
    rgb25, rgb23 = np.asarray(Image.open(small_dir / f"{sq}_25.png"), dtype=np.uint8), np.asarray(Image.open(small_dir / f"{sq}_23.png"), dtype=np.uint8)
    sea = np.asarray(Image.open(small_dir / f"{sq}_sea.png"), dtype=np.uint8)
    p22 = small_dir / f"{sq}_22.png"
    rgb22 = np.asarray(Image.open(p22), dtype=np.uint8) if (has_22 and p22.exists()) else None
    sc = look.score_square(rgb25, rgb23, sea, sv["pixel_m"])
    m25, m23_22, m23_25, st22 = look.build_fill_masks(sc, rgb25, rgb23, sea, sv["pixel_m"], use_23, img_22=rgb22)
    return {
        "T": Affine(*sv["T"]), "crs": sv["crs"], "rgb25": rgb25, "rgb23": rgb23, "rgb22": rgb22, "sea": sea, "sc": sc,
        "m25_flag": m25, "m23_from_22": m23_22, "m23_from_25": m23_25,
        "edge_km": look.edge_distance_km(rgb25.shape[:2], abs(sv["T"][0]), abs(sv["T"][4])),
        "stats_23_to_25": sc.stats_23_to_25 if sc else None, "stats_22_to_23": st22,
        "stats_25_to_toned23": sc.stats_25_to_toned23 if sc else None, "washed_out": sc.washed_out if sc else False,
    }


def cmd_cells(args: argparse.Namespace) -> None:
    if args.workers != 1:
        raise SystemExit(f"--workers {args.workers} is not implemented yet (use --workers 1)")
    country = args.country
    out_dir = Path(args.dir) if args.dir else _default_out_dir(country)
    with _server_lock(args):
        t0, cpu0 = time.monotonic(), time.process_time()
        plan, small, years = _read_json(out_dir / "plan.json"), _read_json(out_dir / "small.json"), _read_json(out_dir / "years.json")
        land_geom = _plan_land_geom(plan, out_dir)
        water_path = Path(args.water) if args.water else _default_water()
        session = _make_session(args)
        conn = _open_tiles_db(out_dir / "tiles.sqlite")
        sq_masks_cache: dict[str, dict[str, Any]] = {}
        blocks_unpacked = pixels_bent = tiles_packed = 0
        extra_ledger = out_dir / "extra_hole_bytes.json"
        extra_hole_bytes = int(_read_json(extra_ledger).get("bytes", 0)) if extra_ledger.exists() else 0
        extra_hole_cap = int(years.get("extra_hole_cap_bytes", int(DEFAULT_EXTRA_HOLE_MB * 1_000_000)))

        sq_cells: dict[str, set[tuple[int, int]]] = {}
        expected_hashes: dict[tuple[int, int], str] = {}
        for cell in plan["cells"]:
            expected_hashes[(cell["x"], cell["y"])] = _cell_hash(cell["squares"], years)
            for sq in cell["squares"]:
                sq_cells.setdefault(sq, set()).add((cell["x"], cell["y"]))

        try:
            # Remove stale cell rows and their z11..14 tiles in one transaction.
            stale_xy = [(x, y) for x, y in conn.execute("SELECT x, y FROM cells WHERE z = ?", (CELL_ZOOM,)).fetchall() if (x, y) not in expected_hashes]
            if stale_xy:
                with conn:
                    for x, y in stale_xy:
                        _delete_cell_tiles(conn, x, y)
                        conn.execute("DELETE FROM cells WHERE z = ? AND x = ? AND y = ?", (CELL_ZOOM, x, y))
            with progress.Progress(f"cells {country}", total=len(plan["cells"])) as prog:
                for cell in plan["cells"]:
                    cx, cy, max_z = cell["x"], cell["y"], cell["max_zoom"]
                    chash = expected_hashes[(cx, cy)]
                    existing = conn.execute("SELECT hash FROM cells WHERE z = ? AND x = ? AND y = ?", (CELL_ZOOM, cx, cy)).fetchone()
                    if existing and existing[0] == chash:
                        prog.step(f"{cx}/{cy} (cached)")
                        continue
                    prog.step(f"{cx}/{cy} z{max_z}")

                    inner_px = (2 ** (max_z - CELL_ZOOM)) * TILE_PX
                    full_px = inner_px + 2 * MARGIN_PX
                    bx0, _, bx1, by1 = _tile_bounds_3857(CELL_ZOOM, cx, cy)
                    res_3857 = (bx1 - bx0) / inner_px
                    tr_cell = Affine(res_3857, 0.0, bx0 - MARGIN_PX * res_3857, 0.0, -res_3857, by1 + MARGIN_PX * res_3857)
                    bb_3857 = (tr_cell.c, tr_cell.f + tr_cell.e * full_px, tr_cell.c + tr_cell.a * full_px, tr_cell.f)
                    cb4326 = _tile_bounds_4326(CELL_ZOOM, cx, cy)
                    lat_c = 0.5 * (cb4326[1] + cb4326[3])
                    pixel_m = res_3857 * math.cos(math.radians(lat_c))
                    land_c = _rasterize_land_mask(land_geom, tr_cell, "EPSG:3857", (full_px, full_px))

                    layers: list[tuple[np.ndarray, np.ndarray]] = []
                    for sq in cell["squares"]:
                        use_23 = years["chosen"][sq] == "2023"
                        f22_meta = years["fill_22"].get(sq, {})
                        has_22 = bool(f22_meta.get("available", False))
                        sv = small["squares"][sq]
                        if sq not in sq_masks_cache:
                            sq_masks_cache[sq] = _load_square_masks(out_dir, sq, sv, use_23, has_22)
                        sm = sq_masks_cache[sq]
                        sq_need = years["needed_blocks"][sq]

                        def _read_level(yr: str) -> int:
                            return f22_meta["read_level"] if yr == "22" else sv["read_level"][yr]

                        def _file_land_set(yr: str) -> set[tuple[int, int]]:
                            raw_b = f22_meta.get("file_blocks", []) if yr == "22" else sv["file_blocks"][yr]
                            return {tuple(b) for b in raw_b}

                        def _fetch_reproject(yr: str, file_blocks: list[tuple[int, int]], *, extra_blocks: set[tuple[int, int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
                            nonlocal blocks_unpacked, pixels_bent, extra_hole_bytes
                            if not file_blocks:
                                return np.zeros((full_px, full_px, 3), dtype=np.float32), np.zeros((full_px, full_px), dtype=bool)
                            lvl = _read_level(yr)
                            rc, cog = _open_cog(out_dir, sq, yr, args.base, session)
                            try:
                                if extra_blocks:
                                    add_b = cog.planned_fetch_bytes(lvl, extra_blocks)
                                    if extra_hole_bytes + add_b > extra_hole_cap:
                                        raise CapReached(
                                            f"Extra 10 m hole fills would exceed budget {extra_hole_cap / 1e6:.1f} MB "
                                            f"(used {extra_hole_bytes / 1e6:.2f} MB, next {add_b / 1e6:.2f} MB)"
                                        )
                                    extra_hole_bytes += add_b
                                    _write_json_atomic(extra_ledger, {"bytes": extra_hole_bytes})
                                arr, fmask, tr_s, crs_s, bun = cog.read_window(
                                    lvl, transform_bounds("EPSG:3857", cog.crs, *bb_3857), allowed_blocks=set(file_blocks)
                                )
                                blocks_unpacked += bun
                            finally:
                                rc.close()
                            if arr.size == 0:
                                return np.zeros((full_px, full_px, 3), dtype=np.float32), np.zeros((full_px, full_px), dtype=bool)
                            pixels_bent += full_px * full_px
                            rgb_c = _reproject_array(arr, tr_s, crs_s, tr_cell, "EPSG:3857", (full_px, full_px))
                            fm_c = _reproject_array(fmask, tr_s, crs_s, tr_cell, "EPSG:3857", (full_px, full_px), Resampling.nearest) > 0.5
                            return rgb_c, fm_c

                        def _widened_hole_blocks(yr: str, widened_mask: np.ndarray) -> list[tuple[int, int]]:
                            if not widened_mask.any():
                                return []
                            rc, cog = _open_cog(out_dir, sq, yr, args.base, session=None)
                            try:
                                return cog.blocks_for_pixel_mask(_read_level(yr), widened_mask, tr_cell, _file_land_set(yr))
                            finally:
                                rc.close()

                        aux = _reproject_array(np.dstack([sm["edge_km"], sm["m25_flag"], sm["m23_from_22"], sm["m23_from_25"]]),
                                               sm["T"], sm["crs"], tr_cell, "EPSG:3857", (full_px, full_px))
                        edge_c, m25_c, m23_22_c, m23_25_c = aux[..., 0], np.clip(aux[..., 1], 0, 1), np.clip(aux[..., 2], 0, 1), np.clip(aux[..., 3], 0, 1)
                        base_blks = [tuple(b) for b in sq_need["base"]]

                        if not use_23:
                            img25, fetched_25 = _fetch_reproject("25", base_blks)
                            wh_25 = look.widened_hole_mask(img25, pixel_m, valid_mask=fetched_25 & (edge_c > 0), land_mask=land_c)
                            planned_23 = {tuple(b) for b in sq_need["fill_23"]}
                            extra_23 = set(_widened_hole_blocks("23", wh_25)) - planned_23
                            if not sm["washed_out"] and (planned_23 or extra_23):
                                img23, fetched_23 = _fetch_reproject("23", sorted(planned_23 | extra_23), extra_blocks=extra_23 or None)
                            else:
                                img23, fetched_23 = np.zeros_like(img25), np.zeros((full_px, full_px), dtype=bool)
                            rgb = look.compose_square(
                                img25, img23, False, mask_25_flag=m25_c, stats_23_to_25=sm["stats_23_to_25"],
                                washed_out=sm["washed_out"], pixel_m=pixel_m, valid_mask=fetched_25, land_mask=land_c,
                                fill_valid_23=fetched_23,
                            )
                        else:
                            img23, fetched_23 = _fetch_reproject("23", base_blks)
                            wh_23 = look.widened_hole_mask(img23, pixel_m, valid_mask=fetched_23 & (edge_c > 0), land_mask=land_c)
                            planned_22 = {tuple(b) for b in sq_need["fill_22"]}
                            extra_22 = set(_widened_hole_blocks("22", wh_23)) - planned_22 if has_22 else set()
                            if has_22 and (planned_22 or extra_22):
                                img22, fetched_22 = _fetch_reproject("22", sorted(planned_22 | extra_22), extra_blocks=extra_22 or None)
                            else:
                                img22, fetched_22 = None, None
                            h23 = look.hole_mask(img23, valid_mask=fetched_23 & (edge_c > 0), land_mask=land_c)
                            rem_h = h23 if img22 is None else (h23 & (~(fetched_22 & (img22.max(axis=2) > 0))))
                            rem_wh = (look.soft_hole_mask(rem_h, pixel_m) > 1e-3) if rem_h.any() else np.zeros_like(h23)
                            planned_25 = {tuple(b) for b in sq_need["fill_25"]}
                            extra_25 = set(_widened_hole_blocks("25", rem_wh)) - planned_25
                            if planned_25 or extra_25:
                                img25, fetched_25 = _fetch_reproject("25", sorted(planned_25 | extra_25), extra_blocks=extra_25 or None)
                            else:
                                img25, fetched_25 = np.zeros_like(img23), np.zeros((full_px, full_px), dtype=bool)
                            rgb = look.compose_square(
                                img25, img23, True, img_22=img22, mask_23_from_22=m23_22_c, mask_23_from_25=m23_25_c,
                                stats_22_to_23=sm["stats_22_to_23"], stats_25_to_toned23=sm["stats_25_to_toned23"],
                                pixel_m=pixel_m, valid_mask=fetched_23, land_mask=land_c,
                                fill_valid_22=fetched_22, fill_valid_25=fetched_25,
                            )

                        layers.append((rgb, np.where(rgb.max(axis=2) > 0, edge_c, 0.0)))

                    blended, valid = look.blend_squares(layers, strip_km=look.BLEND_STRIP_KM)
                    sea = _rasterize_sea(water_path, tr_cell, "EPSG:3857", (full_px, full_px))
                    alpha = np.where(valid, (1.0 - np.clip(gaussian_filter((sea > 0).astype(np.float32), 0.7), 0, 1)) * 255.0, 0.0)
                    s0, s1 = MARGIN_PX, MARGIN_PX + inner_px
                    rgba = np.rint(np.concatenate([np.clip(blended[s0:s1, s0:s1], 0, 255), np.clip(alpha[s0:s1, s0:s1, None], 0, 255)], axis=-1)).astype(np.uint8)

                    tile_rows: list[tuple[int, int, int, int, bytes]] = []
                    cur = rgba
                    for z in range(max_z, CELL_ZOOM - 1, -1):
                        zs = 2 ** (z - CELL_ZOOM)
                        for dx in range(zs):
                            for dy in range(zs):
                                patch = cur[dy * TILE_PX : (dy + 1) * TILE_PX, dx * TILE_PX : (dx + 1) * TILE_PX]
                                if patch[..., 3].max() == 0:
                                    continue
                                tile_rows.append((z, cx * zs + dx, cy * zs + dy, 1 if patch[..., 3].min() < 255 else 0, _encode_img(patch, "WEBP")))
                                tiles_packed += 1
                        if z > CELL_ZOOM:
                            cur = _downsample_rgba_2x(cur)

                    with conn:
                        _delete_cell_tiles(conn, cx, cy)
                        conn.executemany("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (?, ?, ?, ?, ?)", tile_rows)
                        conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)",
                                     (CELL_ZOOM, cx, cy, chash, sqlite3.Binary(_encode_img(cur, "PNG"))))

                    if args.tidy:
                        done = {
                            (x, y) for x, y, h in conn.execute("SELECT x, y, hash FROM cells WHERE z = ?", (CELL_ZOOM,)).fetchall()
                            if expected_hashes.get((x, y)) == h
                        }
                        for sq in cell["squares"]:
                            if sq_cells.get(sq, set()).issubset(done):
                                for yr in ("25", "23", "22"):
                                    p = out_dir / "cache" / f"{sq}_{yr}.sqlite"
                                    for suf in ("", "-wal", "-shm"):
                                        if (fp := Path(str(p) + suf)).exists():
                                            fp.unlink()
        finally:
            conn.close()
            _record_step_report(out_dir, "cells", session, t0, cpu0, blocks_unpacked=blocks_unpacked,
                                mpix_bent=round(pixels_bent / 1e6, 2), tiles_packed=tiles_packed)

        print(f"cells {country}: fetched {(session.bytes_received if session else 0) / 1e6:.2f} MB in {session.requests if session else 0} reqs, "
              f"packed {tiles_packed} tiles, {pixels_bent / 1e6:.1f} Mpx bent", flush=True)


def cmd_low(args: argparse.Namespace) -> None:
    t0, cpu0, country = time.monotonic(), time.process_time(), args.country
    out_dir = Path(args.dir) if args.dir else _default_out_dir(country)
    conn, all_rows = _open_tiles_db(out_dir / "tiles.sqlite"), []
    try:
        rows = conn.execute("SELECT x, y, hash, z11_png FROM cells WHERE z = ?", (CELL_ZOOM,)).fetchall()
        lhash = _low_hash([(x, y, h) for x, y, h, _ in rows])
        cur = {(x, y): np.asarray(Image.open(io.BytesIO(blob)).convert("RGBA"), dtype=np.uint8) for x, y, _, blob in rows if blob}
        for z in range(CELL_ZOOM - 1, -1, -1):
            parents: dict[tuple[int, int], np.ndarray] = {}
            for (x, y), img in cur.items():
                canvas = parents.setdefault((x // 2, y // 2), np.zeros((TILE_PX * 2, TILE_PX * 2, 4), dtype=np.uint8))
                ox, oy = (x % 2) * TILE_PX, (y % 2) * TILE_PX
                canvas[oy : oy + TILE_PX, ox : ox + TILE_PX] = img
            nxt: dict[tuple[int, int], np.ndarray] = {}
            for (px, py), canvas in parents.items():
                if (down := _downsample_rgba_2x(canvas))[..., 3].max() > 0:
                    nxt[(px, py)] = down
                    all_rows.append((z, px, py, 1 if down[..., 3].min() < 255 else 0, _encode_img(down, "WEBP")))
            cur = nxt
        with conn:
            conn.execute("DELETE FROM tiles WHERE z < ?", (CELL_ZOOM,))
            conn.executemany("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (?, ?, ?, ?, ?)", all_rows)
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (lhash,))
    finally:
        conn.close()
        _record_step_report(out_dir, "low", None, t0, cpu0, tiles_packed=len(all_rows))
    print(f"low {country}: packed {len(all_rows)} tiles (z10..z0)", flush=True)


def _tile_stats_from_db(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT z, coast, COUNT(*), COALESCE(SUM(LENGTH(webp)), 0) FROM tiles GROUP BY z, coast ORDER BY z, coast").fetchall()
    finally:
        conn.close()
    by_zoom: dict[str, Any] = {}
    for z, coast, cnt, nbytes in rows:
        e = by_zoom.setdefault(str(z), {"inland_tiles": 0, "inland_bytes": 0, "coast_tiles": 0, "coast_bytes": 0})
        e["coast_tiles" if coast else "inland_tiles"], e["coast_bytes" if coast else "inland_bytes"] = cnt, nbytes
    return by_zoom

def cmd_report(args: argparse.Namespace) -> None:
    country, out_dir = args.country, Path(args.dir) if args.dir else _default_out_dir(args.country)
    rp, by_zoom = out_dir / "report.json", _tile_stats_from_db(out_dir / "tiles.sqlite")
    rep = _read_json(rp) if rp.exists() else {"steps": {}}
    rep["tiles_by_zoom"] = by_zoom
    _write_json_atomic(rp, rep)
    print(f"=== Report: {country} ===")
    for step, info in rep.get("steps", {}).items():
        print(f"  {step:6s}: {info.get('bytes', 0) / 1e6:6.2f} MB | {info.get('requests', 0):4d} reqs | wait {info.get('wait_s', 0):5.1f}s | pace {info.get('pace_s', 0):5.1f}s | cpu {info.get('cpu_s', 0):5.1f}s")
    tot_t = tot_b = 0
    for zk in sorted(by_zoom, key=int):
        e = by_zoom[zk]
        t, b = e["inland_tiles"] + e["coast_tiles"], e["inland_bytes"] + e["coast_bytes"]
        tot_t, tot_b = tot_t + t, tot_b + b
        print(f"  z{int(zk):2d}: {t:6d} tiles ({e['inland_tiles']} inland, {e['coast_tiles']} coast) | {b / 1e6:6.2f} MB (avg {b / max(1, t) / 1024:.2f} KB)")
    print(f"  TOTAL: {tot_t} tiles, {tot_b / 1e6:.2f} MB")

def cmd_world(args: argparse.Namespace) -> None:
    country, c_dir = args.country, Path(args.dir) if args.dir else _default_out_dir(args.country)
    w_dir = Path(args.world_dir) if args.world_dir else _default_out_dir("world")
    rep, c_plan, w_plan, by_zoom = _read_json(c_dir / "report.json"), _read_json(c_dir / "plan.json"), _read_json(w_dir / "plan.json"), _tile_stats_from_db(c_dir / "tiles.sqlite")
    z14_c = by_zoom.get("14", {})
    coast_ratio = (z14_c["coast_bytes"] / z14_c["coast_tiles"]) / max(1.0, z14_c["inland_bytes"] / z14_c["inland_tiles"]) if z14_c.get("inland_tiles", 0) > 0 and z14_c.get("coast_tiles", 0) > 0 else 1.0
    hi_b = sum(by_zoom.get(str(z), {}).get("inland_bytes", 0) + by_zoom.get(str(z), {}).get("coast_bytes", 0) for z in (13, 14))
    lo_b = sum(by_zoom.get(str(z), {}).get("inland_bytes", 0) + by_zoom.get(str(z), {}).get("coast_bytes", 0) for z in range(13))
    lo_mult, wtc = 1.0 + lo_b / max(1, hi_b), w_plan["tile_counts"]
    gb_mid = ((wtc["z14_inland"] + wtc["z14_coast"] * coast_ratio) * WORLD_Z14_KB + (wtc["z13_inland"] + wtc["z13_coast"] * coast_ratio) * WORLD_Z13_KB) * 1024 / 1e9 * lo_mult
    c_blocks, w_blocks, mbps = max(1, c_plan["total_blocks"]), w_plan["total_blocks"], args.assumed_mbps
    tb_mid = (sum(s.get("bytes", 0) for s in rep.get("steps", {}).values()) / c_blocks) * w_blocks / 1e12
    cpu_mid = (sum(s.get("cpu_s", 0.0) for s in rep.get("steps", {}).values()) / c_blocks) * w_blocks / 3600.0
    print(f"=== World estimate from {country} ({c_blocks} -> {w_blocks} blocks, {len(w_plan['squares'])} squares) ===\n"
          f"  Download:   {tb_mid * 0.8:.2f} to {tb_mid * 1.25:.2f} TB\n"
          f"  Finished:   {gb_mid * (1 - WORLD_Z14_REL_ERR):.1f} to {gb_mid * (1 + WORLD_Z14_REL_ERR):.1f} GB (34-place inland +-13%, coast x{coast_ratio:.2f}, low-z x{lo_mult:.2f})\n"
          f"  CPU work:   {cpu_mid * 0.8:.0f} to {cpu_mid * 1.25:.0f} core-hours\n"
          f"  Fetch time: {tb_mid * 0.8 * 1e6 / mbps / 3600:.1f} to {tb_mid * 1.25 * 1e6 / mbps / 3600:.1f} hours (assumed {mbps:.1f} MB/s)")


def _stitch_tiles(db_path: Path, z: int, bbox_4326: tuple[float, float, float, float]) -> tuple[np.ndarray, Affine]:
    tx0, ty0 = _lonlat_to_tile(bbox_4326[0], bbox_4326[3], z)
    tx1, ty1 = _lonlat_to_tile(bbox_4326[2], bbox_4326[1], z)
    canvas = np.zeros(((ty1 - ty0 + 1) * TILE_PX, (tx1 - tx0 + 1) * TILE_PX, 4), dtype=np.uint8)
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT x, y, webp FROM tiles WHERE z = ? AND x BETWEEN ? AND ? AND y BETWEEN ? AND ?", (z, tx0, tx1, ty0, ty1)).fetchall()
    finally:
        conn.close()
    for x, y, blob in rows:
        canvas[(y - ty0) * TILE_PX : (y - ty0 + 1) * TILE_PX, (x - tx0) * TILE_PX : (x - tx0 + 1) * TILE_PX] = np.asarray(Image.open(io.BytesIO(blob)).convert("RGBA"), dtype=np.uint8)
    bx0, _, bx1, by1 = _tile_bounds_3857(z, tx0, ty0)
    res = (bx1 - bx0) / TILE_PX
    return canvas, Affine(res, 0.0, bx0, 0.0, -res, by1)


def cmd_sheet(args: argparse.Namespace) -> None:
    country, out_dir = args.country, Path(args.dir) if args.dir else _default_out_dir(args.country)
    db_path, samples = out_dir / "tiles.sqlite", Path(args.samples) if args.samples else _default_samples()
    out_png = Path(args.out) if args.out else twpaths.maps() / "artifacts" / "trainworld" / "review" / ("satellite-hongkong.png" if country.upper() == "HK" else f"satellite-{country.lower()}.png")
    size = 512  # 512 x 512 native z14 pixels (~4.5 km across at HK latitude)
    spots: list[tuple[str, float, float]] = (
        [("Kowloon / Harbour", 22.31, 114.17), ("114E border", 22.30, 114.00), ("Lantau hills", 22.26, 113.92)]
        if country.upper() == "HK"
        else [(country, 0.5 * (b[1] + b[3]), 0.5 * (b[0] + b[2])) for b in [_read_json(out_dir / "plan.json")["bounds_4326"]]]
    )
    hk_ref_path, hk_led_path = samples / "egrule-16" / "Hong Kong_rule.png", samples / "egold" / "ledger.json"
    ref_arr = ref_tr = ref_crs = None
    if country.upper() == "HK" and hk_ref_path.exists() and hk_led_path.exists() and "Hong Kong" in (led := _read_json(hk_led_path)["grid"]):
        ref_arr = np.asarray(Image.open(hk_ref_path).convert("RGB"), dtype=np.float32)
        ref_tr, ref_crs = Affine(*led["Hong Kong"]["T"]), led["Hong Kong"]["crs"]
    has_ref = ref_arr is not None
    cols = 3 if has_ref else 2
    sh, z14_res = Image.new("RGB", (cols * size + (cols - 1) * 8, len(spots) * (size + 28)), "white"), (2.0 * 20037508.342789244) / ((2 ** 14) * TILE_PX)
    draw = ImageDraw.Draw(sh)

    for row_i, (label, lat, lon) in enumerate(spots):
        y, col = row_i * (size + 28), 0
        cx_m, cy_m = (v[0] for v in warp_transform("EPSG:4326", "EPSG:3857", [lon], [lat]))
        half_m = 0.5 * size * z14_res
        dst_tr = Affine(z14_res, 0.0, cx_m - half_m, 0.0, -z14_res, cy_m + half_m)
        bb4326 = transform_bounds("EPSG:3857", "EPSG:4326", cx_m - half_m, cy_m - half_m, cx_m + half_m, cy_m + half_m)
        if has_ref and ref_arr is not None:
            cov = _reproject_array(np.ones(ref_arr.shape[:2], dtype=np.float32), ref_tr, ref_crs, dst_tr, "EPSG:3857", (size, size))
            proj = _reproject_array(ref_arr, ref_tr, ref_crs, dst_tr, "EPSG:3857", (size, size))
            im_ref = Image.fromarray(np.rint(np.clip(np.where(cov[..., None] > 0.5, proj, 180.0), 0, 255)).astype(np.uint8))
            if bool((cov <= 0.5).any()):
                ys, xs = np.nonzero(cov <= 0.5)
                ImageDraw.Draw(im_ref).text((int(xs.mean()) - 28, int(ys.mean()) - 6), "no sample", fill="black")
            draw.text((4, y + 4), f"{label} (accepted sample)", fill="black")
            sh.paste(im_ref, (0, y + 24))
            col = 1
        for offset, z in ((0, 12), (1, 14)):
            rgba, tr_z = _stitch_tiles(db_path, z, bb4326)
            crop = _reproject_array(_composite_over_sea(rgba).astype(np.float32), tr_z, "EPSG:3857", dst_tr, "EPSG:3857", (size, size),
                                    Resampling.nearest if z == 14 else Resampling.bilinear)
            draw.text(((col + offset) * (size + 8) + 4, y + 4), f"{label} (z{z}, 1:1)" if z == 14 else f"{label} (z{z})", fill="black")
            sh.paste(Image.fromarray(np.rint(np.clip(crop, 0, 255)).astype(np.uint8)), ((col + offset) * (size + 8), y + 24))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sh.save(out_png)
    print(f"sheet saved: {out_png}", flush=True)


def _webp_roundtrip(rgb: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)).save(buf, format="WEBP", quality=CHECK_WEBP_QUALITY)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)


def _compare_block_medians(ours: np.ndarray, accepted: np.ndarray, sea: np.ndarray, k: int) -> tuple[float, float, float, float]:
    return look.compare_block_medians(ours, accepted, _webp_roundtrip(np.asarray(accepted, dtype=np.float32)), sea, k)


def _check_samples(samples_dir: Path, seams_png: Path) -> bool:
    eg40, egold, egrule = samples_dir / "eg40", samples_dir / "egold", samples_dir / "egrule-16"
    eg160, eg40s = samples_dir / "eg160", samples_dir / "eg40s"
    grid = _read_json(egold / "ledger.json")["grid"]
    ok_all, year_ok, pic_ok, exempt = True, 0, 0, []

    print("=== Check 1 & 2a: 40 city samples ===")
    for city, info in grid.items():
        p25, p23, psea, pacc = eg40 / f"{city}_eg.png", egold / f"{city}_2023.png", egold / f"{city}_sea.png", egrule / f"{city}_rule.png"
        if not (p25.exists() and p23.exists() and psea.exists() and pacc.exists()):
            ok_all = False
            print(f"  FAIL missing sample files for {city}")
            continue
        n25 = np.asarray(Image.open(p25).convert("RGB"), dtype=np.float32)
        r23 = np.asarray(Image.open(p23).convert("RGB"), dtype=np.float32)
        p22 = egold / f"{city}_2022.png"
        r22 = np.asarray(Image.open(p22).convert("RGB"), dtype=np.float32) if p22.exists() else None
        sea = np.asarray(Image.open(psea), dtype=np.uint8)
        acc = np.asarray(Image.open(pacc).convert("RGB"), dtype=np.float32)
        pix_m = abs(info["T"][0])
        k = look.block_px(pix_m)
        sc = look.score_square(n25, r23, sea, pix_m, wash=True)
        use_23 = bool(sc is not None and sc.value > look.T_USE)
        if use_23 == (city in EXPECTED_40_2023):
            year_ok += 1
        else:
            ok_all = False
            print(f"  FAIL year {city}: got {'2023' if use_23 else '2025-26'} (score={sc.value if sc else None})")

        def _render(snow: bool, wc_on: bool) -> np.ndarray:
            out = look.compose_overview(sc, n25, r23, sea, pix_m, use_23, img_22=r22, snow=snow, wc_on=wc_on)
            w_sea = np.clip(gaussian_filter((sea > 0).astype(np.float32), 0.7), 0.0, 1.0)[..., None]
            return out * (1.0 - w_sea) + look.SEA_COLOR * w_sea

        om, wm, op95, wp95 = _compare_block_medians(_render(True, True), acc, sea, k)
        if om <= wm and op95 <= wp95:
            pic_ok += 1
        else:
            om0, wm0, op950, wp950 = _compare_block_medians(_render(False, False), acc, sea, k)
            if om0 <= wm0 and op950 <= wp950:
                pic_ok += 1
                exempt.append(f"{city} (with snow/wc: med {om:.2f}/{wm:.2f} p95 {op95:.2f}/{wp95:.2f}; without: med {om0:.2f} p95 {op950:.2f})")
            else:
                ok_all = False
                print(f"  FAIL pic {city}: med {om:.2f}/{wm:.2f} p95 {op95:.2f}/{wp95:.2f}; without: med {om0:.2f} p95 {op950:.2f}")

    # Fix 10: require all 40 of 40 cities to be present and pass.
    if year_ok != 40 or pic_ok != 40:
        ok_all = False
    print(f"  40 cities: years {year_ok}/40, pictures {pic_ok}/40" + (f", snow/wc exempt: {len(exempt)}" if exempt else ""))
    for ex in exempt:
        print(f"    exempt: {ex}")

    print("=== Check 1 & 2b: 4 seam cities ===")
    led160 = _read_json(eg160 / "ledger.json")["sq"]
    seams_im = Image.open(seams_png).convert("RGB") if seams_png.exists() else None
    seam_yr_ok = seam_pic_ok = 0
    for row_i, (name, la, lo, sqs, expected_yr) in enumerate(SEAM_CITIES):
        if not all(sq in led160 and (eg160 / f"{sq}_{k}.png").exists() for sq in sqs for k in ("eg", "2023", "sea")):
            ok_all = False
            print(f"  FAIL missing seam sample files for {name}")
            continue
        sq_arrs = {sq: (np.asarray(Image.open(eg160 / f"{sq}_eg.png").convert("RGB"), dtype=np.float32),
                        np.asarray(Image.open(eg160 / f"{sq}_2023.png").convert("RGB"), dtype=np.float32),
                        np.asarray(Image.open(eg160 / f"{sq}_sea.png"), dtype=np.uint8)) for sq in sqs}
        sq_scores = {sq: look.score_square(*sq_arrs[sq], abs(led160[sq]["T"][0]), wash=True) for sq in sqs}
        scores = {sq: (sq_scores[sq].value if sq_scores[sq] else 0.0) for sq in sqs}
        locked_25 = frozenset(sq for sq in sqs if sq_scores[sq] and sq_scores[sq].washed_out)
        # Fix 7: use the exact same shared neighbour_pairs function as small!
        sub_info = {sq: led160[sq] for sq in sqs}
        edge_steps = {}
        for a, b in neighbour_pairs(sub_info):
            st = _measure_edge_steps(led160[a], sq_arrs[a], sq_scores[a], led160[b], sq_arrs[b], sq_scores[b])
            if st is not None:
                edge_steps[(a, b)] = {(False, False): st["00"], (False, True): st["01"], (True, False): st["10"], (True, True): st["11"]}

        chosen = look.choose_years(scores, edge_steps, locked_25=locked_25)
        yr_pass = chosen == expected_yr
        seam_yr_ok += int(yr_pass)
        ok_all &= yr_pass

        half_km, m_px = 16.0, 40.0
        xm, ym = (v[0] for v in warp_transform("EPSG:4326", "EPSG:3857", [lo], [la]))
        kf, px = 1.0 / math.cos(math.radians(la)), int(2 * half_km * 1000 / m_px)
        g_tr = Affine(m_px * kf, 0.0, xm - half_km * 1000 * kf, 0.0, -m_px * kf, ym + half_km * 1000 * kf)
        layers, sea_layers = [], []
        for sq in sqs:
            sc, (n25_80, _, sea_80), pix_80, use_23 = sq_scores[sq], sq_arrs[sq], abs(led160[sq]["T"][0]), chosen[sq]
            m_flag = look.soft_block_mask(sc.white_cloud if use_23 else look.fill_flags_25(sc, n25_80, pix_80), sea_80.shape, pix_80) if sc else np.zeros(sea_80.shape, dtype=np.float32)
            aux = _reproject_array(np.dstack([m_flag, look.edge_distance_km(sea_80.shape, pix_80), sea_80.astype(np.float32)]),
                                   Affine(*led160[sq]["T"]), led160[sq]["crs"], g_tr, "EPSG:3857", (px, px))
            out_sq = look.compose_square(
                np.load(eg40s / f"{name[:6]}_{sq}_eg.npy").astype(np.float32),
                np.load(eg40s / f"{name[:6]}_{sq}_2023.npy").astype(np.float32), use_23,
                mask_25_flag=None if use_23 else aux[..., 0], mask_23_from_25=aux[..., 0] if use_23 else None,
                stats_23_to_25=sc.stats_23_to_25 if sc else None, stats_25_to_toned23=sc.stats_25_to_toned23 if sc else None,
                washed_out=sc.washed_out if sc else False, pixel_m=m_px, dilate_holes=False,
            )
            layers.append((out_sq, np.where(out_sq.max(axis=2) > 0, aux[..., 1], 0.0)))
            sea_layers.append(aux[..., 2])

        blended, _ = look.blend_squares(layers, strip_km=look.BLEND_STRIP_KM)
        sea_max = np.max(sea_layers, axis=0) / 255.0
        ours_40 = blended * (1.0 - np.clip(sea_max, 0, 1)[..., None]) + look.SEA_COLOR * np.clip(sea_max, 0, 1)[..., None]
        if seams_im is not None:
            y0, x0 = row_i * (px + 30) + 28, px + 8
            acc_40 = np.asarray(seams_im.crop((x0, y0, x0 + px, y0 + px)), dtype=np.float32)
            om, wm, op95, wp95 = _compare_block_medians(ours_40, acc_40, (sea_max > 0.08).astype(np.uint8) * 255, look.block_px(m_px))
            pic_pass = om <= wm and op95 <= wp95
            seam_pic_ok += int(pic_pass)
            ok_all &= pic_pass
            yr_str = {sq: ("23" if v else "25") for sq, v in chosen.items()}
            print(f"  {name:22s}: years {'PASS' if yr_pass else 'FAIL'} {yr_str} | pic {'PASS' if pic_pass else 'FAIL'} med {om:.2f} (limit {wm:.2f}), p95 {op95:.2f} (limit {wp95:.2f})")
        else:
            ok_all = False
            print(f"  FAIL {name}: missing {seams_png}")

    if seam_yr_ok != 4 or seam_pic_ok != 4:
        ok_all = False
    print(f"  4 seam cities: years {seam_yr_ok}/4, pictures {seam_pic_ok}/4")
    print("CHECK SAMPLES:", "PASS" if ok_all else "FAIL")
    return ok_all


def _check_country(country: str, out_dir: Path, samples_dir: Path, water_path: Path) -> bool:
    plan, years, db_path = _read_json(out_dir / "plan.json"), _read_json(out_dir / "years.json"), out_dir / "tiles.sqlite"
    small, ok_all = _read_json(out_dir / "small.json"), True
    print(f"=== Check {country} ===")
    try:
        land_geom = _plan_land_geom(plan, out_dir)
    except (ValueError, FileNotFoundError) as exc:
        print(f"  FAIL: {exc}\nCHECK {country}: FAIL")
        return False
    conn = sqlite3.connect(str(db_path))
    missing = bad_open = hole_land = stale_cells = total_planned = 0
    expected_cells: list[tuple[int, int, str]] = []
    try:
        for cell in plan["cells"]:
            cx, cy, z = cell["x"], cell["y"], cell["max_zoom"]
            chash = _cell_hash(cell["squares"], years)
            expected_cells.append((cx, cy, chash))
            crow = conn.execute("SELECT hash FROM cells WHERE z = ? AND x = ? AND y = ?", (CELL_ZOOM, cx, cy)).fetchone()
            if crow is None or crow[0] != chash:
                stale_cells += 1
            for tx, ty, _ in cell["tiles"]:
                total_planned += 1
                row = conn.execute("SELECT webp FROM tiles WHERE z = ? AND x = ? AND y = ?", (z, tx, ty)).fetchone()
                if row is None:
                    missing += 1
                    continue
                try:
                    im = np.asarray(Image.open(io.BytesIO(row[0])).convert("RGBA"), dtype=np.uint8)
                except Exception:
                    bad_open += 1
                    continue
                bx0, by0, bx1, by1 = _tile_bounds_3857(z, tx, ty)
                tr_t = Affine((bx1 - bx0) / TILE_PX, 0.0, bx0, 0.0, -(by1 - by0) / TILE_PX, by1)
                land_t = _rasterize_land_mask(land_geom, tr_t, "EPSG:3857", (TILE_PX, TILE_PX))
                if not land_t.any():
                    continue
                sea_t = _rasterize_sea(water_path, tr_t, "EPSG:3857", (TILE_PX, TILE_PX))
                land_in = binary_erosion(land_t & (sea_t == 0), iterations=2)
                if land_in.any() and bool((land_in & ((im[..., 3] < 200) | (im[..., :3].max(axis=2) == 0))).any()):
                    hole_land += 1
        lrow = conn.execute("SELECT value FROM meta WHERE key = 'low_hash'").fetchone()
        low_ok = (lrow is not None) and (lrow[0] == _low_hash(expected_cells))
    finally:
        conn.close()

    c3_ok = missing == 0 and bad_open == 0 and hole_land == 0 and stale_cells == 0 and low_ok
    ok_all &= c3_ok
    print(f"  3. Nothing missing/stale: {'PASS' if c3_ok else 'FAIL'} ({total_planned} planned, {missing} missing, {bad_open} corrupt, {hole_land} land-hole, {stale_cells} stale-cell, low={'ok' if low_ok else 'stale'})")

    # Checks 4 & 5: one per-square rule on planned land only (bounded memory for any country size).
    def _grid_bb4(tr: Affine, crs: str, h: int, w: int) -> tuple[float, float, float, float]:
        return transform_bounds(crs, "EPSG:4326", tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)

    sq_bb4 = {sq: _grid_bb4(Affine(*sv["T"]), sv["crs"], *sv["shape"]) for sq, sv in small["squares"].items()}
    edge_ok, exp_edges, tested_edges, eval_m, margin_blk = True, 0, 0, 80.0, 6
    k_eval, strip_px, margin_m = look.block_px(eval_m), 2 * margin_blk * look.block_px(eval_m), margin_blk * look.BLOCK_M
    for sq, sv in sorted(small["squares"].items()):
        tr_sq, (h_s, w_s) = Affine(*sv["T"]), sv["shape"]
        sq_x0, sq_y1, sq_x1, sq_y0 = tr_sq.c, tr_sq.f, tr_sq.c + tr_sq.a * w_s, tr_sq.f + tr_sq.e * h_s
        sx, sy = max(k_eval, int(round((sq_x1 - sq_x0) / eval_m))), max(k_eval, int(round((sq_y1 - sq_y0) / eval_m)))
        for sname, tr_g, gshape, axis in (
            ("west", Affine(eval_m, 0.0, sq_x0 - margin_m, 0.0, -eval_m, sq_y1), (sy, strip_px), 1),
            ("east", Affine(eval_m, 0.0, sq_x1 - margin_m, 0.0, -eval_m, sq_y1), (sy, strip_px), 1),
            ("north", Affine(eval_m, 0.0, sq_x0, 0.0, -eval_m, sq_y1 + margin_m), (strip_px, sx), 0),
            ("south", Affine(eval_m, 0.0, sq_x0, 0.0, -eval_m, sq_y0 + margin_m), (strip_px, sx), 0),
        ):
            g_bb4 = _grid_bb4(tr_g, sv["crs"], *gshape)
            if land_geom.intersection(box(*g_bb4)).is_empty:
                continue
            land_g, sea_p = _rasterize_land_mask(land_geom, tr_g, sv["crs"], gshape), _rasterize_sea(water_path, tr_g, sv["crs"], gshape) > 0
            exp_p = look.expected_edge_pairs(((~land_g) | sea_p).astype(np.uint8) * 255, k_eval, margin_blk, axis=axis)
            if exp_p == 0:
                continue
            if exp_p < look.MIN_EDGE_PAIRS:
                print(f"    edge {sq} {sname}: too short to judge ({exp_p} pairs < {look.MIN_EDGE_PAIRS})")
                continue
            exp_edges += 1
            z12_e, tr_12e = _stitch_tiles(db_path, 12, g_bb4)
            proj = _reproject_array(z12_e.astype(np.float32), tr_12e, "EPSG:3857", tr_g, sv["crs"], gshape)
            exc, meas_p = look.edge_jump_excess_with_count(proj[..., :3], ((~land_g) | sea_p | (proj[..., 3] < 200)).astype(np.uint8) * 255, k_eval, margin_blk, axis=axis)
            if exc is None:
                edge_ok = False
                print(f"    edge FAIL {sq} {sname}: measured 0/{exp_p} expected pairs")
            else:
                tested_edges += 1
                if exc > look.EDGE_EXCESS_LIMIT:
                    edge_ok = False
                    print(f"    edge FAIL {sq} {sname}: median excess {exc:+.2f} > limit {look.EDGE_EXCESS_LIMIT:.2f} ({meas_p} pairs)")
    ok_all &= edge_ok
    print("  4. No line at square edges: " + ("PASS (nothing to judge here)" if exp_edges == 0 else f"{'PASS' if edge_ok else 'FAIL'} ({tested_edges}/{exp_edges} boundaries checked)"))

    # Check 5: per-square colour check on sq's own clipped 80 m grid, planned land only, bounded 12-square LRU.
    comp_lru: OrderedDict[str, tuple[np.ndarray, np.ndarray, Affine, str]] = OrderedDict()

    def _get_comp80(name: str) -> tuple[np.ndarray, np.ndarray, Affine, str]:
        if name in comp_lru:
            comp_lru.move_to_end(name)
            return comp_lru[name]
        nsv, use_23 = small["squares"][name], years["chosen"][name] == "2023"
        sm = _load_square_masks(out_dir, name, nsv, use_23, bool(years.get("fill_22", {}).get(name, {}).get("available", False)))
        land80 = _rasterize_land_mask(land_geom, sm["T"], sm["crs"], sm["rgb25"].shape[:2]) & (sm["sea"] == 0)
        comp = look.compose_overview(sm["sc"], sm["rgb25"], sm["rgb23"], sm["sea"], nsv["pixel_m"], use_23, img_22=sm["rgb22"], land_mask=land80)
        comp_lru[name] = (comp, sm["edge_km"], sm["T"], sm["crs"])
        if len(comp_lru) > 12:
            comp_lru.popitem(last=False)
        return comp_lru[name]

    c5_ok, exp_sq, tested_sq, worst_med, worst_p95 = True, 0, 0, 0.0, 0.0
    for sq, sv in sorted(small["squares"].items()):
        if (sq_land := land_geom.intersection(box(*sq_bb4[sq]))).is_empty:
            continue
        tr_sq, (h_s, w_s) = Affine(*sv["T"]), sv["shape"]
        bx0, by0, bx1, by1 = transform_bounds("EPSG:4326", sv["crs"], *sq_land.bounds)
        c0, c1 = max(0, int(math.floor((bx0 - tr_sq.c) / tr_sq.a)) - 8), min(w_s, int(math.ceil((bx1 - tr_sq.c) / tr_sq.a)) + 8)
        r0, r1 = max(0, int(math.floor((by1 - tr_sq.f) / tr_sq.e)) - 8), min(h_s, int(math.ceil((by0 - tr_sq.f) / tr_sq.e)) + 8)
        gh, gw = r1 - r0, c1 - c0
        if gh <= 0 or gw <= 0:
            continue
        tr_g = Affine(tr_sq.a, 0.0, tr_sq.c + c0 * tr_sq.a, 0.0, tr_sq.e, tr_sq.f + r0 * tr_sq.e)
        g_bb4 = _grid_bb4(tr_g, sv["crs"], gh, gw)
        land_g, sea_p, k_g = _rasterize_land_mask(sq_land, tr_g, sv["crs"], (gh, gw)), _rasterize_sea(water_path, tr_g, sv["crs"], (gh, gw)) > 0, look.block_px(abs(tr_g.a))
        exp_blks = int((~look.sea_blocks(binary_dilation((~land_g) | sea_p, iterations=1).astype(np.uint8) * 255, k_g)).sum())
        if exp_blks == 0:
            continue
        exp_sq += 1
        nbrs = [nb for nb, nbb in sorted(sq_bb4.items()) if not (nbb[2] < g_bb4[0] or nbb[0] > g_bb4[2] or nbb[3] < g_bb4[1] or nbb[1] > g_bb4[3])]
        exp_layers = []
        for nb in nbrs:
            comp, ed_nb, tr_nb, crs_nb = _get_comp80(nb)
            rgb_g = comp[r0:r1, c0:c1] if nb == sq else _reproject_array(comp, tr_nb, crs_nb, tr_g, sv["crs"], (gh, gw))
            ed_g = ed_nb[r0:r1, c0:c1] if nb == sq else _reproject_array(ed_nb, tr_nb, crs_nb, tr_g, sv["crs"], (gh, gw))
            exp_layers.append((rgb_g, np.where(rgb_g.max(axis=2) > 0, ed_g, 0.0)))
        exp_rgb, exp_valid = look.blend_squares(exp_layers, strip_km=look.BLEND_STRIP_KM)
        z12_sq, tr_12sq = _stitch_tiles(db_path, 12, g_bb4)
        ours_g = _reproject_array(_composite_over_sea(z12_sq).astype(np.float32), tr_12sq, "EPSG:3857", tr_g, sv["crs"], (gh, gw), Resampling.average)
        ours_a = _reproject_array(z12_sq[..., 3].astype(np.float32), tr_12sq, "EPSG:3857", tr_g, sv["crs"], (gh, gw), Resampling.average)
        ex_meas = binary_dilation((~land_g) | sea_p | (ours_a < 200) | (~exp_valid), iterations=1).astype(np.uint8) * 255
        m_med, m_p95, n_blks = look.compare_block_means(ours_g, exp_rgb, ex_meas, k_g)
        if n_blks == 0 or m_med > look.COLOR_MED_LIMIT or m_p95 > look.COLOR_P95_LIMIT:
            c5_ok = False
            print(f"    colour FAIL {sq}: med {m_med:.2f}/{look.COLOR_MED_LIMIT:.2f}, p95 {m_p95:.2f}/{look.COLOR_P95_LIMIT:.2f} ({n_blks}/{exp_blks} blks)")
        else:
            tested_sq += 1
            worst_med, worst_p95 = max(worst_med, m_med), max(worst_p95, m_p95)
    ok_all &= c5_ok
    print("  5. Colour vs 80 m expected: " + ("PASS (nothing to judge here)" if exp_sq == 0 else f"{'PASS' if c5_ok else 'FAIL'} ({tested_sq}/{exp_sq} squares, worst med {worst_med:.2f}/{look.COLOR_MED_LIMIT:.2f}, p95 {worst_p95:.2f}/{look.COLOR_P95_LIMIT:.2f})"))

    if country.upper() == "HK" and (egrule := samples_dir / "egrule-16" / "Hong Kong_rule.png").exists():
        egold = samples_dir / "egold"
        if "Hong Kong" in (led := _read_json(egold / "ledger.json")["grid"]):
            info, acc = led["Hong Kong"], np.asarray(Image.open(egrule).convert("RGB"), dtype=np.float32)
            sea_ref, tr_ref = np.asarray(Image.open(egold / "Hong Kong_sea.png"), dtype=np.uint8), Affine(*info["T"])
            z14_rgba, tr_14 = _stitch_tiles(db_path, 14, _grid_bb4(tr_ref, info["crs"], *acc.shape[:2]))
            ours = _reproject_array(_composite_over_sea(z14_rgba).astype(np.float32), tr_14, "EPSG:3857", tr_ref, info["crs"], acc.shape[:2])
            ours_a = _reproject_array(z14_rgba[..., 3].astype(np.float32), tr_14, "EPSG:3857", tr_ref, info["crs"], acc.shape[:2])
            sqs = sorted(small["squares"])
            weights, _ = look.blend_weights([_reproject_array(look.edge_distance_km(tuple(small["squares"][sq]["shape"]), abs(small["squares"][sq]["T"][0])),
                                                              Affine(*small["squares"][sq]["T"]), small["squares"][sq]["crs"], tr_ref, info["crs"], acc.shape[:2]) for sq in sqs])
            w_49qhe = weights[sqs.index("49QHE")] if "49QHE" in sqs else np.ones(acc.shape[:2], dtype=np.float32)
            exclude = (binary_dilation((sea_ref > 0) | (ours_a < 200), iterations=2) | (w_49qhe < 0.70)).astype(np.uint8) * 255
            om, wm, op95, wp95 = _compare_block_medians(ours, acc, exclude, look.block_px(abs(tr_ref.a)))
            same_yr = years["chosen"].get("49QHE") == "2025-26"
            c5b_ok = ((wm > 0) and (om <= wm and op95 <= wp95)) or (not same_yr)
            ok_all &= c5b_ok
            print(f"  5b. HK 49QHE sample: {'PASS' if c5b_ok else 'FAIL'} med {om:.2f} (limit {wm:.2f}), p95 {op95:.2f} (limit {wp95:.2f})"
                  + ("" if same_yr else f" (49QHE year={years['chosen'].get('49QHE')}, review sheet decides)"))
    print(f"CHECK {country}:", "PASS" if ok_all else "FAIL")
    return ok_all

def cmd_check(args: argparse.Namespace) -> None:
    sdir = Path(args.samples) if args.samples else _default_samples()
    ok = (_check_country(args.country, Path(args.dir) if args.dir else _default_out_dir(args.country), sdir, Path(args.water) if args.water else _default_water())
          if args.country else _check_samples(sdir, Path(args.seams_png) if args.seams_png else twpaths.maps() / "artifacts" / "trainworld" / "review" / "satellite-seams.png"))
    if not ok:
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="satellite.py", description="Earth Genome satellite tile builder")
    sub = p.add_subparsers(dest="cmd", required=True)
    extra_args = {"plan": ("--outlines", "--registry", "--v7names"), "sheet": ("--samples", "--out"), "check": ("--samples", "--seams-png"), "world": ("--world-dir",)}
    for name, fn, net in (("plan", cmd_plan, False), ("small", cmd_small, True), ("years", cmd_years, True),
                          ("cells", cmd_cells, True), ("low", cmd_low, False), ("report", cmd_report, False),
                          ("world", cmd_world, False), ("sheet", cmd_sheet, False), ("check", cmd_check, False)):
        sp = sub.add_parser(name)
        sp.add_argument("country", nargs="?" if name == "check" else None)
        for opt in ("--dir", "--water", *extra_args.get(name, ())):
            sp.add_argument(opt)
        if net:
            sp.add_argument("--base", default=DEFAULT_BASE)
            sp.add_argument("--cap", type=float, default=DEFAULT_CAP_MB)
            sp.add_argument("--min-gap", type=float, default=DEFAULT_MIN_GAP_S)
            sp.add_argument("--max-mbps", type=float, default=DEFAULT_MAX_MBPS)
            sp.add_argument("--offline", action="store_true")
        if name == "years":
            sp.add_argument("--extra-hole-mb", type=float, default=DEFAULT_EXTRA_HOLE_MB)
        elif name == "cells":
            sp.add_argument("--tidy", action="store_true")
            sp.add_argument("--workers", type=int, default=1)
        elif name == "world":
            sp.add_argument("--assumed-mbps", type=float, default=20.0)
        sp.set_defaults(func=fn)
    return p


def main(argv: list[str] | None = None) -> None:
    progress.line_buffered()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
