"""Tests for Earth Genome satellite compositing and offline tile builder (T-8741).

Covers satellite_look.py and satellite.py listed under
docs/code-map.md "### Benches, deploy and tables".
Runs offline on synthetic GeoTIFF squares served by a local HTTP server.
"""
from __future__ import annotations

import http.server
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling as RioResampling
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import satellite as sat  # noqa: E402
import satellite_look as look  # noqa: E402


def _make_cog(path: Path, rgb: np.ndarray, origin_x: float, origin_y: float, res_m: float, crs: str, block_px: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = rgb.shape
    profile = {
        "driver": "GTiff", "height": h, "width": w, "count": 3, "dtype": "uint8", "crs": crs,
        "transform": from_origin(origin_x, origin_y, res_m, res_m),
        "tiled": True, "blockxsize": block_px, "blockysize": block_px, "compress": "deflate", "interleave": "pixel",
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(np.moveaxis(rgb, 2, 0))
        ds.build_overviews([2, 4, 8], RioResampling.average)
        ds.update_tags(ns="rio_overview", resampling="average")


def _write_water_geojson(path: Path, boxes: list[tuple[float, float, float, float]]) -> None:
    feats = [{
        "type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]},
    } for x0, y0, x1, y1 in boxes]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")


def _assert_no_overlapping_ranges(tc: unittest.TestCase, requests: list[tuple[str, int, int]]) -> None:
    """Assert no two requests for the same path ever overlapped on any byte offset."""
    by_path: dict[str, list[tuple[int, int]]] = {}
    for path, a, b in requests:
        by_path.setdefault(path, []).append((a, b))
    for path, spans in by_path.items():
        spans.sort()
        for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
            tc.assertLess(b0, a1, f"Overlapping byte ranges for {path}: [{a0},{b0}] and [{a1},{b1}]")


class _RangeServer:
    """Local HTTP range server recording every (path, start, end) and supporting fault injection."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.requests: list[tuple[str, int, int]] = []
        self.status_queue: list[tuple[int, dict[str, str], bytes]] = []
        self.etag_override: dict[str, str] = {}
        self.stop_after: int | None = None
        self.body_bytes_sent = 0
        self.total_range_bytes_sent = 0
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                rng = self.headers.get("Range", "")
                with parent._lock:
                    if parent.stop_after is not None and len(parent.requests) >= parent.stop_after:
                        self.send_response(500)
                        self.end_headers()
                        return
                    if parent.status_queue:
                        code, hdrs, body = parent.status_queue.pop(0)
                        self.send_response(code)
                        for k, v in hdrs.items():
                            self.send_header(k, v)
                        self.end_headers()
                        if body:
                            try:
                                self.wfile.write(body)
                                parent.body_bytes_sent += len(body)
                            except OSError:
                                pass
                        return

                rel = self.path.lstrip("/")
                fp = parent.root / rel
                if not fp.exists():
                    self.send_response(404)
                    self.end_headers()
                    return
                data = fp.read_bytes()
                etag = parent.etag_override.get(rel, f'"{len(data)}-v1"')
                if rng.startswith("bytes="):
                    a_s, b_s = rng[6:].split("-", 1)
                    a = int(a_s)
                    b = min(len(data) - 1, int(b_s)) if b_s else len(data) - 1
                    with parent._lock:
                        parent.requests.append((self.path, a, b))
                    chunk = data[a : b + 1]
                    with parent._lock:
                        parent.total_range_bytes_sent += len(chunk)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("ETag", etag)
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("ETag", etag)
                    self.end_headers()
                    self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class TestSatelliteLookAndUnits(unittest.TestCase):
    def test_choose_years_matches_exact_on_small_groups(self) -> None:
        rng = np.random.default_rng(42)
        for trial in range(15):
            codes = [f"S{i}" for i in range(6)]
            scores = {c: float(rng.uniform(-6.0, 10.0)) for c in codes}
            edges = {}
            for i in range(5):
                same, diff = float(rng.uniform(2.0, 8.0)), float(rng.uniform(12.0, 40.0))
                edges[(codes[i], codes[i + 1])] = {(False, False): same, (True, True): same, (False, True): diff, (True, False): diff}
            same, diff = float(rng.uniform(2.0, 8.0)), float(rng.uniform(12.0, 40.0))
            edges[(codes[0], codes[3])] = {(False, False): same, (True, True): same, (False, True): diff, (True, False): diff}
            exact = look.choose_years_exact(scores, edges)
            local = look.choose_years(scores, edges)
            self.assertAlmostEqual(look.assignment_cost(local, scores, edges), look.assignment_cost(exact, scores, edges), places=5, msg=f"trial {trial}")

    def test_hole_filled_from_2022_before_2025_and_washout_skips_2023(self) -> None:
        img_25 = np.full((64, 64, 3), [80, 90, 80], dtype=np.float32)
        img_23 = np.full((64, 64, 3), [100, 120, 100], dtype=np.float32)
        img_22 = np.full((64, 64, 3), [60, 180, 60], dtype=np.float32)
        img_23[10:20, 10:20] = 0
        img_23[40:50, 40:50] = 0
        img_22[40:50, 40:50] = 0
        out = look.compose_square(img_25, img_23, use_2023=True, img_22=img_22, pixel_m=40.0, dilate_holes=False)
        self.assertGreater(float(out[15, 15, 1]), 140.0)
        self.assertAlmostEqual(float(out[45, 45, 1]), 90.0, delta=5.0)
        img_25_hole = img_25.copy()
        img_25_hole[20:30, 20:30] = 0
        out_wash = look.compose_square(img_25_hole, img_23, use_2023=False, washed_out=True, pixel_m=40.0)
        self.assertEqual(float(out_wash[25, 25].max()), 0.0)

    def test_fix7_neighbour_pairs_sides_only_and_3000_px(self) -> None:
        # 2x2 grid of 109.8 km squares (1373x1373 at 80 m): diagonals share only a 9.8x9.8 km corner and must NOT pair.
        sq_infos = {
            "A": {"T": [80.0, 0.0, 300000.0, 0.0, -80.0, 2500000.0], "crs": "EPSG:32649", "shape": [1373, 1373]},
            "B": {"T": [80.0, 0.0, 400000.0, 0.0, -80.0, 2500000.0], "crs": "EPSG:32649", "shape": [1373, 1373]},
            "C": {"T": [80.0, 0.0, 300000.0, 0.0, -80.0, 2600000.0], "crs": "EPSG:32649", "shape": [1373, 1373]},
            "D": {"T": [80.0, 0.0, 400000.0, 0.0, -80.0, 2600000.0], "crs": "EPSG:32649", "shape": [1373, 1373]},
        }
        pairs = set(sat.neighbour_pairs(sq_infos))
        self.assertEqual(pairs, {("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")})
        # Cross-UTM 2x2 (like Mumbai 42Q/43Q): same-row pairs across meridian pair, diagonal cross-UTM pairs do NOT.
        xutm = {
            "42QZF": {"T": [80.0, 0.0, 799980.0, 0.0, -80.0, 2100000.0], "crs": "EPSG:32642", "shape": [1373, 1373]},
            "42QZG": {"T": [80.0, 0.0, 799980.0, 0.0, -80.0, 2200020.0], "crs": "EPSG:32642", "shape": [1373, 1373]},
            "43QBA": {"T": [80.0, 0.0, 199980.0, 0.0, -80.0, 2100000.0], "crs": "EPSG:32643", "shape": [1373, 1373]},
            "43QBB": {"T": [80.0, 0.0, 199980.0, 0.0, -80.0, 2200020.0], "crs": "EPSG:32643", "shape": [1373, 1373]},
        }
        self.assertEqual(set(sat.neighbour_pairs(xutm)), {("42QZF", "42QZG"), ("43QBA", "43QBB"), ("42QZF", "43QBA"), ("42QZG", "43QBB")})
        # Pair with fewer than 3000 land pixels must return None.
        arr_small = np.full((100, 100, 3), 100, dtype=np.uint8)
        sea_mostly = np.full((100, 100), 255, dtype=np.uint8)
        sea_mostly[:20, :20] = 0  # only 400 land px (< 3000)
        ia = {"T": [80.0, 0.0, 300000.0, 0.0, -80.0, 2500000.0], "crs": "EPSG:32649", "shape": [100, 100]}
        ib = {"T": [80.0, 0.0, 300000.0, 0.0, -80.0, 2500000.0], "crs": "EPSG:32649", "shape": [100, 100]}
        self.assertIsNone(sat._measure_edge_steps(ia, (arr_small, arr_small, sea_mostly), None, ib, (arr_small, arr_small, sea_mostly), None))

    def test_fix16_downsample_rounding_no_darkening(self) -> None:
        # Checkerboard of 100 and 101 averages to 100.5 -> must round to 100/101, never drift down to 95 over 6 steps.
        img = np.full((64, 64, 4), [100, 100, 100, 255], dtype=np.uint8)
        img[:, 1::2, :3] = 101
        cur = img
        for _ in range(6):
            cur = sat._downsample_rgba_2x(cur)
        self.assertGreaterEqual(int(cur[0, 0, 0]), 100)


class TestSatelliteHTTPAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._old_test_root = os.environ.get("TW_TEST_ROOT")
        os.environ["TW_TEST_ROOT"] = str(self.root)
        self.srv_root = self.root / "server"
        self.srv = _RangeServer(self.srv_root)

    def tearDown(self) -> None:
        self.srv.close()
        if self._old_test_root is None:
            os.environ.pop("TW_TEST_ROOT", None)
        else:
            os.environ["TW_TEST_ROOT"] = self._old_test_root
        self.tmp.cleanup()

    def test_fix1_fix2_redirect_refused_and_strict_206(self) -> None:
        fp = self.srv_root / "file.bin"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"X" * 10000)
        url = f"{self.srv.base_url}/file.bin"
        sess = sat.FetchSession(cap_mb=1.0, min_gap=0.0, max_mbps=0.0, sleep_fn=lambda _: None)

        # Fix 1: 302 redirect to another host is refused without following.
        self.srv.status_queue = [(302, {"Location": "http://other.invalid/elsewhere"}, b"")]
        with self.assertRaises(sat.FetchError):
            sess.get_range(url, 0, 100)

        # Fix 2a: 200 OK is refused before reading its body.
        self.srv.status_queue = [(200, {"Content-Length": "10000"}, b"Z" * 10000)]
        with self.assertRaises(sat.FetchError):
            sess.get_range(url, 0, 100)
        self.assertEqual(sess.bytes_received, 0)

        # Fix 2b: 206 with wrong Content-Range start is refused.
        self.srv.status_queue = [(206, {"Content-Range": "bytes 50-149/10000", "Content-Length": "100"}, b"A" * 100)]
        with self.assertRaises(sat.FetchError):
            sess.get_range(url, 0, 100)

        # Fix 2c: 206 returning more bytes than asked for is refused.
        self.srv.status_queue = [(206, {"Content-Range": "bytes 0-199/10000", "Content-Length": "200"}, b"A" * 200)]
        with self.assertRaises(sat.FetchError):
            sess.get_range(url, 0, 100)

    def test_http_429_backoff_403_cap_etag_and_fix5_daily_ledger(self) -> None:
        fp = self.srv_root / "test.bin"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"A" * 10000)
        url = f"{self.srv.base_url}/test.bin"

        sleeps: list[float] = []
        ledger = self.root / "daily_bytes.json"
        day = ["2027-01-02"]
        sess = sat.FetchSession(cap_mb=0.0005, min_gap=0.0, max_mbps=0.0, ledger_path=ledger, sleep_fn=sleeps.append, date_fn=lambda: day[0])
        self.srv.status_queue = [(429, {"Retry-After": "7"}, b"")]
        _, data, _, _ = sess.get_range(url, 0, 300)
        self.assertEqual(len(data), 300)
        self.assertEqual(sleeps, [7.0])

        # Fix 5: a NEW FetchSession (second command on same day) shares the 500 B daily cap and stops before passing it.
        sess2 = sat.FetchSession(cap_mb=0.0005, min_gap=0.0, max_mbps=0.0, ledger_path=ledger, sleep_fn=lambda _: None, date_fn=lambda: day[0])
        reqs_before = len(self.srv.requests)
        with self.assertRaises(sat.CapReached):
            sess2.get_range(url, 300, 300)  # 300 + 300 > 500
        self.assertEqual(len(self.srv.requests), reqs_before)

        # Next day resets the daily cap.
        day[0] = "2027-01-03"
        _, data2, _, _ = sess2.get_range(url, 300, 300)
        self.assertEqual(len(data2), 300)

        # 4th consecutive 429 ends run; 403 ends immediately; ETag change ends run.
        sess3 = sat.FetchSession(cap_mb=1.0, min_gap=0.0, max_mbps=0.0, sleep_fn=sleeps.append)
        sleeps.clear()
        self.srv.status_queue = [(429, {"Retry-After": "1"}, b""), (429, {}, b""), (429, {}, b""), (429, {}, b"")]
        with self.assertRaises(sat.RateLimitError):
            sess3.get_range(url, 0, 50)
        self.assertEqual(sleeps, [1.0, 120.0, 240.0])

        self.srv.status_queue = [(403, {}, b"")]
        with self.assertRaises(sat.AuthError):
            sess3.get_range(url, 0, 50)

        cache = sat.RangeCache(self.root / "etag.sqlite", session=sess3)
        try:
            cache.get(url, 0, 50)
            self.srv.etag_override["test.bin"] = '"changed-v2"'
            with self.assertRaises(sat.ETagChangedError):
                cache.get(url, 50, 50)
        finally:
            cache.close()

    def test_fix6_range_cache_never_fetches_overlapping_bytes(self) -> None:
        fp = self.srv_root / "blob.bin"
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = bytes((i * 37) % 256 for i in range(4096))
        fp.write_bytes(payload)
        url = f"{self.srv.base_url}/blob.bin"
        sess = sat.FetchSession(cap_mb=1.0, min_gap=0.0, max_mbps=0.0, sleep_fn=lambda _: None)
        cache = sat.RangeCache(self.root / "rc.sqlite", session=sess)
        try:
            # Cache [100, 200) first, then request [0, 300) and prefetch [50, 250) + [260, 400).
            self.assertEqual(cache.get(url, 100, 100), payload[100:200])
            self.assertEqual(cache.get(url, 0, 300), payload[0:300])
            cache.prefetch_ranges(url, [(50, 200), (260, 140), (350, 150)])
            self.assertEqual(cache.get(url, 0, 500), payload[0:500])
        finally:
            cache.close()
        _assert_no_overlapping_ranges(self, self.srv.requests)

    def _setup_two_grid_country(self, out_dir: Path) -> dict[str, Path]:
        sqs = ["49QHE", "50QKK"]
        configs = [
            ("49QHE", "EPSG:32649", 795000.0, 2480000.0, (90, 120, 85), (95, 125, 90)),
            ("50QKK", "EPSG:32650", 186000.0, 2480000.0, (140, 160, 130), (145, 165, 135)),
        ]
        for sq, crs, ox, oy, col25, col23 in configs:
            for yr, col in (("25", col25), ("23", col23)):
                _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq=sq), np.full((512, 512, 3), col, dtype=np.uint8), ox, oy, 40.0, crs)

        water_path = self.root / "water.geojson"
        _write_water_geojson(water_path, [(113.5, 21.8, 114.5, 22.30)])
        cx, cy = sat._lonlat_to_tile(114.0, 22.33, sat.CELL_ZOOM)
        cells = []
        for dx in (0, 1):
            c_x = cx + dx
            tiles = []
            for tx_o in range(8):
                for ty_o in range(8):
                    tx, ty = c_x * 8 + tx_o, cy * 8 + ty_o
                    tb = sat._tile_bounds_4326(14, tx, ty)
                    if tb[3] > 22.30:
                        tiles.append([tx, ty, 1 if tb[1] < 22.30 else 0])
            cells.append({"x": c_x, "y": cy, "max_zoom": 14, "squares": sqs, "tiles": tiles})

        # Planned blocks cover all 4x4 5120 m blocks of each 20.48 km synthetic square.
        all_blks = [[bx, by] for bx in range(4) for by in range(4)]
        plan = {
            "country": "XX", "zones": ["XX1"], "land_km2": 50.0, "bounds_4326": [113.9, 22.25, 114.1, 22.40],
            "land_geojson": {"type": "Polygon", "coordinates": [[[113.9, 22.25], [114.1, 22.25], [114.1, 22.40], [113.9, 22.40], [113.9, 22.25]]]},
            "squares": {
                sq: {"crs": crs, "origin": [ox, oy], "blocks": all_blks, "bounds_4326": [113.8, 22.2, 114.2, 22.45]}
                for sq, crs, ox, oy, _, _ in configs
            },
            "cells": cells, "tile_counts": {"z14_inland": 10, "z14_coast": 10, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 32,
        }
        sat._write_json_atomic(out_dir / "plan.json", plan)
        return {"water": water_path}

    def test_fix3_fix4_edge_cell_no_extra_year_and_planned_blocks_limit_reads(self) -> None:
        d = self.root / "fix34"
        # Single clean 2025-26 noisy square (512x512 at 40 m, 4x4 blocks of 128 px = 5120 m), ONLY block [0, 0] has land!
        sq, crs, ox, oy = "49QHE", "EPSG:32649", 795000.0, 2480000.0
        rng = np.random.default_rng(55)
        n25 = np.stack([rng.integers(70, 110, (512, 512)), rng.integers(140, 180, (512, 512)), rng.integers(70, 110, (512, 512))], axis=-1).astype(np.uint8)
        n23 = np.stack([rng.integers(90, 130, (512, 512)), rng.integers(100, 140, (512, 512)), rng.integers(90, 130, (512, 512))], axis=-1).astype(np.uint8)
        _make_cog(self.srv_root / sat.COLLECTIONS["25"].format(sq=sq), n25, ox, oy, 40.0, crs, block_px=128)
        _make_cog(self.srv_root / sat.COLLECTIONS["23"].format(sq=sq), n23, ox, oy, 40.0, crs, block_px=128)
        water = self.root / "w_empty.geojson"
        _write_water_geojson(water, [])
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lo0, la0 = tr_ll(ox + 500, oy - 4600)
        lo1, la1 = tr_ll(ox + 4600, oy - 500)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), sat.CELL_ZOOM)
        plan = {
            "country": "B1", "zones": ["Z1"], "land_km2": 10.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {sq: {"crs": crs, "origin": [ox, oy], "blocks": [[0, 0]], "bounds_4326": [113.8, 22.2, 114.1, 22.45]}},
            "cells": [{"x": cx, "y": cy, "max_zoom": 14, "squares": [sq], "tiles": [[cx * 8, cy * 8, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        }
        sat._write_json_atomic(d / "plan.json", plan)
        args = ["--dir", str(d), "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "B1", *args])
        sat.main(["years", "B1", *args])

        # Clear request log before cells so we see ONLY what cells fetches.
        self.srv.requests.clear()
        sat.main(["cells", "B1", *args])
        # Fix 3: cell is partially outside 49QHE, yet clean 2025-26 must NOT fetch ANY 2023 bytes during cells!
        self.assertFalse(any("2023" in p for p, _, _ in self.srv.requests), f"cells fetched 2023 unexpectedly: {self.srv.requests}")
        # Fix 4: only planned block [0, 0] is allowed (no unplanned blocks fetched).
        years = sat._read_json(d / "years.json")
        self.assertEqual(years["needed_blocks"][sq]["base"], [[0, 0]])
        self.assertEqual(years["needed_blocks"][sq]["fill_23"], [])
        self.assertEqual(years["exact_bytes"]["fill_23"], 0)
        # Verify the COG's unplanned block [3, 3] was NOT cached in 49QHE_25.sqlite if it lives past the 64 KB header.
        rep = sat._read_json(d / "report.json")
        self.assertLessEqual(rep["steps"]["cells"]["bytes"], years["exact_bytes"]["base"] + 65536)

    def test_resume_inside_cells_fix6_fix12_seam_blend_sea_clear_and_edge_agreement(self) -> None:
        clean_dir = self.root / "clean"
        paths = self._setup_two_grid_country(clean_dir)
        base_args = ["--dir", str(clean_dir), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "XX", *base_args])
        sat.main(["years", "XX", *base_args])
        sat.main(["cells", "XX", *base_args])
        sat.main(["low", "XX", "--dir", str(clean_dir)])

        conn = sqlite3.connect(str(clean_dir / "tiles.sqlite"))
        try:
            clean_tiles = {(z, x, y): blob for z, x, y, blob in conn.execute("SELECT z, x, y, webp FROM tiles").fetchall()}
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            self.assertIn("Earth Genome (CC BY 4.0)", meta["attribution"])
        finally:
            conn.close()

        plan = sat._read_json(clean_dir / "plan.json")
        c0, c1 = plan["cells"][0], plan["cells"][1]
        self.assertNotIn((14, c0["x"] * 8, c0["y"] * 8 + 7), clean_tiles)

        # Coast tile has both clear sea (alpha=0) and opaque land (alpha=255).
        self.assertTrue(any(
            (im := np.asarray(Image.open(io.BytesIO(clean_tiles[(14, tx, ty)])).convert("RGBA"))) is not None
            and (im[..., 3] == 0).any() and (im[..., 3] == 255).any()
            for tx, ty, ic in c0["tiles"] if ic and (14, tx, ty) in clean_tiles
        ))

        # Neighbouring cells agree along their shared vertical edge.
        edge_diffs = []
        for dy in range(8):
            k_l, k_r = (14, c0["x"] * 8 + 7, c0["y"] * 8 + dy), (14, c1["x"] * 8, c0["y"] * 8 + dy)
            if k_l in clean_tiles and k_r in clean_tiles:
                il = np.asarray(Image.open(io.BytesIO(clean_tiles[k_l])).convert("RGBA"), dtype=np.float32)
                ir = np.asarray(Image.open(io.BytesIO(clean_tiles[k_r])).convert("RGBA"), dtype=np.float32)
                both = (il[:, -1, 3] > 200) & (ir[:, 0, 3] > 200)
                if both.any():
                    edge_diffs.append(float(np.median(np.abs(il[both, -1, :3] - ir[both, 0, :3]))))
        self.assertTrue(edge_diffs and max(edge_diffs) < 3.0)

        # Smooth cross-UTM blend across 114E.
        stitched, _ = sat._stitch_tiles(clean_dir / "tiles.sqlite", 14, (113.92, 22.31, 114.08, 22.36))
        mid = stitched[stitched.shape[0] // 2]
        land_cols = mid[:, 3] > 200
        self.assertLess(float(np.max(np.abs(np.diff(mid[land_cols, 0].astype(np.float32))))), 8.0)

        # Fix 6 & Fix 12: stop mid-run in small AND mid-run in cells (both squares >64 KB so cells makes >= 2 requests).
        res_dir = self.root / "resume"
        self._setup_two_grid_country(res_dir)
        rng = np.random.default_rng(7)
        noisy1 = np.stack([rng.integers(70, 110, (512, 512)), rng.integers(140, 180, (512, 512)), rng.integers(70, 110, (512, 512))], axis=-1).astype(np.uint8)
        noisy2 = np.stack([rng.integers(100, 140, (512, 512)), rng.integers(160, 200, (512, 512)), rng.integers(100, 140, (512, 512))], axis=-1).astype(np.uint8)
        for yr in ("25", "23"):
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq="49QHE"), noisy1, 795000.0, 2480000.0, 40.0, "EPSG:32649")
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq="50QKK"), noisy2, 186000.0, 2480000.0, 40.0, "EPSG:32650")
        clean2 = self.root / "clean2"
        self._setup_two_grid_country(clean2)
        for yr in ("25", "23"):
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq="49QHE"), noisy1, 795000.0, 2480000.0, 40.0, "EPSG:32649")
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq="50QKK"), noisy2, 186000.0, 2480000.0, 40.0, "EPSG:32650")
        c2_args = ["--dir", str(clean2), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "XX", *c2_args])
        sat.main(["years", "XX", *c2_args])
        sat.main(["cells", "XX", *c2_args])
        sat.main(["low", "XX", "--dir", str(clean2)])

        res_args = ["--dir", str(res_dir), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        self.srv.requests.clear()
        self.srv.stop_after = 2
        with self.assertRaises(sat.FetchError):
            sat.main(["small", "XX", *res_args])
        # Fix 12: interrupted small still wrote partial bytes into report.json.
        rep_part = sat._read_json(res_dir / "report.json")["steps"]["small"]
        self.assertGreater(rep_part["bytes"], 0)
        self.srv.stop_after = None
        sat.main(["small", "XX", *res_args])
        rep_full = sat._read_json(res_dir / "report.json")["steps"]["small"]
        self.assertGreater(rep_full["bytes"], rep_part["bytes"])
        sat.main(["years", "XX", *res_args])

        # Stop inside cells after 1 request, then resume cells.
        n_before_cells = len(self.srv.requests)
        self.srv.stop_after = n_before_cells + 1
        with self.assertRaises(sat.FetchError):
            sat.main(["cells", "XX", *res_args])
        self.srv.stop_after = None
        sat.main(["cells", "XX", *res_args])
        sat.main(["low", "XX", "--dir", str(res_dir)])

        # Fix 6: NO overlapping byte offsets across the entire interrupted+resumed run!
        _assert_no_overlapping_ranges(self, self.srv.requests)

        c_a = sqlite3.connect(str(clean2 / "tiles.sqlite"))
        c_b = sqlite3.connect(str(res_dir / "tiles.sqlite"))
        try:
            t_a = {(z, x, y): b for z, x, y, b in c_a.execute("SELECT z, x, y, webp FROM tiles").fetchall()}
            t_b = {(z, x, y): b for z, x, y, b in c_b.execute("SELECT z, x, y, webp FROM tiles").fetchall()}
        finally:
            c_a.close()
            c_b.close()
        self.assertEqual(t_a, t_b)

    def test_fix8_fix9_check_country_catches_hole_seam_and_zero_edges(self) -> None:
        d = self.root / "chk"
        paths = self._setup_two_grid_country(d)
        args = ["--dir", str(d), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "XX", *args])
        sat.main(["years", "XX", *args])
        sat.main(["cells", "XX", *args])

        # Fix 8: inject a transparent hole (alpha=0) on an interior land pixel -> Check 3 must FAIL.
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            tx, ty, blob = conn.execute("SELECT x, y, webp FROM tiles WHERE z=14 AND coast=0 LIMIT 1").fetchone()
            im = np.asarray(Image.open(io.BytesIO(blob)).convert("RGBA"), dtype=np.uint8).copy()
            im[120:136, 120:136, 3] = 0
            with conn:
                conn.execute("UPDATE tiles SET webp=? WHERE z=14 AND x=? AND y=?", (sqlite3.Binary(sat._encode_img(im, "WEBP")), tx, ty))
        finally:
            conn.close()
        self.assertFalse(sat._check_country("XX", d, self.root, paths["water"]))

        # Fix 9: when 0 boundaries are testable (all-sea z12), Check 4 must FAIL.
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            with conn:
                conn.execute("DELETE FROM tiles WHERE z = 12")
        finally:
            conn.close()
        self.assertFalse(sat._check_country("XX", d, self.root, paths["water"]))

    def test_fix10_sample_check_fails_when_missing_city(self) -> None:
        sdir = self.root / "bad_samples"
        for sub in ("eg40", "egold", "egrule-16", "eg160", "eg40s"):
            (sdir / sub).mkdir(parents=True)
        # Only 1 city in ledger (missing files and < 40 cities) -> MUST return False.
        (sdir / "egold" / "ledger.json").write_text(json.dumps({"grid": {"Osaka": {"T": [40.0, 0, 0, 0, -40.0, 0], "crs": "EPSG:32653"}}}), encoding="utf-8")
        (sdir / "eg160" / "ledger.json").write_text(json.dumps({"sq": {}}), encoding="utf-8")
        self.assertFalse(sat._check_samples(sdir, self.root / "missing_seams.png"))

    def test_fix11_sheet_crops_same_ground_and_marks_no_sample(self) -> None:
        d = self.root / "hk_sheet"
        paths = self._setup_two_grid_country(d)
        args = ["--dir", str(d), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "HK", *args])
        sat.main(["years", "HK", *args])
        sat.main(["cells", "HK", *args])
        # Synthetic HK sample covering only Kowloon (not Lantau), so Lantau must show grey "no sample" (180).
        sdir = self.root / "hk_samples"
        (sdir / "egold").mkdir(parents=True)
        (sdir / "egrule-16").mkdir(parents=True)
        (sdir / "egold" / "ledger.json").write_text(json.dumps({"grid": {"Hong Kong": {
            "T": [40.0, 0.0, 200000.0, 0.0, -40.0, 2475000.0], "crs": "EPSG:32650",
        }}}), encoding="utf-8")
        Image.fromarray(np.full((256, 256, 3), [50, 150, 50], dtype=np.uint8)).save(sdir / "egrule-16" / "Hong Kong_rule.png")
        out_png = self.root / "review_hk.png"
        sat.main(["sheet", "HK", "--dir", str(d), "--samples", str(sdir), "--out", str(out_png)])
        sh = np.asarray(Image.open(out_png))
        self.assertEqual(sh.shape[1], 3 * 512 + 16)
        # Row 2 (Lantau, far west of the synthetic sample) left column should be grey (180), not green (50, 150, 50).
        lantau_left = sh[2 * (512 + 28) + 24 : 2 * (512 + 28) + 24 + 512, :512]
        self.assertAlmostEqual(float(np.median(lantau_left[..., 0])), 180.0, delta=2.0)

    def test_fix13_plan_world_per_zone_ring_and_clipped_utm(self) -> None:
        wdir = self.root / "world_test"
        water = self.root / "w_empty2.geojson"
        _write_water_geojson(water, [])
        q = 1000
        # Two tiny zones: one at equator (0N, 15E) and one at 60N (60N, 15E).
        outlines = {"q": q, "zones": {
            "EQ": [[15000, 0, 20, 0, 0, 20, -20, 0, 0, -20]],
            "N60": [[15000, 60000, 20, 0, 0, 20, -20, 0, 0, -20]],
        }}
        reg = {"cities": [
            {"id": "EQ", "country": "AA", "box": [14.9, -0.1, 15.1, 0.1]},
            {"id": "N60", "country": "BB", "box": [14.9, 59.9, 15.1, 60.1]},
        ]}
        op, rp, vp = self.root / "o.json", self.root / "r.json", self.root / "v.json"
        op.write_text(json.dumps(outlines), encoding="utf-8")
        rp.write_text(json.dumps(reg), encoding="utf-8")
        # Include a square at 60N (33VWG) and an opposite-hemisphere square (01CBB) that must not crash UTM projection.
        vp.write_text(json.dumps(["33MWT", "33VWG", "01CBB"]), encoding="utf-8")
        sat.main(["plan", "world", "--dir", str(wdir), "--water", str(water), "--outlines", str(op), "--registry", str(rp), "--v7names", str(vp)])
        p = sat._read_json(wdir / "plan.json")
        # At 60N, cos(60)=0.5 so the 10 km ring spans ~2x more longitude than at the equator, so bounds_4326[2]-bounds_4326[0] > 0.35 deg.
        self.assertGreater(p["bounds_4326"][2] - p["bounds_4326"][0], 0.35)
        self.assertNotIn("01CBB", p["squares"])

    def test_fix14_fix15_tidy_checks_hash_and_workers_refused(self) -> None:
        d = self.root / "tidy"
        paths = self._setup_two_grid_country(d)
        args = ["--dir", str(d), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "XX", *args])
        sat.main(["years", "XX", *args])

        # Fix 15: --workers 4 must be refused.
        with self.assertRaises(SystemExit):
            sat.main(["cells", "XX", *args, "--workers", "4"])

        # Fix 14: seed cell 1 with a STALE hash, run cells --tidy on noisy >64 KB files -> no bytes fetched twice!
        rng = np.random.default_rng(11)
        noisy1 = np.stack([rng.integers(70, 110, (512, 512)), rng.integers(140, 180, (512, 512)), rng.integers(70, 110, (512, 512))], axis=-1).astype(np.uint8)
        noisy2 = np.stack([rng.integers(100, 140, (512, 512)), rng.integers(160, 200, (512, 512)), rng.integers(100, 140, (512, 512))], axis=-1).astype(np.uint8)
        for yr in ("25", "23"):
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq="49QHE"), noisy1, 795000.0, 2480000.0, 40.0, "EPSG:32649")
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq="50QKK"), noisy2, 186000.0, 2480000.0, 40.0, "EPSG:32650")
        d_noisy = self.root / "tidy_noisy"
        self._setup_two_grid_country(d_noisy)
        args_n = ["--dir", str(d_noisy), "--water", str(paths["water"]), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        self.srv.requests.clear()
        sat.main(["small", "XX", *args_n])
        sat.main(["years", "XX", *args_n])
        plan = sat._read_json(d_noisy / "plan.json")
        c1 = plan["cells"][1]
        conn = sat._open_tiles_db(d_noisy / "tiles.sqlite")
        with conn:
            conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (11, ?, ?, 'stale_hash', NULL)", (c1["x"], c1["y"]))
        conn.close()
        sat.main(["cells", "XX", *args_n, "--tidy"])
        _assert_no_overlapping_ranges(self, self.srv.requests)
        self.assertFalse((d_noisy / "cache" / "49QHE_25.sqlite").exists())
        conn2 = sqlite3.connect(str(d_noisy / "tiles.sqlite"))
        try:
            hashes = {h for (h,) in conn2.execute("SELECT hash FROM cells").fetchall()}
        finally:
            conn2.close()
        self.assertNotIn("stale_hash", hashes)

    def test_above_lat_50_makes_no_zoom_14_tiles(self) -> None:
        hi_dir = self.root / "hilat"
        sq, crs, ox, oy = "31UCT", "EPSG:32631", 400000.0, 5800000.0
        arr = np.full((512, 512, 3), (100, 130, 95), dtype=np.uint8)
        for yr in ("25", "23"):
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq=sq), arr, ox, oy, 40.0, crs)
        water_path = self.root / "water_empty.geojson"
        _write_water_geojson(water_path, [])
        op, rp, vp = self.root / "outlines.json", self.root / "registry.json", self.root / "v7names.json"
        op.write_text(json.dumps({"q": 1000, "zones": {"HI1": [[1650, 52200, 50, 0, 0, 50, -50, 0, 0, -50]]}}), encoding="utf-8")
        rp.write_text(json.dumps({"cities": [{"id": "HI1", "country": "HI", "box": [1.6, 52.15, 1.75, 52.3]}]}), encoding="utf-8")
        vp.write_text(json.dumps([sq]), encoding="utf-8")

        sat.main(["plan", "HI", "--dir", str(hi_dir), "--water", str(water_path), "--outlines", str(op), "--registry", str(rp), "--v7names", str(vp)])
        plan = sat._read_json(hi_dir / "plan.json")
        self.assertTrue(plan["cells"] and all(c["max_zoom"] == 13 for c in plan["cells"]))
        net_args = ["--dir", str(hi_dir), "--water", str(water_path), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "HI", *net_args])
        sat.main(["years", "HI", *net_args])
        sat.main(["cells", "HI", *net_args])
        conn = sqlite3.connect(str(hi_dir / "tiles.sqlite"))
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM tiles WHERE z = 14").fetchone()[0], 0)
            self.assertGreater(conn.execute("SELECT COUNT(*) FROM tiles WHERE z = 13").fetchone()[0], 0)
        finally:
            conn.close()


class TestSecondReviewRegressions(unittest.TestCase):
    """Tests for second Opus review findings 1-8 (written to fail before the fixes)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._old_test_root = os.environ.get("TW_TEST_ROOT")
        os.environ["TW_TEST_ROOT"] = str(self.root)
        self.srv_root = self.root / "server"
        self.srv = _RangeServer(self.srv_root)

    def tearDown(self) -> None:
        self.srv.close()
        if self._old_test_root is None:
            os.environ.pop("TW_TEST_ROOT", None)
        else:
            os.environ["TW_TEST_ROOT"] = self._old_test_root
        self.tmp.cleanup()

    def test_r2_f7_redirect_second_server_sees_no_request(self) -> None:
        srv2_root = self.root / "server2"
        (srv2_root / "target.bin").parent.mkdir(parents=True, exist_ok=True)
        (srv2_root / "target.bin").write_bytes(b"SECRET" * 100)
        srv2 = _RangeServer(srv2_root)
        try:
            self.srv.status_queue = [(302, {"Location": f"{srv2.base_url}/target.bin"}, b"")]
            sess = sat.FetchSession(cap_mb=1.0, min_gap=0.0, max_mbps=0.0, sleep_fn=lambda _: None)
            with self.assertRaises(sat.FetchError):
                sess.get_range(f"{self.srv.base_url}/start.bin", 0, 100)
            self.assertEqual(len(srv2.requests), 0, "Redirect target server must receive 0 requests")
        finally:
            srv2.close()

    def test_r2_f3_cutoff_body_counted_in_daily_ledger(self) -> None:
        ledger = self.root / "daily_bytes.json"
        # Server claims 500 B in Content-Range/Content-Length but closes after sending only 200 B.
        self.srv.status_queue = [(206, {"Content-Range": "bytes 0-499/10000", "Content-Length": "500"}, b"X" * 200)]
        sess = sat.FetchSession(cap_mb=1.0, min_gap=0.0, max_mbps=0.0, ledger_path=ledger, sleep_fn=lambda _: None)
        with self.assertRaises(sat.FetchError):
            sess.get_range(f"{self.srv.base_url}/cut.bin", 0, 500)
        self.assertTrue(ledger.exists(), "daily_bytes.json must be written BEFORE sending the request")
        self.assertEqual(sat._read_json(ledger)["bytes"], 500)

    def test_r2_f1_coastal_noisy_sea_on_two_sides_exact_bytes(self) -> None:
        """Made-up country with noisy >64 KB COGs and sea on two sides: cells fetches 0 bytes of 2023 and exact bytes == years printed."""
        d = self.root / "coast2"
        sq, crs, ox, oy = "49QHE", "EPSG:32649", 800000.0, 2485000.0
        rng = np.random.default_rng(123)
        # 512x512 at 40 m = 20.48 km (4x4 blocks of 128 px = 5120 m). Make 25 greener than 23 so 25 is chosen.
        n25 = np.stack([rng.integers(70, 110, (512, 512)), rng.integers(140, 180, (512, 512)), rng.integers(70, 110, (512, 512))], axis=-1).astype(np.uint8)
        n23 = np.stack([rng.integers(90, 130, (512, 512)), rng.integers(100, 140, (512, 512)), rng.integers(90, 130, (512, 512))], axis=-1).astype(np.uint8)
        _make_cog(self.srv_root / sat.COLLECTIONS["25"].format(sq=sq), n25, ox, oy, 40.0, crs, block_px=128)
        _make_cog(self.srv_root / sat.COLLECTIONS["23"].format(sq=sq), n23, ox, oy, 40.0, crs, block_px=128)

        # Sea on TWO sides (south of 22.39 and east of 113.97), leaving land ONLY in the NW corner of 49QHE.
        water = self.root / "sea2.geojson"
        _write_water_geojson(water, [(113.0, 21.5, 115.0, 22.39), (113.97, 21.5, 115.0, 23.0)])
        op, rp, vp = self.root / "o_c2.json", self.root / "r_c2.json", self.root / "v_c2.json"
        op.write_text(json.dumps({"q": 1000, "zones": {"C2": [[113920, 22400, 40, 0, 0, 30, -40, 0, 0, -30]]}}), encoding="utf-8")
        rp.write_text(json.dumps({"cities": [{"id": "C2", "country": "C2", "box": [113.91, 22.39, 113.97, 22.44]}]}), encoding="utf-8")
        vp.write_text(json.dumps([sq]), encoding="utf-8")

        sat.main(["plan", "C2", "--dir", str(d), "--water", str(water), "--outlines", str(op), "--registry", str(rp), "--v7names", str(vp)])
        args = ["--dir", str(d), "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "C2", *args])
        sat.main(["years", "C2", *args])

        years = sat._read_json(d / "years.json")
        self.srv.requests.clear()
        self.srv.total_range_bytes_sent = 0
        sat.main(["cells", "C2", *args])

        # Finding 1: sea on two sides means unplanned sea blocks sit in the cell -> MUST NOT fetch any 2023 bytes!
        self.assertFalse(any("2023" in p for p, _, _ in self.srv.requests), f"cells fetched 2023 on coastal sea blocks: {self.srv.requests}")
        # Orchestrator requirement: bytes the local server sent during cells MUST EQUAL what years printed!
        printed_bytes = sum(years["exact_bytes"].values())
        self.assertGreater(printed_bytes, 0)
        self.assertEqual(self.srv.total_range_bytes_sent, printed_bytes)

    def test_r2_f2_shifted_origin_uses_files_own_grid(self) -> None:
        """COG origin shifted 20 m off whole 100 km (like real 799980): land inside 1 file block plans 1 block, not 2-4."""
        d = self.root / "shift"
        sq, crs = "49QHE", "EPSG:32649"
        # Real Earth Genome 49QHE starts at 799980, 2400000 (20 m off 800000).
        ox, oy = 799980.0, 2479980.0
        rng = np.random.default_rng(9)
        arr = rng.integers(80, 140, size=(512, 512, 3), dtype=np.uint8)
        for yr in ("25", "23"):
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq=sq), arr, ox, oy, 40.0, crs, block_px=128)
        water = self.root / "w_sh.geojson"
        _write_water_geojson(water, [])
        # Land strictly inside file block (1, 1): x in [805100..810220], y in [2469740..2474860] -> convert center to 4326.
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lo0, la0 = tr_ll(ox + 5120 + 200, oy - 2 * 5120 + 200)
        lo1, la1 = tr_ll(ox + 2 * 5120 - 200, oy - 5120 - 200)
        sat._write_json_atomic(d / "plan.json", {
            "country": "SH", "zones": ["SH1"], "land_km2": 20.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {sq: {"crs": crs, "origin": [800000.0, 2480000.0], "blocks": [[1, 1]], "bounds_4326": [lo0 - 0.1, la0 - 0.1, lo1 + 0.1, la1 + 0.1]}},
            "cells": [], "tile_counts": {"z14_inland": 0, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        args = ["--dir", str(d), "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "SH", *args])
        sat.main(["years", "SH", *args])
        years = sat._read_json(d / "years.json")
        # Must be exactly 1 block on the file's own grid (~48 KB), NOT 4 blocks (~190 KB) from 20 m corner-shift spillover!
        self.assertEqual(len(years["needed_blocks"][sq]["base"]), 1)
        rc, cog = sat._open_cog(d, sq, "25", self.srv.base_url, session=None)
        try:
            one_block_bytes = cog.block_bytes(0, [(1, 1)])
        finally:
            rc.close()
        self.assertLessEqual(years["exact_bytes"]["base"], one_block_bytes)

    def test_r2_f5_f6_check3_border_and_check4_east_seam(self) -> None:
        """Check 3 passes when outside-country land is clear and fails on inside hole; Check 4 catches seam on non-640m-multiple east edge."""
        d = self.root / "chk56"
        # Two squares whose width is 20,000 m (NOT a multiple of 640 m: 20000 / 640 = 31.25!).
        # Square A: 500x500 at 40 m = 20,000 m, east edge at 815,000. Square B: overlaps A from 810,000 to 830,000.
        # Put a hard brightness seam right at 815,000 (east edge of A) by writing a z12 mosaic with a step there.
        crs = "EPSG:32649"
        water = self.root / "w56.geojson"
        _write_water_geojson(water, [])
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lo0, la0 = tr_ll(795000.0, 2460000.0)
        lo1, la1 = tr_ll(830000.0, 2480000.0)
        # Planned land covers only the WESTERN half of the country (inside 795000..815000), leaving outside land clear.
        lo_mid, _ = tr_ll(815000.0, 2470000.0)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo_mid), 0.5 * (la0 + la1), 14)
        tb = sat._tile_bounds_4326(14, cx, cy)
        # Country land covers the left half of tile (14, cx, cy) (right half clear) AND a strip across SQ_A's east edge (815,000) for Check 4.
        land_mid_lon = 0.5 * (tb[0] + tb[2])
        e_lo0, e_la0 = tr_ll(808000.0, 2461000.0)
        e_lo1, e_la1 = tr_ll(822000.0, 2470000.0)
        sat._write_json_atomic(d / "plan.json", {
            "country": "C56", "zones": ["Z1"], "land_km2": 100.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "MultiPolygon", "coordinates": [
                [[[lo0, tb[1]], [land_mid_lon, tb[1]], [land_mid_lon, tb[3]], [lo0, tb[3]], [lo0, tb[1]]]],
                [[[e_lo0, e_la0], [e_lo1, e_la0], [e_lo1, e_la1], [e_lo0, e_la1], [e_lo0, e_la0]]],
            ]},
            "squares": {"SQ_A": {"crs": crs, "origin": [795000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo_mid, la1]}},
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": ["SQ_A"], "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        sat._write_json_atomic(d / "small.json", {
            "country": "C56", "edge_steps": {},
            "squares": {"SQ_A": {"T": [40.0, 0.0, 795000.0, 0.0, -40.0, 2480000.0], "crs": crs, "shape": [500, 500], "pixel_m": 40.0, "score": None}},
        })
        sat._write_json_atomic(d / "years.json", {"country": "C56", "rule_version": look.RULE_VERSION, "chosen": {"SQ_A": "2025-26"}, "fill_22": {}})
        (d / "small").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((500, 500, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / "SQ_A_25.png")
        Image.fromarray(np.full((500, 500, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / "SQ_A_23.png")
        Image.fromarray(np.zeros((500, 500), dtype=np.uint8)).save(d / "small" / "SQ_A_sea.png")

        # Build z14 tile: left half (planned land) opaque green, right half (outside-country land) clear alpha=0!
        t14 = np.zeros((256, 256, 4), dtype=np.uint8)
        t14[:, :128] = [80, 140, 80, 255]
        # Build smooth z12 tiles covering [lo0..lo1, la0..la1] with uniform colour (no seam).
        tx0, ty0 = sat._lonlat_to_tile(lo0, la1, 12)
        tx1, ty1 = sat._lonlat_to_tile(lo1, la0, 12)
        yrs = sat._read_json(d / "years.json")
        chash = sat._cell_hash(["SQ_A"], yrs)
        conn = sat._open_tiles_db(d / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, cx // 8, cy // 8, chash, b""))
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash([(cx // 8, cy // 8, chash)]),))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)", (cx, cy, sqlite3.Binary(sat._encode_img(t14, "WEBP"))))
                for tx in range(tx0, tx1 + 1):
                    for ty in range(ty0, ty1 + 1):
                        im12 = np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8)
                        conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)", (tx, ty, sqlite3.Binary(sat._encode_img(im12, "WEBP"))))
        finally:
            conn.close()

        # Finding 5: good border tile with clear outside-country land + smooth z12 MUST PASS!
        self.assertTrue(sat._check_country("C56", d, self.root, water))

        # Finding 6: inject a hard +40 brightness step right at SQ_A's EAST edge (x = 815,000, non-multiple of 640 m) -> MUST FAIL!
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            with conn:
                for tx in range(tx0, tx1 + 1):
                    for ty in range(ty0, ty1 + 1):
                        bx0, by0, bx1, by1 = sat._tile_bounds_3857(12, tx, ty)
                        xs = np.linspace(bx0, bx1, 256, endpoint=False) + (bx1 - bx0) / 512.0
                        ys = np.linspace(by1, by0, 256, endpoint=False) - (by1 - by0) / 512.0
                        gx, gy = np.meshgrid(xs, ys)
                        ux, _ = sat.warp_transform("EPSG:3857", crs, gx.ravel(), gy.ravel())
                        east = np.array(ux).reshape(256, 256) >= 815000.0
                        im12 = np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8)
                        im12[east, :3] = [140, 160, 140]
                        conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)", (tx, ty, sqlite3.Binary(sat._encode_img(im12, "WEBP"))))
        finally:
            conn.close()
        self.assertFalse(sat._check_country("C56", d, self.root, water))


class TestThirdReviewRegressions(unittest.TestCase):
    """Tests for third Opus review findings 1-4 (written to fail before the fixes)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._old_test_root = os.environ.get("TW_TEST_ROOT")
        os.environ["TW_TEST_ROOT"] = str(self.root)
        self.srv_root = self.root / "server"
        self.srv = _RangeServer(self.srv_root)

    def tearDown(self) -> None:
        self.srv.close()
        if self._old_test_root is None:
            os.environ.pop("TW_TEST_ROOT", None)
        else:
            os.environ["TW_TEST_ROOT"] = self._old_test_root
        self.tmp.cleanup()

    def test_r3_f1_global_lock_cross_process_no_dir_and_shared_daily_cap(self) -> None:
        """One fixed server lock & daily ledger in artifacts/trainworld/satellite/ blocks a second process (even with --dir omitted)."""
        state_dir = self.root / "artifacts" / "trainworld" / "satellite"
        lk_dir = state_dir / "LK"
        sq, crs, ox, oy = "49QHE", "EPSG:32649", 795000.0, 2480000.0
        for yr in ("25", "23"):
            _make_cog(self.srv_root / sat.COLLECTIONS[yr].format(sq=sq), np.full((256, 256, 3), 100, dtype=np.uint8), ox, oy, 40.0, crs)
        water = self.root / "w_lk.geojson"
        _write_water_geojson(water, [])
        sat._write_json_atomic(lk_dir / "plan.json", {
            "country": "LK", "zones": ["Z1"], "land_km2": 10.0, "bounds_4326": [113.85, 22.30, 113.95, 22.40],
            "land_geojson": {"type": "Polygon", "coordinates": [[[113.85, 22.30], [113.95, 22.30], [113.95, 22.40], [113.85, 22.40], [113.85, 22.30]]]},
            "squares": {sq: {"crs": crs, "origin": [ox, oy], "blocks": [[0, 0]], "bounds_4326": [113.8, 22.2, 114.1, 22.45]}},
            "cells": [], "tile_counts": {"z14_inland": 0, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        env = dict(os.environ, TW_TEST_ROOT=str(self.root))
        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "satellite.py"),
            "small", "LK", "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0",
        ]
        # Hold the single server lock until the child prints its "waiting for the satellite-server lock" line (>5 s),
        # proving the child actually reached and blocked on the lock before we check for 0 requests.
        with sat.shared_lock.held("satellite-server", "parent-test", root=state_dir):
            proc = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            saw_waiting = False
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                if "waiting for the satellite-server lock" in line:
                    saw_waiting = True
                    break
            reqs_while_locked = len(self.srv.requests)
        rest_out, _ = proc.communicate(timeout=20)
        self.assertTrue(saw_waiting, f"Child never printed waiting line; output: {rest_out}")
        self.assertEqual(reqs_while_locked, 0, f"Server received {reqs_while_locked} requests while global lock was held")
        self.assertEqual(proc.returncode, 0, f"Child process failed: {rest_out}")
        self.assertGreater(len(self.srv.requests), 0, "Child process should have fetched after lock release")
        self.assertTrue((state_dir / "daily_bytes.json").exists(), "Shared daily_bytes.json must live in artifacts/trainworld/satellite/")

    def test_r3_f2_coast_block_with_empty_sea_fetches_no_other_year(self) -> None:
        """Coast block (2, 2) (well past 64 KB header) with no-data (0,0,0) in its sea half must NOT fetch 2023."""
        d = self.root / "empty_sea"
        sq, crs, ox, oy = "49QHE", "EPSG:32649", 800000.0, 2485000.0
        rng = np.random.default_rng(77)
        n25 = np.stack([rng.integers(70, 110, (512, 512)), rng.integers(140, 180, (512, 512)), rng.integers(70, 110, (512, 512))], axis=-1).astype(np.uint8)
        n23 = np.stack([rng.integers(90, 130, (512, 512)), rng.integers(100, 140, (512, 512)), rng.integers(90, 130, (512, 512))], axis=-1).astype(np.uint8)
        # Put empty (0,0,0) no-data pixels in the SOUTHERN half of block (2, 2) (rows 320..384, cols 256..384 -> sea!).
        n25[320:384, 256:384] = 0
        _make_cog(self.srv_root / sat.COLLECTIONS["25"].format(sq=sq), n25, ox, oy, 40.0, crs, block_px=128)
        _make_cog(self.srv_root / sat.COLLECTIONS["23"].format(sq=sq), n23, ox, oy, 40.0, crs, block_px=128)

        # Land strictly inside north half of block (2, 2): rows 260..312, cols 260..380.
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lo0, la_sea = tr_ll(ox + 260 * 40, oy - 312 * 40)
        lo1, la1 = tr_ll(ox + 380 * 40, oy - 260 * 40)
        water = self.root / "w_es.geojson"
        _write_water_geojson(water, [(113.0, 21.5, 115.0, la_sea)])
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la_sea + la1), sat.CELL_ZOOM)
        sat._write_json_atomic(d / "plan.json", {
            "country": "ES", "zones": ["Z1"], "land_km2": 10.0, "bounds_4326": [lo0, la_sea, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la_sea], [lo1, la_sea], [lo1, la1], [lo0, la1], [lo0, la_sea]]]},
            "squares": {sq: {"crs": crs, "origin": [ox, oy], "blocks": [[2, 2]], "bounds_4326": [113.8, 22.2, 114.2, 22.5]}},
            "cells": [{"x": cx, "y": cy, "max_zoom": 14, "squares": [sq], "tiles": [[cx * 8, cy * 8, 1]]}],
            "tile_counts": {"z14_inland": 0, "z14_coast": 1, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        args = ["--dir", str(d), "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "ES", *args])
        sat.main(["years", "ES", *args])
        years = sat._read_json(d / "years.json")
        self.assertEqual(years["needed_blocks"][sq]["base"], [[2, 2]])
        self.assertEqual(years["needed_blocks"][sq]["fill_23"], [], "Empty sea pixels must not plan 2023 fill blocks")
        self.assertGreater(years["exact_bytes"]["base"], 10000, "Block (2,2) must sit past the 64 KB header")
        self.srv.requests.clear()
        sat.main(["cells", "ES", *args])
        self.assertFalse(any("2023" in p for p, _, _ in self.srv.requests), f"cells fetched 2023 for empty sea: {self.srv.requests}")

    def test_r4_f2_f3_extra_hole_limit_persists_across_restart_and_resets_on_years(self) -> None:
        """10 m-only hole stops before passing --extra-hole-mb, persists across cells restarts, and resets on years."""
        d = self.root / "extra_cap"
        sq, crs, ox, oy = "49QHE", "EPSG:32649", 800000.0, 2485000.0
        rng = np.random.default_rng(91)
        n25 = np.stack([rng.integers(70, 110, (512, 512)), rng.integers(140, 180, (512, 512)), rng.integers(70, 110, (512, 512))], axis=-1).astype(np.uint8)
        n23 = np.stack([rng.integers(90, 130, (512, 512)), rng.integers(100, 140, (512, 512)), rng.integers(90, 130, (512, 512))], axis=-1).astype(np.uint8)
        # Odd-aligned 2x2 holes in blocks (2, 2) and (3, 2): every 80 m overview pixel averages with 3 non-zero
        # neighbours (>0 so years sees NO 80 m hole), while full-res bilinear keeps 0 at the centre!
        n25[301:303, 301:303] = 0
        n25[301:303, 441:443] = 0
        _make_cog(self.srv_root / sat.COLLECTIONS["25"].format(sq=sq), n25, ox, oy, 40.0, crs, block_px=128)
        _make_cog(self.srv_root / sat.COLLECTIONS["23"].format(sq=sq), n23, ox, oy, 40.0, crs, block_px=128)
        water = self.root / "w_ec.geojson"
        _write_water_geojson(water, [])
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lo0, la0 = tr_ll(ox + 260 * 40, oy - 360 * 40)
        lo1, la1 = tr_ll(ox + 500 * 40, oy - 260 * 40)
        cx0, cy0 = sat._lonlat_to_tile(lo0, la1, sat.CELL_ZOOM)
        cx1, cy1 = sat._lonlat_to_tile(lo1, la0, sat.CELL_ZOOM)
        cells = [{"x": cx, "y": cy, "max_zoom": 14, "squares": [sq], "tiles": [[cx * 8, cy * 8, 0]]}
                 for cx in range(cx0, cx1 + 1) for cy in range(cy0, cy1 + 1)]
        sat._write_json_atomic(d / "plan.json", {
            "country": "EC", "zones": ["Z1"], "land_km2": 40.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {sq: {"crs": crs, "origin": [ox, oy], "blocks": [[2, 2], [3, 2]], "bounds_4326": [113.8, 22.2, 114.2, 22.5]}},
            "cells": cells, "tile_counts": {"z14_inland": len(cells), "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 2,
        })
        args = ["--dir", str(d), "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "EC", *args])
        # Tiny budget (0.01 MB < 1 block ~0.04 MB): cells must stop BEFORE sending any 2023 request.
        sat.main(["years", "EC", *args, "--extra-hole-mb", "0.01"])
        self.assertEqual(sat._read_json(d / "years.json")["needed_blocks"][sq]["fill_23"], [])
        self.srv.requests.clear()
        with self.assertRaises(sat.CapReached):
            sat.main(["cells", "EC", *args])
        self.assertFalse(any("2023" in p for p, _, _ in self.srv.requests), "Must stop BEFORE sending 2023 request")

        # Budget for 1 block (0.05 MB) when 2 blocks (~0.075 MB) are needed across 2 cells:
        # 1st run fetches 1st block and stops before 2nd; restarting cells MUST STILL fail (persisted count!);
        # re-running years with 0.20 MB resets the count and cells succeeds.
        sat.main(["years", "EC", *args, "--extra-hole-mb", "0.05"])
        with self.assertRaises(sat.CapReached):
            sat.main(["cells", "EC", *args])
        self.assertTrue((d / "extra_hole_bytes.json").exists(), "extra_hole_bytes.json must be stored in country folder")
        with self.assertRaises(sat.CapReached):
            sat.main(["cells", "EC", *args])  # restart must NOT reset the 0.05 MB budget!
        sat.main(["years", "EC", *args, "--extra-hole-mb", "0.20"])
        self.assertEqual(sat._read_json(d / "extra_hole_bytes.json")["bytes"], 0)
        sat.main(["cells", "EC", *args])

    def test_r3_f3_hole_100m_from_block_edge_fetches_neighbour_and_has_no_dark_line(self) -> None:
        """A hole 100 m from an internal block edge must fetch the adjacent fill block so no dark line appears."""
        d = self.root / "hole_edge"
        sq, crs, ox, oy = "49QHE", "EPSG:32649", 800000.0, 2485000.0
        rng = np.random.default_rng(88)
        # 512x512 at 40 m (blocks of 128 px = 5120 m). Place a 200 m (5 px) hole at cols 120..125 (100 m west of col 128 edge!).
        n25 = np.stack([rng.integers(120, 140, (512, 512)), rng.integers(160, 180, (512, 512)), rng.integers(120, 140, (512, 512))], axis=-1).astype(np.uint8)
        n23 = np.stack([rng.integers(120, 140, (512, 512)), rng.integers(140, 160, (512, 512)), rng.integers(120, 140, (512, 512))], axis=-1).astype(np.uint8)
        n25[40:60, 120:125] = 0  # hole 120 m (3 px) west of block (0,0)|(1,0) boundary at col 128
        _make_cog(self.srv_root / sat.COLLECTIONS["25"].format(sq=sq), n25, ox, oy, 40.0, crs, block_px=128)
        _make_cog(self.srv_root / sat.COLLECTIONS["23"].format(sq=sq), n23, ox, oy, 40.0, crs, block_px=128)

        water = self.root / "w_he.geojson"
        _write_water_geojson(water, [])
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lo0, la0 = tr_ll(ox + 200, oy - 120 * 40)
        lo1, la1 = tr_ll(ox + 250 * 40, oy - 200)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), sat.CELL_ZOOM)
        sat._write_json_atomic(d / "plan.json", {
            "country": "HE", "zones": ["Z1"], "land_km2": 50.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {sq: {"crs": crs, "origin": [ox, oy], "blocks": [[0, 0], [1, 0]], "bounds_4326": [113.8, 22.2, 114.2, 22.5]}},
            "cells": [{"x": cx, "y": cy, "max_zoom": 14, "squares": [sq], "tiles": [[cx * 8, cy * 8, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 2,
        })
        args = ["--dir", str(d), "--water", str(water), "--base", self.srv.base_url, "--min-gap", "0", "--max-mbps", "0"]
        sat.main(["small", "HE", *args])
        sat.main(["years", "HE", *args])
        years = sat._read_json(d / "years.json")
        # Widened hole crosses col 128 into block (1, 0), so BOTH [0, 0] and [1, 0] must be in fill_23!
        self.assertIn([0, 0], years["needed_blocks"][sq]["fill_23"])
        self.assertIn([1, 0], years["needed_blocks"][sq]["fill_23"])
        sat.main(["cells", "HE", *args])
        # Stitch around the hole + block boundary (col 128 -> x = ox + 5120, y = oy - 50*40) and assert no dark seam!
        lo_h0, la_h0 = tr_ll(ox + 115 * 40, oy - 55 * 40)
        lo_h1, la_h1 = tr_ll(ox + 135 * 40, oy - 45 * 40)
        stitched, _ = sat._stitch_tiles(d / "tiles.sqlite", 14, (lo_h0, la_h0, lo_h1, la_h1))
        opaque = stitched[..., 3] == 255
        self.assertTrue(opaque.any())
        self.assertGreater(float(stitched[..., 1][opaque].min()), 110.0, "Dark 1-px line found near block edge")

    def test_r3_f4_check4_19600m_east_and_south_seams(self) -> None:
        """490x490 @ 40 m = 19,600 m (block 34.6 on old grid, matching real 175.6): catches BOTH east and south seams."""
        d = self.root / "chk196"
        crs = "EPSG:32649"
        water = self.root / "w196.geojson"
        _write_water_geojson(water, [])
        from pyproj import Transformer
        tr_ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
        # Square A: 19,600 m x 19,600 m (x: 795000..814600, y: 2460400..2480000).
        lo0, la0 = tr_ll(790000.0, 2455000.0)
        lo1, la1 = tr_ll(820000.0, 2485000.0)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), 14)
        sat._write_json_atomic(d / "plan.json", {
            "country": "C196", "zones": ["Z1"], "land_km2": 100.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {"SQ_A": {"crs": crs, "origin": [795000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo1, la1]}},
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": ["SQ_A"], "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        sat._write_json_atomic(d / "small.json", {
            "country": "C196", "edge_steps": {},
            "squares": {"SQ_A": {"T": [40.0, 0.0, 795000.0, 0.0, -40.0, 2480000.0], "crs": crs, "shape": [490, 490], "pixel_m": 40.0, "score": None}},
        })
        sat._write_json_atomic(d / "years.json", {"country": "C196", "rule_version": look.RULE_VERSION, "chosen": {"SQ_A": "2025-26"}, "fill_22": {}})
        (d / "small").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((490, 490, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / "SQ_A_25.png")
        Image.fromarray(np.full((490, 490, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / "SQ_A_23.png")
        Image.fromarray(np.zeros((490, 490), dtype=np.uint8)).save(d / "small" / "SQ_A_sea.png")
        yrs = sat._read_json(d / "years.json")
        chash = sat._cell_hash(["SQ_A"], yrs)
        tx0, ty0 = sat._lonlat_to_tile(lo0, la1, 12)
        tx1, ty1 = sat._lonlat_to_tile(lo1, la0, 12)

        def _write_z12(predicate):
            conn = sat._open_tiles_db(d / "tiles.sqlite")
            try:
                with conn:
                    conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, cx // 8, cy // 8, chash, b""))
                    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash([(cx // 8, cy // 8, chash)]),))
                    conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)",
                                 (cx, cy, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                    for tx in range(tx0, tx1 + 1):
                        for ty in range(ty0, ty1 + 1):
                            bx0, by0, bx1, by1 = sat._tile_bounds_3857(12, tx, ty)
                            xs = np.linspace(bx0, bx1, 256, endpoint=False) + (bx1 - bx0) / 512.0
                            ys = np.linspace(by1, by0, 256, endpoint=False) - (by1 - by0) / 512.0
                            gx, gy = np.meshgrid(xs, ys)
                            ux, uy = sat.warp_transform("EPSG:3857", crs, gx.ravel(), gy.ravel())
                            mask = predicate(np.array(ux).reshape(256, 256), np.array(uy).reshape(256, 256))
                            im12 = np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8)
                            im12[mask, :3] = [140, 160, 140]
                            conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                                         (tx, ty, sqlite3.Binary(sat._encode_img(im12, "WEBP"))))
            finally:
                conn.close()

        _write_z12(lambda ux, uy: np.zeros_like(ux, dtype=bool))
        self.assertTrue(sat._check_country("C196", d, self.root, water))
        # East edge at x = 814,600 (block 34.6 on old grid):
        _write_z12(lambda ux, uy: ux >= 814600.0)
        self.assertFalse(sat._check_country("C196", d, self.root, water))
        # South edge at y = 2,460,400 (block 34.6 on old grid):
        _write_z12(lambda ux, uy: uy <= 2460400.0)
        self.assertFalse(sat._check_country("C196", d, self.root, water))


class TestOpusCheckRegressions(unittest.TestCase):
    """Tests for satfix Opus review findings 1-4 (check 4 excess, check 5 80 m expected, 49QHE year, stale hashes)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_opus_f1_check4_30_step_calm_vs_rough_fails(self) -> None:
        # Calm ground (std~1) on the west, rough ground (oscillating +-35 per block) on the east, plus a +30 step at the edge.
        k = 8
        bh, bw = 20, 16
        rng = np.random.default_rng(7)
        img = np.zeros((bh * k, bw * k, 3), dtype=np.float32)
        for r in range(bh):
            for c in range(bw):
                if c < 8:
                    val = 90.0 + rng.uniform(-1.0, 1.0, 3)
                else:
                    # Rough checkerboard-like terrain (amplitude 35) shifted +30 above the calm side:
                    val = 90.0 + 30.0 + (35.0 if (r + c) % 2 == 0 else -10.0) + rng.uniform(-2.0, 2.0, 3)
                img[r * k : (r + 1) * k, c * k : (c + 1) * k] = np.clip(val, 1, 255)
        sea = np.zeros((bh * k, bw * k), dtype=np.uint8)
        exc = look.edge_jump_excess(img, sea, k, pos=8, axis=1, window=4)
        self.assertIsNotNone(exc)
        self.assertGreater(exc, look.EDGE_EXCESS_LIMIT)

    def test_opus_f2_f3_f4_shifted_non_49qhe_square_49qhe_year_and_stale_hashes(self) -> None:
        d = self.root / "two_sq"
        d.mkdir(parents=True)
        water = self.root / "empty_water.geojson"
        _write_water_geojson(water, [])
        crs = "EPSG:32649"
        lo0, la0, lo1, la1 = sat.transform_bounds(crs, "EPSG:4326", 790000.0, 2460000.0, 825000.0, 2480000.0)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), 14)
        sat._write_json_atomic(d / "plan.json", {
            "country": "HK", "zones": ["Z1"], "land_km2": 200.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {
                "49QHE": {"crs": crs, "origin": [790000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo1, la1]},
                "50QKK": {"crs": crs, "origin": [808000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo1, la1]},
            },
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": ["49QHE", "50QKK"], "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 2,
        })
        sat._write_json_atomic(d / "small.json", {
            "country": "HK", "edge_steps": {},
            "squares": {
                "49QHE": {"T": [80.0, 0.0, 790000.0, 0.0, -80.0, 2480000.0], "crs": crs, "shape": [250, 250], "pixel_m": 80.0, "score": None},
                "50QKK": {"T": [80.0, 0.0, 808000.0, 0.0, -80.0, 2480000.0], "crs": crs, "shape": [250, 250], "pixel_m": 80.0, "score": None},
            },
        })
        yrs = {"country": "HK", "rule_version": look.RULE_VERSION, "chosen": {"49QHE": "2025-26", "50QKK": "2025-26"}, "fill_22": {}}
        sat._write_json_atomic(d / "years.json", yrs)
        (d / "small").mkdir(parents=True, exist_ok=True)
        for sq in ("49QHE", "50QKK"):
            Image.fromarray(np.full((250, 250, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / f"{sq}_25.png")
            Image.fromarray(np.full((250, 250, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / f"{sq}_23.png")
            Image.fromarray(np.zeros((250, 250), dtype=np.uint8)).save(d / "small" / f"{sq}_sea.png")

        # Write matching tiles, cell hash, and low_hash -> clean check MUST PASS.
        tx0, ty0 = sat._lonlat_to_tile(lo0, la1, 12)
        tx1, ty1 = sat._lonlat_to_tile(lo1, la0, 12)
        chash = sat._cell_hash(["49QHE", "50QKK"], yrs)
        lhash = sat._low_hash([(cx // 8, cy // 8, chash)])
        conn = sat._open_tiles_db(d / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)",
                             (sat.CELL_ZOOM, cx // 8, cy // 8, chash, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "PNG"))))
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (lhash,))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)",
                             (cx, cy, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                for tx in range(tx0, tx1 + 1):
                    for ty in range(ty0, ty1 + 1):
                        conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                                     (tx, ty, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
        finally:
            conn.close()
        self.assertTrue(sat._check_country("HK", d, self.root, water))

        # Finding 4a: stale cell hash MUST FAIL.
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            with conn:
                conn.execute("UPDATE cells SET hash = 'stale00000000000'")
        finally:
            conn.close()
        self.assertFalse(sat._check_country("HK", d, self.root, water))

        # Finding 4b: valid cell hash + stale low_hash MUST FAIL; re-running `low` MUST PASS.
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            with conn:
                conn.execute("UPDATE cells SET hash = ?", (chash,))
                conn.execute("UPDATE meta SET value = 'stale_low_hash' WHERE key = 'low_hash'")
        finally:
            conn.close()
        self.assertFalse(sat._check_country("HK", d, self.root, water))
        sat.main(["low", "HK", "--dir", str(d)])
        self.assertTrue(sat._check_country("HK", d, self.root, water))

        # Finding 2: shift ONLY non-49QHE square (50QKK) by +20 in its 80 m copy -> Check 5 MUST FAIL!
        Image.fromarray(np.full((250, 250, 3), [120, 140, 120], dtype=np.uint8)).save(d / "small" / "50QKK_25.png")
        self.assertFalse(sat._check_country("HK", d, self.root, water))
        Image.fromarray(np.full((250, 250, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / "50QKK_25.png")

        # Finding 3: moving 50QKK to 2023 while 49QHE stays 2025-26 must NOT disable the 49QHE sample check!
        # Keep 50QKK's 2023 pixels matching the tiles (after tone()) so Check 5 PASSES and ONLY 5b fails!
        sdir = self.root / "hk_samp"
        (sdir / "egold").mkdir(parents=True)
        (sdir / "egrule-16").mkdir(parents=True)
        sat._write_json_atomic(sdir / "egold" / "ledger.json", {
            "grid": {"Hong Kong": {"T": [80.0, 0.0, 790000.0, 0.0, -80.0, 2480000.0], "crs": crs, "shape": [250, 250]}}
        })
        Image.fromarray(np.full((250, 250, 3), [130, 150, 130], dtype=np.uint8)).save(sdir / "egrule-16" / "Hong Kong_rule.png")
        Image.fromarray(np.zeros((250, 250), dtype=np.uint8)).save(sdir / "egold" / "Hong Kong_sea.png")
        # Inverse-tone [100, 120, 100] so tone(50QKK_23) == [100, 120, 100] and Check 5 passes!
        inv_23 = np.rint([(100 + 4.93) / 0.94, (120 + 2.46) / 0.97, (100 + 4.92) / 1.01]).astype(np.uint8)
        Image.fromarray(np.full((250, 250, 3), inv_23, dtype=np.uint8)).save(d / "small" / "50QKK_23.png")
        yrs["chosen"]["50QKK"] = "2023"
        sat._write_json_atomic(d / "years.json", yrs)
        chash2 = sat._cell_hash(["49QHE", "50QKK"], yrs)
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            with conn:
                conn.execute("UPDATE cells SET hash = ?", (chash2,))
        finally:
            conn.close()
        sat.main(["low", "HK", "--dir", str(d)])
        # Without the accepted sample, Check 3, 4, 5 all PASS (proving 50QKK's 2023 tiles are valid):
        self.assertTrue(sat._check_country("HK", d, self.root, water))
        # With the shifted 49QHE sample, 5b MUST STILL RUN and FAIL even though 50QKK is 2023:
        self.assertFalse(sat._check_country("HK", d, sdir, water))

    def test_one_square_country_and_small_atoll_pass(self) -> None:
        water = self.root / "empty_water.geojson"
        _write_water_geojson(water, [])
        crs = "EPSG:32649"
        # Country strictly inside ONE square (5 km x 5 km inside a 20 km x 20 km square) -> 0 inner edges, Check 4 passes!
        d1 = self.root / "one_sq"
        d1.mkdir(parents=True)
        lo0, la0, lo1, la1 = sat.transform_bounds(crs, "EPSG:4326", 802000.0, 2468000.0, 807000.0, 2473000.0)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), 14)
        sat._write_json_atomic(d1 / "plan.json", {
            "country": "OS", "zones": ["Z1"], "land_km2": 25.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {"SQ_A": {"crs": crs, "origin": [795000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo1, la1]}},
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": ["SQ_A"], "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        sat._write_json_atomic(d1 / "small.json", {
            "country": "OS", "edge_steps": {},
            "squares": {"SQ_A": {"T": [80.0, 0.0, 795000.0, 0.0, -80.0, 2480000.0], "crs": crs, "shape": [250, 250], "pixel_m": 80.0, "score": None}},
        })
        yrs = {"country": "OS", "rule_version": look.RULE_VERSION, "chosen": {"SQ_A": "2025-26"}, "fill_22": {}}
        sat._write_json_atomic(d1 / "years.json", yrs)
        (d1 / "small").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((250, 250, 3), [100, 120, 100], dtype=np.uint8)).save(d1 / "small" / "SQ_A_25.png")
        Image.fromarray(np.full((250, 250, 3), [100, 120, 100], dtype=np.uint8)).save(d1 / "small" / "SQ_A_23.png")
        Image.fromarray(np.zeros((250, 250), dtype=np.uint8)).save(d1 / "small" / "SQ_A_sea.png")
        chash = sat._cell_hash(["SQ_A"], yrs)
        tx0, ty0 = sat._lonlat_to_tile(lo0, la1, 12)
        tx1, ty1 = sat._lonlat_to_tile(lo1, la0, 12)
        conn = sat._open_tiles_db(d1 / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, cx // 8, cy // 8, chash, b""))
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash([(cx // 8, cy // 8, chash)]),))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)",
                             (cx, cy, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                for tx in range(tx0, tx1 + 1):
                    for ty in range(ty0, ty1 + 1):
                        conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                                     (tx, ty, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
        finally:
            conn.close()
        self.assertTrue(sat._check_country("OS", d1, self.root, water))

        # Small atoll (300 m x 300 m, smaller than one 640 m block) -> 0 expected blocks, Check 4 & Check 5 both pass!
        d2 = self.root / "atoll"
        d2.mkdir(parents=True)
        ao0, aa0, ao1, aa1 = sat.transform_bounds(crs, "EPSG:4326", 804000.0, 2470000.0, 804300.0, 2470300.0)
        acx, acy = sat._lonlat_to_tile(0.5 * (ao0 + ao1), 0.5 * (aa0 + aa1), 14)
        sat._write_json_atomic(d2 / "plan.json", {
            "country": "AT", "zones": ["Z1"], "land_km2": 0.09, "bounds_4326": [ao0, aa0, ao1, aa1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[ao0, aa0], [ao1, aa0], [ao1, aa1], [ao0, aa1], [ao0, aa0]]]},
            "squares": {"SQ_A": {"crs": crs, "origin": [795000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [ao0, aa0, ao1, aa1]}},
            "cells": [{"x": acx // 8, "y": acy // 8, "max_zoom": 14, "squares": ["SQ_A"], "tiles": [[acx, acy, 0]]}],
            "tile_counts": {"z14_inland": 0, "z14_coast": 1, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        sat._write_json_atomic(d2 / "small.json", sat._read_json(d1 / "small.json"))
        sat._write_json_atomic(d2 / "years.json", yrs)
        (d2 / "small").mkdir(parents=True, exist_ok=True)
        for fn in ("SQ_A_25.png", "SQ_A_23.png", "SQ_A_sea.png"):
            Image.open(d1 / "small" / fn).save(d2 / "small" / fn)
        ach = sat._cell_hash(["SQ_A"], yrs)
        conn = sat._open_tiles_db(d2 / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, acx // 8, acy // 8, ach, b""))
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash([(acx // 8, acy // 8, ach)]),))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)",
                             (acx, acy, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                atx, aty = sat._lonlat_to_tile(0.5 * (ao0 + ao1), 0.5 * (aa0 + aa1), 12)
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                             (atx, aty, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
        finally:
            conn.close()
        self.assertTrue(sat._check_country("AT", d2, self.root, water))

    def test_one_pair_snow_line_does_not_fail_and_beyond_border_not_compared(self) -> None:
        # 1 pair across a +80 snow line must NOT fail (too short to judge, < MIN_EDGE_PAIRS).
        k, bh, bw = 8, 20, 16
        img = np.full((bh * k, bw * k, 3), 80.0, dtype=np.float32)
        img[:, 8 * k :] = 160.0  # +80 snow line
        sea = np.full((bh * k, bw * k), 255, dtype=np.uint8)
        sea[5 * k : 6 * k, :] = 0  # ONLY 1 land row!
        exc, n_pairs = look.edge_jump_excess_with_count(img, sea, k, pos=8, axis=1, window=4)
        self.assertEqual(n_pairs, 1)
        self.assertLess(n_pairs, look.MIN_EDGE_PAIRS)

        # Ground beyond the border (outside land_geom) where tiles and expected differ by +60 must NOT fail Check 5!
        water = self.root / "empty_water.geojson"
        _write_water_geojson(water, [])
        crs = "EPSG:32649"
        d = self.root / "border_only"
        d.mkdir(parents=True)
        lo0, la0, lo1, la1 = sat.transform_bounds(crs, "EPSG:4326", 800000.0, 2466000.0, 804000.0, 2472000.0)
        lo_all0, la_all0, lo_all1, la_all1 = sat.transform_bounds(crs, "EPSG:4326", 800000.0, 2466000.0, 812000.0, 2472000.0)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), 14)
        sat._write_json_atomic(d / "plan.json", {
            "country": "BO", "zones": ["Z1"], "land_km2": 24.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {"SQ_A": {"crs": crs, "origin": [795000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo1, la1]}},
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": ["SQ_A"], "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        sat._write_json_atomic(d / "small.json", {
            "country": "BO", "edge_steps": {},
            "squares": {"SQ_A": {"T": [80.0, 0.0, 795000.0, 0.0, -80.0, 2480000.0], "crs": crs, "shape": [250, 250], "pixel_m": 80.0, "score": None}},
        })
        yrs = {"country": "BO", "rule_version": look.RULE_VERSION, "chosen": {"SQ_A": "2025-26"}, "fill_22": {}}
        sat._write_json_atomic(d / "years.json", yrs)
        (d / "small").mkdir(parents=True, exist_ok=True)
        # Inside planned land (x <= 804000 -> col <= 112): [100,120,100]. Outside planned land (col > 115): [180,180,180]!
        arr25 = np.full((250, 250, 3), [100, 120, 100], dtype=np.uint8)
        arr25[:, 120:] = [180, 180, 180]
        Image.fromarray(arr25).save(d / "small" / "SQ_A_25.png")
        Image.fromarray(arr25).save(d / "small" / "SQ_A_23.png")
        Image.fromarray(np.zeros((250, 250), dtype=np.uint8)).save(d / "small" / "SQ_A_sea.png")
        chash = sat._cell_hash(["SQ_A"], yrs)
        tx0, ty0 = sat._lonlat_to_tile(lo_all0, la_all1, 12)
        tx1, ty1 = sat._lonlat_to_tile(lo_all1, la_all0, 12)
        conn = sat._open_tiles_db(d / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, cx // 8, cy // 8, chash, b""))
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash([(cx // 8, cy // 8, chash)]),))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)",
                             (cx, cy, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                for tx in range(tx0, tx1 + 1):
                    for ty in range(ty0, ty1 + 1):
                        conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                                     (tx, ty, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
        finally:
            conn.close()
        self.assertTrue(sat._check_country("BO", d, self.root, water))

    def test_thirty_squares_one_small_shifted_20_fails(self) -> None:
        # 30 squares in a 6x5 grid: 29 match [100,120,100], 1 small square (3.3% of blocks) is shifted +20 -> MUST FAIL!
        water = self.root / "empty_water.geojson"
        _write_water_geojson(water, [])
        crs = "EPSG:32649"
        d = self.root / "thirty_sq"
        d.mkdir(parents=True)
        (d / "small").mkdir(parents=True, exist_ok=True)
        # 6x5 non-overlapping 4 km squares (24 km x 20 km total)
        x0_all, y1_all = 800000.0, 2480000.0
        sq_m = 4000.0
        lo0, la0, lo1, la1 = sat.transform_bounds(crs, "EPSG:4326", x0_all, y1_all - 5 * sq_m, x0_all + 6 * sq_m, y1_all)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), 14)
        plan_sqs, small_sqs, chosen = {}, {}, {}
        for r in range(5):
            for c in range(6):
                sq = f"SQ_{r}_{c}"
                sx0, sy1 = x0_all + c * sq_m, y1_all - r * sq_m
                sbb = list(sat.transform_bounds(crs, "EPSG:4326", sx0, sy1 - sq_m, sx0 + sq_m, sy1))
                plan_sqs[sq] = {"crs": crs, "origin": [sx0, sy1], "blocks": [[0, 0]], "bounds_4326": sbb}
                small_sqs[sq] = {"T": [80.0, 0.0, sx0, 0.0, -80.0, sy1], "crs": crs, "shape": [50, 50], "pixel_m": 80.0, "score": None}
                chosen[sq] = "2025-26"
                col = [120, 140, 120] if (r == 4 and c == 5) else [100, 120, 100]
                Image.fromarray(np.full((50, 50, 3), col, dtype=np.uint8)).save(d / "small" / f"{sq}_25.png")
                Image.fromarray(np.full((50, 50, 3), col, dtype=np.uint8)).save(d / "small" / f"{sq}_23.png")
                Image.fromarray(np.zeros((50, 50), dtype=np.uint8)).save(d / "small" / f"{sq}_sea.png")
        sat._write_json_atomic(d / "plan.json", {
            "country": "T30", "zones": ["Z1"], "land_km2": 480.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": plan_sqs,
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": sorted(plan_sqs), "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 30,
        })
        sat._write_json_atomic(d / "small.json", {"country": "T30", "edge_steps": {}, "squares": small_sqs})
        yrs = {"country": "T30", "rule_version": look.RULE_VERSION, "chosen": chosen, "fill_22": {}}
        sat._write_json_atomic(d / "years.json", yrs)
        chash = sat._cell_hash(sorted(plan_sqs), yrs)
        tx0, ty0 = sat._lonlat_to_tile(lo0, la1, 12)
        tx1, ty1 = sat._lonlat_to_tile(lo1, la0, 12)
        conn = sat._open_tiles_db(d / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, cx // 8, cy // 8, chash, b""))
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash([(cx // 8, cy // 8, chash)]),))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (14, ?, ?, 0, ?)",
                             (cx, cy, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                for tx in range(tx0, tx1 + 1):
                    for ty in range(ty0, ty1 + 1):
                        conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                                     (tx, ty, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
        finally:
            conn.close()
        self.assertFalse(sat._check_country("T30", d, self.root, water))

    def test_cells_removes_obsolete_cell_rows(self) -> None:
        d = self.root / "obsolete_cell"
        d.mkdir(parents=True)
        water = self.root / "empty_water.geojson"
        _write_water_geojson(water, [])
        crs = "EPSG:32649"
        lo0, la0, lo1, la1 = sat.transform_bounds(crs, "EPSG:4326", 802000.0, 2468000.0, 807000.0, 2473000.0)
        cx, cy = sat._lonlat_to_tile(0.5 * (lo0 + lo1), 0.5 * (la0 + la1), 14)
        sat._write_json_atomic(d / "plan.json", {
            "country": "OB", "zones": ["Z1"], "land_km2": 25.0, "bounds_4326": [lo0, la0, lo1, la1],
            "land_geojson": {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]},
            "squares": {"SQ_A": {"crs": crs, "origin": [795000.0, 2480000.0], "blocks": [[0, 0]], "bounds_4326": [lo0, la0, lo1, la1]}},
            "cells": [{"x": cx // 8, "y": cy // 8, "max_zoom": 14, "squares": ["SQ_A"], "tiles": [[cx, cy, 0]]}],
            "tile_counts": {"z14_inland": 1, "z14_coast": 0, "z13_inland": 0, "z13_coast": 0}, "total_blocks": 1,
        })
        sat._write_json_atomic(d / "small.json", {
            "country": "OB", "edge_steps": {},
            "squares": {"SQ_A": {"T": [80.0, 0.0, 795000.0, 0.0, -80.0, 2480000.0], "crs": crs, "shape": [250, 250], "pixel_m": 80.0, "score": None}},
        })
        yrs = {"country": "OB", "rule_version": look.RULE_VERSION, "chosen": {"SQ_A": "2025-26"}, "fill_22": {}}
        sat._write_json_atomic(d / "years.json", yrs)
        chash = sat._cell_hash(["SQ_A"], yrs)
        ox, oy = cx // 8 + 99, cy // 8 + 99
        blob = sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))
        conn = sat._open_tiles_db(d / "tiles.sqlite")
        try:
            with conn:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)",
                             (sat.CELL_ZOOM, cx // 8, cy // 8, chash, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "PNG"))))
                # Obsolete cell row not in plan, with z11..14 tiles under it, plus a stray z5 tile:
                conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)",
                             (sat.CELL_ZOOM, ox, oy, "oldhash", b""))
                for z in range(sat.CELL_ZOOM, 15):
                    s = 2 ** (z - sat.CELL_ZOOM)
                    conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (?, ?, ?, 0, ?)", (z, ox * s, oy * s, blob))
                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (5, 0, 0, 0, ?)", (blob,))
        finally:
            conn.close()
        sat.main(["cells", "OB", "--dir", str(d), "--water", str(water), "--offline"])
        sat.main(["low", "OB", "--dir", str(d)])
        conn = sqlite3.connect(str(d / "tiles.sqlite"))
        try:
            rows = conn.execute("SELECT x, y FROM cells WHERE z = ?", (sat.CELL_ZOOM,)).fetchall()
            leftover = []
            for z in range(sat.CELL_ZOOM, 15):
                s = 2 ** (z - sat.CELL_ZOOM)
                leftover.extend(conn.execute("SELECT z, x, y FROM tiles WHERE z = ? AND x BETWEEN ? AND ? AND y BETWEEN ? AND ?",
                                             (z, ox * s, (ox + 1) * s - 1, oy * s, (oy + 1) * s - 1)).fetchall())
            stray_z5 = conn.execute("SELECT x, y FROM tiles WHERE z = 5 AND x = 0 AND y = 0").fetchall()
        finally:
            conn.close()
        self.assertEqual(rows, [(cx // 8, cy // 8)])
        self.assertEqual(leftover, [])
        self.assertEqual(stray_z5, [])

    def test_51_zones_plan_saves_land_file_and_checks_planned_land_only(self) -> None:
        # 51 zones forming an L-shape across 49QHE and 50QKK; 50QKK's far east edge lies abroad inside the country bbox.
        d = self.root / "big51"
        d.mkdir(parents=True)
        water = self.root / "w51.geojson"
        _write_water_geojson(water, [])
        # 51 tiny zones along 22.25..22.35N, 113.95..114.05E (crossing 114E seam between 49QHE and 50QKK)
        # plus 1 zone at 22.15N, 114.12E so the country bbox extends east past 50QKK's planned land!
        q = 10000
        def _enc_box(lo0: float, la0: float, lo1: float, la1: float) -> list[int]:
            pts = [(round(lo0 * q), round(la0 * q)), (round(lo1 * q), round(la0 * q)),
                   (round(lo1 * q), round(la1 * q)), (round(lo0 * q), round(la1 * q)), (round(lo0 * q), round(la0 * q))]
            out = [pts[0][0], pts[0][1]]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                out.extend([x1 - x0, y1 - y0])
            return out

        zones, cities = {}, []
        for i in range(50):
            la = 22.25 + (i % 10) * 0.01
            lo = 113.95 + (i // 10) * 0.02
            zid = f"Z{i:02d}"
            zones[zid] = [_enc_box(lo, la, lo + 0.018, la + 0.008)]
            cities.append({"id": zid, "country": "B51"})
        zones["Z50"] = [_enc_box(114.12, 22.10, 114.14, 22.12)]
        cities.append({"id": "Z50", "country": "B51"})
        outlines = self.root / "outlines51.json"
        registry = self.root / "registry51.json"
        v7names = self.root / "v7names51.json"
        sat._write_json_atomic(outlines, {"q": q, "zones": zones})
        sat._write_json_atomic(registry, {"cities": cities})
        sat._write_json_atomic(v7names, ["49QHE", "50QKK"])
        sat.main(["plan", "B51", "--dir", str(d), "--outlines", str(outlines), "--registry", str(registry), "--v7names", str(v7names), "--water", str(water)])
        plan = sat._read_json(d / "plan.json")
        self.assertEqual(plan.get("land_file"), "land.geojson")
        self.assertTrue((d / "land.geojson").exists())

        # Create synthetic 80 m small copies where 49QHE ends at 812,000 E (~114.02E, inside planned land) and 50QKK covers 114.00..114.20E.
        crs49, crs50 = "EPSG:32649", "EPSG:32650"
        sat._write_json_atomic(d / "small.json", {
            "country": "B51", "edge_steps": {},
            "squares": {
                "49QHE": {"T": [80.0, 0.0, 790000.0, 0.0, -80.0, 2485000.0], "crs": crs49, "shape": [400, 275], "pixel_m": 80.0, "score": None},
                "50QKK": {"T": [80.0, 0.0, 185000.0, 0.0, -80.0, 2485000.0], "crs": crs50, "shape": [400, 275], "pixel_m": 80.0, "score": None},
            },
        })
        yrs = {"country": "B51", "rule_version": look.RULE_VERSION, "chosen": {"49QHE": "2025-26", "50QKK": "2025-26"}, "fill_22": {}}
        sat._write_json_atomic(d / "years.json", yrs)
        (d / "small").mkdir(parents=True, exist_ok=True)
        for sq in ("49QHE", "50QKK"):
            Image.fromarray(np.full((400, 275, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / f"{sq}_25.png")
            Image.fromarray(np.full((400, 275, 3), [100, 120, 100], dtype=np.uint8)).save(d / "small" / f"{sq}_23.png")
            Image.fromarray(np.zeros((400, 275), dtype=np.uint8)).save(d / "small" / f"{sq}_sea.png")

        # Write tiles ONLY for planned cells (no tiles beyond the border!) -> Check 3, 4, 5 MUST PASS!
        def _write_plan_tiles(step_east: bool = False) -> None:
            conn = sat._open_tiles_db(d / "tiles.sqlite")
            ch_list = []
            try:
                with conn:
                    for cell in plan["cells"]:
                        cx, cy, z = cell["x"], cell["y"], cell["max_zoom"]
                        ch = sat._cell_hash(cell["squares"], yrs)
                        ch_list.append((cx, cy, ch))
                        conn.execute("INSERT OR REPLACE INTO cells (z, x, y, hash, z11_png) VALUES (?, ?, ?, ?, ?)", (sat.CELL_ZOOM, cx, cy, ch, b""))
                        for tx, ty, _ in cell["tiles"]:
                            conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (?, ?, ?, 0, ?)",
                                         (z, tx, ty, sqlite3.Binary(sat._encode_img(np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8), "WEBP"))))
                        for dx in range(2):
                            for dy in range(2):
                                tx, ty = cx * 2 + dx, cy * 2 + dy
                                im12 = np.full((256, 256, 4), [100, 120, 100, 255], dtype=np.uint8)
                                if step_east:
                                    bx0, by0, bx1, by1 = sat._tile_bounds_3857(12, tx, ty)
                                    xs = np.linspace(bx0, bx1, 256, endpoint=False) + (bx1 - bx0) / 512.0
                                    ys = np.linspace(by1, by0, 256, endpoint=False) - (by1 - by0) / 512.0
                                    gx, gy = np.meshgrid(xs, ys)
                                    ux, _ = sat.warp_transform("EPSG:3857", crs49, gx.ravel(), gy.ravel())
                                    im12[np.array(ux).reshape(256, 256) >= 812000.0, :3] = [130, 150, 130]
                                conn.execute("INSERT OR REPLACE INTO tiles (z, x, y, coast, webp) VALUES (12, ?, ?, 0, ?)",
                                             (tx, ty, sqlite3.Binary(sat._encode_img(im12, "WEBP"))))
                    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('low_hash', ?)", (sat._low_hash(ch_list),))
            finally:
                conn.close()

        _write_plan_tiles(step_east=False)
        self.assertTrue(sat._check_country("B51", d, self.root, water))
        # Same plan with a +30 step on the inner 49QHE east edge (812,000) MUST FAIL!
        _write_plan_tiles(step_east=True)
        self.assertFalse(sat._check_country("B51", d, self.root, water))
        # Plan missing both land_geojson and land_file MUST be refused by _check_country!
        _write_plan_tiles(step_east=False)
        plan.pop("land_file", None)
        plan.pop("land_geojson", None)
        sat._write_json_atomic(d / "plan.json", plan)
        self.assertFalse(sat._check_country("B51", d, self.root, water))


if __name__ == "__main__":
    unittest.main()
