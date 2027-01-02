"""Tests for offline railway and hill layer packer (T-8740).

Covers offline_layers.py listed under
docs/code-map.md "### Benches, deploy and tables".
Runs offline on synthetic PMTiles, stations, stops.pkl and zone outlines.
"""
from __future__ import annotations

import gzip
import json
import math
import pickle
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offline_layers as ol  # noqa: E402
import testroot  # noqa: E402


def _encode_mvt_string(s: str) -> bytes:
    return ol._pb_bytes(1, s.encode("utf-8"))


def _encode_mvt_uint(n: int) -> bytes:
    return ol._pb_varint(5, n)


def _encode_zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 31)


def _encode_mvt_linestring(pts: list[tuple[int, int]]) -> bytes:
    # MoveTo(1), then LineTo(len-1)
    ints = [(1 | (1 << 3))]
    cx = cy = 0
    x0, y0 = pts[0]
    ints.append(_encode_zigzag(x0 - cx))
    ints.append(_encode_zigzag(y0 - cy))
    cx, cy = x0, y0
    if len(pts) > 1:
        ints.append(2 | ((len(pts) - 1) << 3))
        for x, y in pts[1:]:
            ints.append(_encode_zigzag(x - cx))
            ints.append(_encode_zigzag(y - cy))
            cx, cy = x, y
    return b"".join(ol._encode_varint(v) for v in ints)


def _build_mvt_layer(name: bytes, features: list[tuple[int, bytes, dict[bytes, bytes]]], extent: int = 4096) -> bytes:
    keys: dict[bytes, int] = {}
    vals: dict[bytes, int] = {}
    feats_raw = bytearray()
    for gtype, geom, props in features:
        tags = bytearray()
        for k, v in props.items():
            ki = keys.setdefault(k, len(keys))
            vi = vals.setdefault(v, len(vals))
            tags += ol._encode_varint(ki) + ol._encode_varint(vi)
        feat = ol._pb_bytes(2, bytes(tags)) + ol._pb_varint(3, gtype) + ol._pb_bytes(4, geom)
        feats_raw += ol._pb_bytes(2, feat)
    body = (
        ol._pb_varint(15, 2)
        + ol._pb_bytes(1, name)
        + bytes(feats_raw)
        + b"".join(ol._pb_bytes(3, k) for k in keys)
        + b"".join(ol._pb_bytes(4, v) for v in vals)
        + ol._pb_varint(5, extent)
    )
    return ol._pb_bytes(3, body)


def _write_synthetic_pmtiles(path: Path, tiles: list[tuple[int, int, bytes]], meta: dict) -> None:
    entries = []
    data = bytearray()
    for tid, run_len, raw_tile in tiles:
        comp = gzip.compress(raw_tile, compresslevel=9, mtime=0)
        entries.append((tid, run_len, len(comp), len(data)))
        data += comp
    root = ol._encode_pmtiles_dir(entries)
    meta_b = gzip.compress(json.dumps(meta).encode("utf-8"), compresslevel=9, mtime=0)
    a = ol.PMTILES_HEADER_SIZE
    b = a + len(root)
    c = b + len(meta_b)
    d = c
    header = struct.pack(
        ol.PMTILES_HEADER_FMT,
        ol.PMTILES_MAGIC,
        3,
        a, len(root),
        b, len(meta_b),
        c, 0,
        d, len(data),
        sum(r for _, r, _ in tiles),
        len(entries),
        len(entries),
        1,
        ol.COMP_GZIP,
        ol.COMP_GZIP,
        1,      # tile_type = MVT
        6, 12,  # min_zoom, max_zoom
        -80_000_000, 43_000_000, -79_000_000, 44_000_000,
        10, -79_400_000, 43_650_000,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + root + meta_b + bytes(data))


class TestOfflineLayers(unittest.TestCase):
    def setUp(self) -> None:
        self.tw = testroot.make(self)
        self.maps = self.tw.parent
        self.noritetsu = self.maps / "noritetsu"
        self.realgraph = self.tw / "data" / "packs" / "realgraph"
        self.frozen = self.tw / "data" / "frozen" / "20270101-000000"
        self.out = self.maps / "out_xx"
        self._build_fixture("xx")

    def _build_fixture(self, cc: str) -> None:
        # 1. PMTiles with track layer (kept + unread fields) and extra points layer, plus a points-only tile
        geom1 = _encode_mvt_linestring([(100, 100), (1500, 1800), (3000, 2200)])
        geom2 = _encode_mvt_linestring([(500, 3500), (2500, 2500)])
        track_layer = _build_mvt_layer(
            b"track",
            [
                (
                    2,
                    geom1,
                    {
                        b"k": _encode_mvt_string("rail"),
                        b"r": _encode_mvt_uint(0),
                        b"n": _encode_mvt_uint(0),
                        b"x": _encode_mvt_uint(1),
                        b"nm": _encode_mvt_string("Secret Register Line"),
                        b"c": _encode_mvt_string("#ff0000"),
                        b"w": _encode_mvt_uint(3),
                        b"p": _encode_mvt_uint(1),
                    },
                ),
                (
                    2,
                    geom2,
                    {
                        b"k": _encode_mvt_string("subway"),
                        b"r": _encode_mvt_uint(1),
                        b"nm": _encode_mvt_string("Line 1"),
                    },
                ),
            ],
        )
        points_layer = _build_mvt_layer(
            b"points",
            [(1, ol._encode_varint(9) + ol._encode_varint(200) + ol._encode_varint(200), {b"nm": _encode_mvt_string("Pt")})],
        )
        tid_main = ol.zxy_to_tile_id(11, 572, 748)
        tid_pts_only = ol.zxy_to_tile_id(11, 573, 748)
        _write_synthetic_pmtiles(
            self.noritetsu / "dist" / "data" / f"{cc}.pmtiles",
            [(tid_main, 1, track_layer + points_layer), (tid_pts_only, 1, points_layer)],
            meta={
                "name": "noritetsu",
                "vector_layers": [
                    {"id": "track", "fields": {"k": "String", "nm": "String"}},
                    {"id": "points", "fields": {"nm": "String"}},
                ],
            },
        )

        # 2. stops.pkl covering allowed stops + every refusal case
        stops = {
            # Normal positive OSM id with name + name:en
            1001: ({"name": "Union OSM", "name:en": "Union EN", "railway": "station"}, -79.3806, 43.6453),
            # Small negative OSM id (station mapped as area) without name:en -> MUST STAY, e=""
            -555: ({"name": "Area Station", "railway": "station"}, -79.3900, 43.6500),
            # Refusal 1: register wrote name + source tag on a real positive OSM id
            2002: ({"name": "Register Name", "source": "pk_register", "railway": "station"}, -79.4100, 43.6600),
            # Refusal 2: made-up synthetic id below -4 billion (even without source tag)
            -8_000_000_001: ({"name": "Synthetic Stop", "railway": "station"}, -79.4200, 43.6700),
            # Refusal 3: OSM stop without name
            3003: ({"railway": "station"}, -79.4300, 43.6800),
        }
        stops_path = self.noritetsu / "data" / "proc" / cc / "stops.pkl"
        stops_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stops_path, "wb") as f:
            pickle.dump(stops, f, protocol=4)

        # 3. Published stations.json (non-OSM keys, register names, junction, two stations on one stop)
        pub_stations = {
            "region": cc,
            "stations": {
                "c8501026": {"n": "Published Union", "e": "Published Union EN", "x": -79.3807, "y": 43.6454, "l": ["L1"]},
                "s_merge": {"n": "Union Platform B", "e": "Should Ignore", "x": -79.3805, "y": 43.6452, "l": ["L2"]},
                "s_area": {"n": "Area Published", "e": "Area Published EN", "x": -79.3901, "y": 43.6501, "l": ["L1"]},
                "s_reg_pos": {"n": "Register Name", "e": "Register EN", "x": -79.4100, "y": 43.6600, "l": ["L1"]},
                "s_synth": {"n": "Synthetic Stop", "e": "", "x": -79.4200, "y": 43.6700, "l": ["L1"]},
                "s_unnamed": {"n": "Published Fallback", "e": "Fallback EN", "x": -79.4300, "y": 43.6800, "l": ["L1"]},
                "s_missing": {"n": "Tariff Only", "e": "", "x": -79.5500, "y": 43.7500, "l": ["L1"]},
                "xBorder": {"n": "Border Junction", "e": "", "x": -79.3806, "y": 43.6453, "l": ["L1"], "j": 1},
            },
        }
        st_path = self.noritetsu / "dist" / "data" / cc / "stations.json"
        st_path.parent.mkdir(parents=True, exist_ok=True)
        st_path.write_text(json.dumps(pub_stations), encoding="utf-8")

        # 4. Published lines.json
        lines_doc = {
            "region": cc,
            "lines": [
                {"id": "L1", "kind": "rail", "name": "Register Line 1", "colour": "#112233", "operator": "Op"},
                {"id": "L2", "kind": "subway", "name": "Subway 2"},
            ],
        }
        (self.noritetsu / "dist" / "data" / cc / "lines.json").write_text(json.dumps(lines_doc), encoding="utf-8")

        # 5. regions.json with extra fields that must be stripped
        regions_doc = {
            "regions": {
                cc: {
                    "name": "Testland",
                    "bbox": [-80.0, 43.0, -79.0, 44.0],
                    "shared_lines": ["Secret Shared"],
                    "parts": [[[-79.6, 43.5], [-79.1, 43.5], [-79.1, 43.9], [-79.6, 43.9], [-79.6, 43.5]]],
                }
            }
        }
        (self.noritetsu / "dist" / "regions.json").write_text(json.dumps(regions_doc), encoding="utf-8")

        # 6. realgraph files
        self.realgraph.mkdir(parents=True, exist_ok=True)
        (self.realgraph / f"{cc}.rgr").write_bytes(b"TWRG-synthetic-bytes")
        (self.realgraph / "index.json").write_text(json.dumps({"regions": [cc]}), encoding="utf-8")

        # 7. Frozen outlines.json and registry.json for plan
        (self.frozen / "packs").mkdir(parents=True, exist_ok=True)
        (self.frozen / "game").mkdir(parents=True, exist_ok=True)
        (self.frozen / "manifest.json").write_text("{}", encoding="utf-8")
        # Delta-encoded ring at q=1000 around Toronto
        q = 1000
        ring = [-79500, 43600, 200, 0, 0, 150, -200, 0, 0, -150]
        (self.frozen / "packs" / "outlines.json").write_text(
            json.dumps({"q": q, "zones": {"xx-city": [ring]}}), encoding="utf-8"
        )
        (self.frozen / "game" / "registry.json").write_text(
            json.dumps({"cities": [{"id": "xx-city", "country": "XX", "box": [-79.5, 43.6, -79.3, 43.75]}]}),
            encoding="utf-8",
        )

    def test_hilbert_roundtrip(self) -> None:
        for z, x, y in ((0, 0, 0), (1, 1, 0), (6, 17, 23), (11, 572, 748), (12, 3229, 2033)):
            tid = ol.zxy_to_tile_id(z, x, y)
            self.assertEqual(ol.tile_id_to_zxy(tid), (z, x, y))

    def test_plan_rails_check_and_refusals(self) -> None:
        ol.main(["plan", "XX", "--out", str(self.out)])
        plan_doc = json.loads((self.out / "plan.json").read_text(encoding="utf-8"))
        self.assertGreater(plan_doc["hills"]["tiles_in_files"], 0)
        st_plan = plan_doc["railways"]["stations"]
        self.assertEqual(st_plan["packed_stations"], 2)
        self.assertEqual(st_plan["merged_same_stop"], 1)
        self.assertEqual(
            st_plan["left_out_by_reason"],
            {"junction": 1, "no_osm_stop_within_500m": 1, "refused_register": 2, "unnamed_osm_stop": 1},
        )

        ol.main(["rails", "XX", "--out", str(self.out)])
        ol.main(["check", "XX", "--out", str(self.out)])

        rails_nor = self.out / "rails" / "data.anita.garden" / "noritetsu"
        # Verify stations.json: only OSM ids 1001 and -555, OSM names/coords, merged lines, no published keys or j
        st_out = json.loads((rails_nor / "data" / "xx" / "stations.json").read_text(encoding="utf-8"))["stations"]
        self.assertEqual(set(st_out.keys()), {"1001", "-555"})
        self.assertEqual(st_out["1001"], {"n": "Union OSM", "e": "Union EN", "x": -79.3806, "y": 43.6453, "l": ["L1", "L2"]})
        self.assertEqual(st_out["-555"], {"n": "Area Station", "e": "", "x": -79.39, "y": 43.65, "l": ["L1"]})

        # Verify lines.json: id and kind only
        lines_out = json.loads((rails_nor / "data" / "xx" / "lines.json").read_text(encoding="utf-8"))["lines"]
        self.assertEqual(lines_out, [{"id": "L1", "kind": "rail"}, {"id": "L2", "kind": "subway"}])

        # Verify regions.json: parts only
        regs_out = json.loads((rails_nor / "regions.json").read_text(encoding="utf-8"))["regions"]
        self.assertEqual(set(regs_out["xx"].keys()), {"parts"})

        # Verify PMTiles: only track layer, only KEEP_TRACK_FIELDS, points-only tile dropped
        _h, meta, tiles = ol.iter_pmtiles(rails_nor / "data" / "xx.pmtiles")
        tiles_list = list(tiles)
        self.assertEqual(meta, {"vector_layers": [{"id": "track", "fields": {}}]})
        self.assertEqual(len(tiles_list), 1)
        layers = ol.mvt_layers(tiles_list[0][2])
        self.assertEqual(set(layers.keys()), {b"track"})
        feats = ol.mvt_features(layers[b"track"])
        self.assertEqual(len(feats), 2)
        self.assertEqual(set(feats[0][2].keys()), {b"k", b"r", b"n", b"x"})
        self.assertEqual(set(feats[1][2].keys()), {b"k", b"r"})

        # Verify comparison PNG was created and credits.json names OpenStreetMap and Natural Earth
        self.assertTrue((self.out / "xx_compare.png").exists())
        credits_doc = json.loads((self.out / "credits.json").read_text(encoding="utf-8"))
        self.assertEqual(credits_doc["railways"]["source"], "OpenStreetMap")
        self.assertEqual(credits_doc["outlines"]["source"], "Natural Earth")

    def test_two_runs_byte_equal(self) -> None:
        out1 = self.maps / "run1"
        out2 = self.maps / "run2"
        ol.main(["rails", "XX", "--out", str(out1)])
        ol.main(["rails", "XX", "--out", str(out2)])
        files1 = sorted(p.relative_to(out1) for p in (out1 / "rails").rglob("*") if p.is_file())
        files2 = sorted(p.relative_to(out2) for p in (out2 / "rails").rglob("*") if p.is_file())
        self.assertEqual(files1, files2)
        for rel in files1:
            self.assertEqual((out1 / rel).read_bytes(), (out2 / rel).read_bytes(), f"{rel} differs between runs")

    def test_missing_stops_pkl_refused(self) -> None:
        (self.noritetsu / "data" / "proc" / "xx" / "stops.pkl").unlink()
        with self.assertRaises(FileNotFoundError):
            ol.main(["rails", "XX", "--out", str(self.out)])

    def test_check_fails_when_shape_byte_changed(self) -> None:
        ol.main(["rails", "XX", "--out", str(self.out)])
        dst_pm = self.out / "rails" / "data.anita.garden" / "noritetsu" / "data" / "xx.pmtiles"
        h, _meta, tiles = ol.iter_pmtiles(dst_pm)
        tiles_list = list(tiles)
        tid, run_len, raw_tile = tiles_list[0]
        layer = ol.mvt_layers(raw_tile)[b"track"]
        feats = ol.mvt_features(layer)
        # Flip one byte in the first feature's geometry bytes
        gt, geom, props = feats[0]
        bad_geom = bytearray(geom)
        bad_geom[-1] ^= 0x01
        bad_layer = _build_mvt_layer(b"track", [(gt, bytes(bad_geom), props), feats[1]])
        ol.write_pmtiles(dst_pm, h, iter([(tid, run_len, bad_layer)]))
        with self.assertRaises(SystemExit) as cm:
            ol.main(["check", "XX", "--out", str(self.out)])
        self.assertNotEqual(cm.exception.code, 0)

    def test_check_fails_on_tampered_station(self) -> None:
        ol.main(["rails", "XX", "--out", str(self.out)])
        dst_st = self.out / "rails" / "data.anita.garden" / "noritetsu" / "data" / "xx" / "stations.json"
        doc = json.loads(dst_st.read_text(encoding="utf-8"))
        doc["stations"]["1001"]["n"] = "Sneaky Register Name"
        dst_st.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            ol.main(["check", "XX", "--out", str(self.out)])
        self.assertNotEqual(cm.exception.code, 0)

    def test_check_fails_when_station_removed(self) -> None:
        ol.main(["rails", "XX", "--out", str(self.out)])
        dst_st = self.out / "rails" / "data.anita.garden" / "noritetsu" / "data" / "xx" / "stations.json"
        doc = json.loads(dst_st.read_text(encoding="utf-8"))
        del doc["stations"]["-555"]
        dst_st.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            ol.main(["check", "XX", "--out", str(self.out)])
        self.assertNotEqual(cm.exception.code, 0)

    def test_check_fails_when_station_lines_changed(self) -> None:
        ol.main(["rails", "XX", "--out", str(self.out)])
        dst_st = self.out / "rails" / "data.anita.garden" / "noritetsu" / "data" / "xx" / "stations.json"
        doc = json.loads(dst_st.read_text(encoding="utf-8"))
        doc["stations"]["1001"]["l"] = ["L1"]  # dropped L2
        dst_st.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            ol.main(["check", "XX", "--out", str(self.out)])
        self.assertNotEqual(cm.exception.code, 0)

    def test_high_latitude_500m_east_match(self) -> None:
        lat = 67.0
        lon = 15.0095  # near east edge of cell 1500
        dlon_470m = 470.0 / (111_320.0 * math.cos(math.radians(lat)))
        stop_lon = lon + dlon_470m  # falls in cell 1502 (2 cells east)
        self.assertEqual(int(math.floor(stop_lon * 100.0)) - int(math.floor(lon * 100.0)), 2)

        stops = {
            9001: ({"name": "Arctic Station", "railway": "station"}, stop_lon, lat),
            9002: ({"name": "Arctic Register", "source": "reg", "railway": "station"}, stop_lon + 1.0, lat),
        }
        pub = {
            "o1": {"n": "Arctic Station", "e": "", "x": lon, "y": lat, "l": ["N1"]},
            "o2": {"n": "Arctic Register", "e": "", "x": lon + 1.0, "y": lat, "l": ["N1"]},
        }
        packed, stats = ol.pack_stations_from_stops(pub, stops)
        self.assertEqual(set(packed.keys()), {"9001"})
        self.assertEqual(packed["9001"]["n"], "Arctic Station")
        self.assertEqual(stats["left_out_by_reason"], {"refused_register": 1})

    def test_rails_clears_report_when_stopped_after_track(self) -> None:
        ol.main(["rails", "XX", "--out", str(self.out)])
        ol.main(["check", "XX", "--out", str(self.out)])
        rep_before = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep_before["check"]["ok"])
        self.assertIn("rails", rep_before)

        with mock.patch.object(ol, "pack_stations_from_stops", side_effect=RuntimeError("stopped after track")):
            with self.assertRaises(RuntimeError):
                ol.main(["rails", "XX", "--out", str(self.out)])

        rep_after = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertNotIn("rails", rep_after)
        self.assertNotIn("check", rep_after)


if __name__ == "__main__":
    unittest.main()
