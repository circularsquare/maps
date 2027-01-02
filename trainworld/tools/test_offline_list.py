"""Tests for the release offline download list builder (T-8772).

Covers offline_list.py and deploy.py#publish_offline_list listed under
docs/code-map.md "### Benches, deploy and tables".
Runs completely offline on synthetic staged releases in a temp folder.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deploy  # noqa: E402
import offline_list as ol  # noqa: E402
import testroot  # noqa: E402


def _square_geojson(w: float, s: float, e: float, n: float) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
                },
            }
        ],
    }


def _gz_bytes(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
        gz.write(data)
    return buf.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_zone_files(packs: Path, stage_bin: Path, stage_gz: Path, z: str, box: list[float]) -> None:
    (packs / f"{z}.json").write_text(json.dumps({"id": z, "raw": True}), encoding="utf-8")
    staged_header = json.dumps({"id": z, "bin_gz": {"size": 16, "parts": [[0, 0, 10]]}}, separators=(",", ":")).encode("utf-8")
    (stage_bin / f"{z}.json").write_bytes(staged_header)
    (stage_gz / f"{z}.json").write_bytes(_gz_bytes(staged_header))
    (stage_bin / f"{z}.bin").write_bytes(f"packed-bin-{z}".encode("utf-8"))

    boundary_bytes = json.dumps(_square_geojson(*box), separators=(",", ":")).encode("utf-8")
    places_bytes = json.dumps({"zone": z, "places": [f"Place {z}"]}, separators=(",", ":")).encode("utf-8")
    market_bytes = json.dumps({"zone": z, "pairs": [[0, 1, 100]]}, separators=(",", ":")).encode("utf-8")
    for ext, raw in (
        (".boundary.geojson", boundary_bytes),
        (".places.json", places_bytes),
        (".market.json", market_bytes),
    ):
        (packs / f"{z}{ext}").write_bytes(raw)
        (stage_gz / f"{z}{ext}").write_bytes(_gz_bytes(raw))


class OfflineListTests(unittest.TestCase):
    def setUp(self):
        self.tw = testroot.make(self)
        self.release = self.tw / "fixture"
        self.packs = self.release / "packs"
        self.stage_bin = self.release / "stage" / "bin"
        self.stage_gz = self.release / "stage" / "gz"
        self.terrain = self.packs / "terrain-world"
        self.realgraph = self.packs / "realgraph"
        for d in (self.packs, self.stage_bin, self.stage_gz, self.terrain, self.realgraph):
            d.mkdir(parents=True, exist_ok=True)

        # At equator, 1 deg = 111,320 m -> 1 km = 1 / 111.32 deg.
        # za: [0.00, 0.00, 0.01, 0.01] (~1.1 km square).
        # zb starts 4 km east of za (<= 4.5 km -> next / whole).
        # zc starts 20 km east of za (> 4.5 km, <= 30 km -> near / 3 files).
        # zd starts 40 km east of za (> 30 km, <= 80 km -> outlines / .boundary.geojson only).
        # ze starts 90 km east of za (> 80 km -> none).
        km = 1.0 / 111.32
        self.zones_spec = [
            ("za", "AA", [0.0, 0.0, 0.01, 0.01]),
            ("zb", "AA", [0.01 + 4 * km, 0.0, 0.02 + 4 * km, 0.01]),
            ("zc", "BB", [0.01 + 20 * km, 0.0, 0.02 + 20 * km, 0.01]),
            ("zd", "BB", [0.01 + 40 * km, 0.0, 0.02 + 40 * km, 0.01]),
            ("ze", "BB", [0.01 + 90 * km, 0.0, 0.02 + 90 * km, 0.01]),
        ]
        self.registry = self.release / "registry.json"
        self.registry.write_text(
            json.dumps({"cities": [{"id": z, "country": cc, "box": b} for z, cc, b in self.zones_spec]}),
            encoding="utf-8",
        )

        for z, _cc, b in self.zones_spec:
            _write_zone_files(self.packs, self.stage_bin, self.stage_gz, z, b)

        # Terrain blocks: 0_0, 0_-1, -1_0 are within 40 km of za; 5_5 is far outside 40 km of all zones.
        (self.terrain / "0_0.terrain").write_bytes(b"terrain-0-0")
        (self.terrain / "0_-1.terrain").write_bytes(b"terrain-0--1")
        (self.terrain / "-1_0.terrain").write_bytes(b"terrain--1-0")
        (self.terrain / "5_5.terrain").write_bytes(b"terrain-far")

        # Snapping file for AA only (BB has none).
        (self.realgraph / "aa.rgr").write_bytes(b"rgr-aa-bytes")

    def _build(self, **kwargs):
        return ol.build_manifest(
            data_version="2027-01-02",
            packs=self.packs,
            stage_bin=self.stage_bin,
            stage_gz=self.stage_gz,
            registry=self.registry,
            quiet=kwargs.pop("quiet", True),
            **kwargs,
        )

    def test_reaches_and_deploy_constants_read_from_sources(self):
        reaches = ol.read_reaches()
        self.assertEqual(reaches, ol.Reaches(next_m=4500, near_m=30000, outline_m=80000, ground_m=40000, m_per_deg=111320))
        manifest, _ = self._build()
        self.assertEqual(manifest["terrainPrefix"], deploy.TERRAIN_PREFIX)
        self.assertEqual(
            manifest["reaches"],
            {"nextM": 4500, "nearM": 30000, "outlineM": 80000, "groundM": 40000},
        )

    def test_neighbours_outlines_ground_and_staged_header_checksums(self):
        manifest, missing_layers = self._build()
        self.assertEqual(missing_layers, ["map", "hills", "satellite", "railways"])

        za = manifest["zones"]["za"]
        self.assertEqual(za["next"], ["zb"])
        self.assertEqual(za["near"], ["zc"])
        self.assertEqual(za["outlines"], ["zd"])
        self.assertNotIn("ze", za["next"])
        self.assertNotIn("ze", za["near"])
        self.assertNotIn("ze", za["outlines"])

        needed = set(ol.place_files(manifest, "za"))
        base = "data.anita.garden/trainworld/2027-01-02"
        # zb (4 km): all 5 files
        for ext in ol.OWN_EXTS:
            self.assertIn(f"{base}/zb{ext}", needed)
        # zc (20 km): only the 3 near files, not .bin or .json
        for ext in ol.NEAR_EXTS:
            self.assertIn(f"{base}/zc{ext}", needed)
        self.assertNotIn(f"{base}/zc.bin", needed)
        self.assertNotIn(f"{base}/zc.json", needed)
        # zd (40 km): brings its outline (.boundary.geojson) and nothing else
        self.assertIn(f"{base}/zd.boundary.geojson", needed)
        for ext in (".bin", ".json", ".market.json", ".places.json"):
            self.assertNotIn(f"{base}/zd{ext}", needed)
        # ze (90 km): brings nothing
        for ext in ol.OWN_EXTS:
            self.assertNotIn(f"{base}/ze{ext}", needed)

        # Ground blocks within 40 km included; far block 5_5 excluded.
        tbase = f"data.anita.garden/trainworld/{deploy.TERRAIN_PREFIX}"
        self.assertIn(f"{tbase}/0_0.terrain", za["ground"])
        self.assertIn(f"{tbase}/0_-1.terrain", za["ground"])
        self.assertIn(f"{tbase}/-1_0.terrain", za["ground"])
        self.assertNotIn(f"{tbase}/5_5.terrain", manifest["files"])

        # Country snapping file for AA included, BB has none.
        self.assertEqual(manifest["countries"], {"AA": [f"{base}/realgraph/aa.rgr"]})
        self.assertIn(f"{base}/realgraph/aa.rgr", needed)

        # za.json hashes stage/bin/za.json (unpacked with bin_gz), NOT raw packs/za.json,
        # and fetch size comes from stage/gz/za.json.
        za_json_entry = manifest["files"][f"{base}/za.json"]
        staged_json = (self.stage_bin / "za.json").read_bytes()
        gz_json = (self.stage_gz / "za.json").read_bytes()
        self.assertEqual(za_json_entry["sha256"], _sha(staged_json))
        self.assertNotEqual(za_json_entry["sha256"], _sha((self.packs / "za.json").read_bytes()))
        self.assertEqual(za_json_entry["disk"], len(staged_json))
        self.assertEqual(za_json_entry["fetch"], len(gz_json))
        self.assertTrue(za_json_entry["gzip"])

        # za.bin is sent as-is (no gzip flag); fetch == disk == staged bin size.
        za_bin_entry = manifest["files"][f"{base}/za.bin"]
        staged_bin = (self.stage_bin / "za.bin").read_bytes()
        self.assertEqual(za_bin_entry["sha256"], _sha(staged_bin))
        self.assertEqual(za_bin_entry["disk"], len(staged_bin))
        self.assertEqual(za_bin_entry["fetch"], len(staged_bin))
        self.assertNotIn("gzip", za_bin_entry)

    def test_high_latitude_uses_highest_lat_of_box(self):
        # Tall northern zone spanning 64.9 to 71.2 N (like registry.json:99749).
        # At midpoint 68.05 N: 30 km = 0.721 deg lon, 40 km = 0.962 deg lon.
        # At top 71.2 N:      30 km = 0.836 deg lon, 40 km = 1.115 deg lon.
        north_dir = self.tw / "north"
        packs = north_dir / "packs"
        sbin = north_dir / "stage" / "bin"
        sgz = north_dir / "stage" / "gz"
        terrain = packs / "terrain-world"
        for d in (packs, sbin, sgz, terrain):
            d.mkdir(parents=True)

        # zn_a east edge is 20.02; zn_b starts at 20.02 + 0.78 = 20.80 (inside 30 km at 71.2 N,
        # outside 30 km at midpoint 68.05 N). Terrain block 71_21 starts at lon 21.00
        # (20.02 + 1.115 = 21.135 reaches it at 71.2 N; 20.02 + 0.962 = 20.982 misses it at midpoint).
        spec = [
            ("zn_a", "NO", [20.0, 64.9, 20.02, 71.2]),
            ("zn_b", "NO", [20.80, 71.0, 20.90, 71.2]),
        ]
        reg = north_dir / "registry.json"
        reg.write_text(json.dumps({"cities": [{"id": z, "country": cc, "box": b} for z, cc, b in spec]}), encoding="utf-8")
        for z, _, b in spec:
            _write_zone_files(packs, sbin, sgz, z, b)
        (terrain / "71_21.terrain").write_bytes(b"arctic-block")

        manifest, _ = ol.build_manifest(
            data_version="2027-01-02",
            packs=packs,
            stage_bin=sbin,
            stage_gz=sgz,
            registry=reg,
            quiet=True,
        )
        self.assertIn("zn_b", manifest["zones"]["zn_a"]["near"])
        tbase = f"data.anita.garden/trainworld/{deploy.TERRAIN_PREFIX}"
        self.assertIn(f"{tbase}/71_21.terrain", manifest["zones"]["zn_a"]["ground"])

    def test_one_byte_change_changes_sha256(self):
        m1, _ = self._build()
        base = "data.anita.garden/trainworld/2027-01-02"
        before = m1["files"][f"{base}/za.places.json"]["sha256"]

        p = self.packs / "za.places.json"
        raw = bytearray(p.read_bytes())
        raw[-2] = ord("X") if raw[-2] != ord("X") else ord("Y")
        p.write_bytes(bytes(raw))
        (self.stage_gz / "za.places.json").write_bytes(_gz_bytes(bytes(raw)))

        m2, _ = self._build()
        after = m2["files"][f"{base}/za.places.json"]["sha256"]
        self.assertNotEqual(before, after)
        self.assertEqual(after, _sha(bytes(raw)))

    def test_packed_but_not_uploaded_layer_is_left_out_and_named(self):
        layers_dir = self.release / "layers-local"
        layers_dir.mkdir()
        # Valid map table, but missing the "uploaded" storage marker -> must be left out and named.
        local_map = {
            "date": "2027-01-02",
            "files": {z: {"size": 1000, "sha256": _sha(f"map-{z}".encode())} for z, _, _ in self.zones_spec},
        }
        (layers_dir / "map.json").write_text(json.dumps(local_map), encoding="utf-8")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            manifest, left_out = self._build(layers_dir=layers_dir, quiet=False)
        self.assertIn("map", left_out)
        self.assertNotIn("map", manifest["layers"])
        self.assertNotIn("tiles/map/za.sqlite", manifest["files"])
        self.assertIn("packed but not uploaded", buf.getvalue())
        self.assertIn("map", buf.getvalue())

    def test_missing_layer_is_named_and_missing_zone_in_layer_stops_it(self):
        layers_dir = self.release / "layers"
        layers_dir.mkdir()
        # Uploaded map and satellite layers; hills and railways missing.
        map_table = {
            "date": "2027-01-02",
            "uploaded": "offline/map/2027-01-02",
            "files": {z: {"size": 1000 + i, "sha256": _sha(f"map-{z}".encode())} for i, (z, _, _) in enumerate(self.zones_spec)},
        }
        sat_table = {
            "date": "2027-01-02",
            "uploaded": "offline/satellite/2027-01-02",
            "files": {z: {"size": 5000 + i, "sha256": _sha(f"sat-{z}".encode())} for i, (z, _, _) in enumerate(self.zones_spec)},
        }
        (layers_dir / "map.json").write_text(json.dumps(map_table), encoding="utf-8")
        (layers_dir / "satellite.json").write_text(json.dumps(sat_table), encoding="utf-8")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            manifest, missing = self._build(layers_dir=layers_dir, quiet=False)
        self.assertEqual(missing, ["hills", "railways"])
        self.assertIn("hills", buf.getvalue())
        self.assertIn("railways", buf.getvalue())
        self.assertIn("map", manifest["layers"])
        self.assertIn("satellite", manifest["layers"])
        self.assertNotIn("hills", manifest["layers"])

        # Satellite excluded by default, included when satellite=True.
        no_sat = ol.place_files(manifest, "za", satellite=False)
        with_sat = ol.place_files(manifest, "za", satellite=True)
        self.assertIn("tiles/map/za.sqlite", no_sat)
        self.assertNotIn("tiles/satellite/za.sqlite", no_sat)
        self.assertIn("tiles/satellite/za.sqlite", with_sat)

        # Uploaded railways layer for AA lands under countries["AA"].
        rail_sha = _sha(b"track-aa-pmtiles")
        rail_table = {
            "date": "2027-01-02",
            "uploaded": "noritetsu/2027-01-02",
            "countries": {
                "AA": [
                    {
                        "url": "https://data.anita.garden/noritetsu/data/aa/track.pmtiles",
                        "size": 12345,
                        "sha256": rail_sha,
                    }
                ]
            },
        }
        (layers_dir / "railways.json").write_text(json.dumps(rail_table), encoding="utf-8")
        m_rail, missing_rail = self._build(layers_dir=layers_dir)
        self.assertEqual(missing_rail, ["hills"])
        self.assertIn("data.anita.garden/noritetsu/data/aa/track.pmtiles", m_rail["countries"]["AA"])
        self.assertIn("data.anita.garden/noritetsu/data/aa/track.pmtiles", ol.place_files(m_rail, "za"))

        # Incomplete uploaded hills layer missing zd -> must fail naming hills and zd.
        bad_hills = {
            "date": "2027-01-02",
            "uploaded": "offline/hills/2027-01-02",
            "files": {z: {"size": 2000, "sha256": _sha(f"hills-{z}".encode())} for z, _, _ in self.zones_spec if z != "zd"},
        }
        (layers_dir / "hills.json").write_text(json.dumps(bad_hills), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self._build(layers_dir=layers_dir)
        self.assertIn("hills", str(ctx.exception))
        self.assertIn("zd", str(ctx.exception))

    def test_layer_world_file_counted_once_across_places(self):
        layers_no_world = self.release / "layers-no-world"
        layers_with_world = self.release / "layers-with-world"
        layers_no_world.mkdir()
        layers_with_world.mkdir()

        base_map = {
            "date": "2027-01-30",
            "uploaded": "offline/map/2027-02-01",
            "files": {z: {"disk": 1000, "fetch": 1000, "sha256": _sha(f"map-{z}".encode())} for z, _, _ in self.zones_spec},
        }
        base_sat = {
            "date": "2027-01-30",
            "uploaded": "offline/satellite/2027-02-01",
            "files": {z: {"disk": 5000, "fetch": 5000, "sha256": _sha(f"sat-{z}".encode())} for z, _, _ in self.zones_spec},
        }
        (layers_no_world / "map.json").write_text(json.dumps(base_map), encoding="utf-8")
        (layers_no_world / "satellite.json").write_text(json.dumps(base_sat), encoding="utf-8")

        map_with_world = {**base_map, "world": {"disk": 20000, "fetch": 20000, "sha256": _sha(b"map-world")}}
        sat_with_world = {**base_sat, "world": {"disk": 50000, "fetch": 50000, "sha256": _sha(b"sat-world")}}
        (layers_with_world / "map.json").write_text(json.dumps(map_with_world), encoding="utf-8")
        (layers_with_world / "satellite.json").write_text(json.dumps(sat_with_world), encoding="utf-8")

        buf_no_world = io.StringIO()
        with contextlib.redirect_stdout(buf_no_world):
            m_no, _ = self._build(layers_dir=layers_no_world, quiet=False)
        self.assertIn("layer 'map' has no world file", buf_no_world.getvalue())
        self.assertIn("layer 'satellite' has no world file", buf_no_world.getvalue())

        m_yes, _ = self._build(layers_dir=layers_with_world)

        # Addresses use `uploaded` (2027-02-01), NOT `date` (2027-01-30).
        self.assertNotIn("world", m_no["layers"]["map"])
        self.assertEqual(m_yes["layers"]["map"]["world"], "tiles/map/world.sqlite")
        self.assertEqual(
            m_yes["files"]["tiles/map/za.sqlite"]["url"],
            f"{deploy.PUBLIC}/offline/map/2027-02-01/za.sqlite",
        )
        self.assertEqual(
            m_yes["files"]["tiles/map/world.sqlite"]["url"],
            f"{deploy.PUBLIC}/offline/map/2027-02-01/world.sqlite",
        )
        self.assertEqual(m_yes["layers"]["satellite"]["world"], "tiles/satellite/world.sqlite")

        # Two places share the map world file and it counts once (20,000 B, not 40,000 B).
        two_files = ol.place_files(m_yes, ["za", "ze"], satellite=False)
        self.assertEqual(two_files.count("tiles/map/world.sqlite"), 1)
        self.assertNotIn("tiles/satellite/world.sqlite", two_files)
        t_no = ol.place_totals(m_no, ["za", "ze"], satellite=False)
        t_yes = ol.place_totals(m_yes, ["za", "ze"], satellite=False)
        self.assertEqual(t_yes["files"] - t_no["files"], 1)
        self.assertEqual(t_yes["disk"] - t_no["disk"], 20000)
        self.assertEqual(t_yes["fetch"] - t_no["fetch"], 20000)

        # With satellite=True, satellite world file is also added once (50,000 B).
        t_sat_no = ol.place_totals(m_no, ["za", "ze"], satellite=True)
        t_sat_yes = ol.place_totals(m_yes, ["za", "ze"], satellite=True)
        self.assertEqual(t_sat_yes["files"] - t_sat_no["files"], 2)
        self.assertEqual(t_sat_yes["disk"] - t_sat_no["disk"], 70000)

    def test_raw_header_without_bin_gz_is_refused(self):
        (self.stage_bin / "za.json").write_text(json.dumps({"id": "za", "raw": True}), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self._build()
        self.assertIn("bin_gz", str(ctx.exception))

    def test_two_runs_produce_identical_files(self):
        out1 = self.release / "run1" / "list.json"
        gz1 = self.release / "run1" / "list.json.gz"
        out2 = self.release / "run2" / "list.json"
        gz2 = self.release / "run2" / "list.json.gz"

        m1, _ = self._build()
        ol.write_manifest(m1, out1, gzip_dest=gz1)
        m2, _ = self._build()
        ol.write_manifest(m2, out2, gzip_dest=gz2)

        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        self.assertEqual(gz1.read_bytes(), gz2.read_bytes())

    def test_cli_build_and_totals(self):
        dest = self.release / "cli" / "list.json"
        gz_dest = self.release / "cli" / "list.json.gz"
        rc = ol.main([
            "build",
            "--version", "2027-01-02",
            "--packs", str(self.packs),
            "--stage-bin", str(self.stage_bin),
            "--stage-gz", str(self.stage_gz),
            "--registry", str(self.registry),
            "--dest", str(dest),
            "--gzip-dest", str(gz_dest),
            "--quiet",
        ])
        self.assertEqual(rc, 0)
        self.assertTrue(dest.is_file())
        self.assertTrue(gz_dest.is_file())

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc2 = ol.main(["totals", str(gz_dest), "za", "AA"])
        self.assertEqual(rc2, 0)
        self.assertIn("za", buf.getvalue())
        self.assertIn("AA", buf.getvalue())

    def test_deploy_dry_run_uploads_nothing_and_omits_immutable(self):
        fake_stage = self.release / "deploy-stage"
        fake_app = self.release / "app-dry"
        (fake_app / "src" / "game").mkdir(parents=True)
        (fake_app / "src" / "game" / "registry.json").write_bytes(self.registry.read_bytes())
        with mock.patch.object(deploy, "STAGE", str(fake_stage)), \
             mock.patch.object(deploy.subprocess, "call") as sub_call:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = deploy.publish_offline_list(
                    str(self.release),
                    {"app": str(fake_app), "frozen": None},
                    "2027-01-02",
                    str(self.stage_bin),
                    str(self.stage_gz),
                    dry=True,
                    layers_dir=self.release / "no-layers",
                )
            self.assertEqual(rc, 0)
            sub_call.assert_not_called()
            printed = buf.getvalue()
            self.assertIn(f"{deploy.REMOTE}/offline/2027-01-02.json", printed)
            self.assertIn("Content-Encoding: gzip", printed)
            self.assertNotIn("immutable", printed)
            self.assertFalse(fake_stage.exists())

    def test_deploy_real_call_uses_temp_dir_and_mutable_rclone(self):
        fake_stage = self.release / "deploy-stage-real"
        fake_app = self.release / "app"
        (fake_app / "src" / "game").mkdir(parents=True)
        (fake_app / "src" / "game" / "registry.json").write_bytes(self.registry.read_bytes())

        captured = []
        gz_existed_during_run = []

        def fake_run(cmd, dry):
            captured.append((cmd, dry))
            gz_path = Path(cmd[cmd.index("copyto") + 1])
            gz_existed_during_run.append(gz_path.is_file())
            return 0

        with mock.patch.object(deploy, "STAGE", str(fake_stage)), \
             mock.patch.object(deploy, "run", side_effect=fake_run):
            rc = deploy.publish_offline_list(
                str(self.release),
                {"app": str(fake_app), "frozen": None},
                "2027-01-02",
                str(self.stage_bin),
                str(self.stage_gz),
                dry=False,
                layers_dir=self.release / "no-layers",
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(captured), 1)
        cmd, dry = captured[0]
        self.assertFalse(dry)
        self.assertEqual(gz_existed_during_run, [True])
        # Temp folder is removed after publish_offline_list returns, and STAGE is untouched.
        gz_path = Path(cmd[cmd.index("copyto") + 1])
        self.assertFalse(gz_path.exists())
        self.assertFalse(fake_stage.exists())
        self.assertIn(f"{deploy.REMOTE}/offline/2027-01-02.json", cmd)
        self.assertIn("Content-Encoding: gzip", cmd)
        self.assertFalse(any("immutable" in part for part in cmd))

    def test_deploy_main_dry_run_uploads_nothing_and_calls_offline_list(self):
        fake_stage = self.release / "deploy-main-stage"
        fake_app = self.release / "app-main-dry"
        (fake_app / "src" / "game").mkdir(parents=True)
        (fake_app / "src" / "game" / "registry.json").write_bytes(self.registry.read_bytes())
        fake_info = {
            "commit": "abc1234",
            "repo": str(self.release),
            "app": str(fake_app),
            "zones": 5,
            "site": [("index.html", 100)],
            "data": [("za.json", 100)],
            "frozen": None,
        }
        argv = ["deploy.py", "--dry-run", "--version", "2027-01-02", "--dist", str(self.release)]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(deploy, "STAGE", str(fake_stage)), \
             mock.patch.object(deploy, "OFFLINE_LAYERS", str(self.release / "no-layers")), \
             mock.patch.object(deploy, "preflight", return_value=([], [], fake_info)), \
             mock.patch.object(deploy, "remote_versions", return_value=[]), \
             mock.patch.object(deploy, "r2_terrain_count", return_value=4), \
             mock.patch.object(deploy, "copy_site"), \
             mock.patch.object(deploy, "write_redirects"), \
             mock.patch.object(deploy, "record_release"), \
             mock.patch.object(deploy.shutil, "which", return_value="rclone"), \
             mock.patch.object(deploy.subprocess, "call") as sub_call:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                deploy.main()
        sub_call.assert_not_called()
        printed = buf.getvalue()
        offline_lines = [line for line in printed.splitlines() if f"{deploy.REMOTE}/offline/2027-01-02.json" in line]
        self.assertEqual(len(offline_lines), 1)
        self.assertIn("Content-Encoding: gzip", offline_lines[0])
        self.assertNotIn("immutable", offline_lines[0])


if __name__ == "__main__":
    unittest.main()
