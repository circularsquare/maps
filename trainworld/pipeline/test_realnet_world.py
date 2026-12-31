"""Save headers from realnet.py carry both `LEGACY_SAVE_CITY` and `registry.world` (`isThisWorld`)."""
import gzip
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realnet  # noqa: E402


def _read_header(path):
    raw = gzip.decompress(Path(path).read_bytes())
    assert raw[:4] == b"TWG1"
    n = struct.unpack("<I", raw[4:8])[0]
    return json.loads(raw[8:8 + n]), raw[8 + n:]


class RouteKindTests(unittest.TestCase):
    """docs/architecture.md "Real networks"."""

    def route(self, city, **tags):
        src = realnet.auto_city(city, "cn")["sources"][0]
        src["pack"] = city
        elements = [dict(type="node", id=i, lon=i / 100, lat=0) for i in (1, 2)]
        elements.append(dict(type="relation", id=3, tags=dict(type="route", route="monorail", **tags),
                             members=[dict(type="node", ref=i, role="stop") for i in (1, 2)]))
        with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps({"elements": elements}))), \
                mock.patch.object(realnet, "origin", return_value=(0, 0)):
            trips = realnet.load_osm(src, lambda lon, lat: True)[1]
        return src["route_kind"]["r3"], src["train_m"]["r3"], trips

    def test_stated_kind_keeps_route_service(self):
        _, length, trips = self.route("xx", ref="X")
        self.assertEqual(self.route("sha", name="Shanghai Maglev Line"), ("maglev", length, trips))
        self.assertEqual(self.route("chs", ref="Maglev"), ("maglev", length, trips))

    def test_missing_route_stops_build(self):
        with self.assertRaisesRegex(SystemExit, "Shanghai Maglev Line"):
            self.route("sha", ref="X")


class WorldStampTests(unittest.TestCase):
    def test_reads_legacy_city_and_world_not_first_city(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app" / "src" / "workers").mkdir(parents=True)
            (root / "app" / "src" / "game").mkdir(parents=True)
            (root / "app" / "src" / "workers" / "saveFile.ts").write_text(
                'export const LEGACY_SAVE_CITY = "old";\n', encoding="utf-8"
            )
            (root / "app" / "src" / "game" / "registry.json").write_text(
                json.dumps({"world": "testworld", "cities": [{"id": "tor"}]}), encoding="utf-8"
            )
            self.assertEqual(realnet.world_stamp(root), {"city": "old", "region": "testworld"})

    def test_repo_stamp_matches_registry_and_savefile(self):
        stamp = realnet.world_stamp()
        self.assertEqual(set(stamp), {"city", "region"})
        self.assertEqual(stamp["city"], "nyc")
        reg = json.loads(Path(realnet.ROOT, "app", "src", "game", "registry.json").read_text(encoding="utf-8"))
        self.assertEqual(stamp["region"], reg["world"])

    def test_gamesave_and_ship_stamp_both_fields(self):
        expected = realnet.world_stamp()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "seo_real.twt2").write_bytes(b"TWT7payload")
            (out / "seo_real_track.json").write_text(json.dumps({"level": 3}), encoding="utf-8")
            cfg = {"save_header": {"city": "bad", "region": "wrong", "mode": "sandbox"}}
            with mock.patch.object(realnet, "OUT", str(out)), \
                    mock.patch.object(realnet, "WORK", str(out)), \
                    mock.patch.object(realnet, "CITIES", {"seo": cfg}), \
                    mock.patch.object(sys, "argv", ["realnet.py", "gamesave", "seo"]):
                realnet.cmd_gamesave()
            built = out / "seo_real.save"
            header, track = _read_header(built)
            self.assertEqual((header["city"], header["region"], header["mode"], track),
                             (expected["city"], expected["region"], "sandbox", b"TWT7payload"))

            # Rewrite the built save with a stale first-city header and verify ship restores both fields.
            header["city"] = "tor"
            header.pop("region")
            hj = json.dumps(header).encode()
            built.write_bytes(gzip.compress(b"TWG1" + struct.pack("<I", len(hj)) + hj + track, mtime=0))

            root = Path(tmp) / "root"
            with mock.patch.object(realnet, "ROOT", str(root)), \
                    mock.patch.object(realnet, "OUT", str(out)), \
                    mock.patch.object(realnet, "WORK", str(out)), \
                    mock.patch.object(realnet, "world_stamp", return_value=expected), \
                    mock.patch.object(realnet, "line_ends", return_value=[]), \
                    mock.patch("real_names.write") as write_names, \
                    mock.patch.object(sys, "argv", ["realnet.py", "ship", "seo"]):
                realnet.cmd_ship()
            write_names.assert_called_once()
            shipped_header, shipped_track = _read_header(root / "data" / "packs" / "real" / "seo.save")
            self.assertEqual((shipped_header["city"], shipped_header["region"], shipped_track),
                             (expected["city"], expected["region"], b"TWT7payload"))


if __name__ == "__main__":
    unittest.main()
