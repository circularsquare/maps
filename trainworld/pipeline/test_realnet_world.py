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
import realgraph  # noqa: E402
import realnet  # noqa: E402
import realroute  # noqa: E402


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


class LineGraphAgeTests(unittest.TestCase):
    def test_graph_older_than_the_extract_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = Path(tmp) / "us.rgr"
            source = Path(tmp) / "data" / "proc" / "us" / "ways.pkl"
            source.parent.mkdir(parents=True)
            graph.touch()
            os.utime(graph, (2000, 2000))

            def load():
                return realnet.line_graph("nyc", (0, 0), [{"nodes": [(0, 0)]}])

            with mock.patch.object(realnet, "REALGRAPH", tmp), mock.patch.object(realgraph, "NORI", Path(tmp)), \
                    mock.patch.object(realroute, "Graph", return_value="graph"):
                self.assertEqual(load(), "graph")  # no extract here
                source.touch()
                os.utime(source, (1000, 1000))
                self.assertEqual(load(), "graph")
                os.utime(source, (3000, 3000))
                with self.assertRaisesRegex(SystemExit, "ways.pkl is newer than .*us.rgr.*--lines-only us"):
                    load()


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
                    mock.patch("real_names.write", side_effect=lambda city, save, path: Path(path).write_text("{}")) as write_names:
                realnet.copy_shipped(["seo"])
            write_names.assert_called_once()
            shipped_header, shipped_track = _read_header(root / "data" / "packs" / "real" / "seo.save")
            self.assertEqual((shipped_header["city"], shipped_header["region"], shipped_track),
                             (expected["city"], expected["region"], b"TWT7payload"))

    def test_a_failed_copy_leaves_the_shipped_city_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, real = Path(tmp, "out"), Path(tmp, "data", "packs", "real")
            out.mkdir()
            real.mkdir(parents=True)
            for city, ends in (("seo", []), ("tor", ["old row"])):
                raw = realnet._game_bytes({"lineEnds": ends}, b"new", 3)
                (out / f"{city}_real.save").write_bytes(gzip.compress(raw))
                (real / f"{city}.save").write_bytes(b"old save")
                (real / f"{city}.names.json").write_bytes(b"old names")
            with mock.patch.object(realnet, "ROOT", tmp), mock.patch.object(realnet, "OUT", str(out)), \
                    mock.patch.object(realnet, "world_stamp", return_value={}), \
                    mock.patch.object(realnet, "line_ends", return_value=[]), \
                    mock.patch("real_names.write", side_effect=OSError) as write_names:
                with self.assertRaises(AssertionError):
                    realnet.copy_shipped(["seo", "tor"])
                write_names.assert_not_called()
                with self.assertRaises(OSError):
                    realnet.copy_shipped(["seo"])
                write_names.side_effect = None
                with mock.patch("real_regions.write", side_effect=ValueError), self.assertRaises(ValueError):
                    realnet.copy_shipped(["seo"])
            for city in ("seo", "tor"):
                self.assertEqual((real / f"{city}.save").read_bytes(), b"old save")
                self.assertEqual((real / f"{city}.names.json").read_bytes(), b"old names")


if __name__ == "__main__":
    unittest.main()
