"""T-6182: register.py requires a build_city.CITIES config only for ids not yet registered."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import register  # noqa: E402
import zone_boxes  # noqa: E402


def _write_pack(packs: Path, cid: str, coords: list[list[float]]) -> None:
    (packs / f"{cid}.json").write_text("{}", encoding="utf-8")
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [coords]}}]}
    (packs / f"{cid}.boundary.geojson").write_text(json.dumps(fc), encoding="utf-8")


class RegisterConfigCheck(unittest.TestCase):
    def _setup_root(self, d: str, cities: list[dict]) -> tuple[Path, Path, Path]:
        root = Path(d)
        packs = root / "data" / "packs"
        packs.mkdir(parents=True)
        reg = root / "app" / "src" / "game" / "registry.json"
        reg.parent.mkdir(parents=True)
        reg.write_text(json.dumps({"cities": cities}, indent=2) + "\n", encoding="utf-8")
        return root, packs, reg

    def test_already_registered_without_config_refreshes_box(self):
        entry = {
            "id": "knd",
            "name": "Kandal",
            "kind": "zone",
            "origin": {"lon": 104.9, "lat": 11.5},
            "center": [104.9, 11.5],
            "zoom": 10.5,
            "utcOffset": 7,
            "market": -1,
            "place": 42,
            "box": [0.0, 0.0, 1.0, 1.0],
        }
        with tempfile.TemporaryDirectory() as d:
            root, packs, reg = self._setup_root(d, [dict(entry)])
            _write_pack(packs, "knd", [[104.8, 11.4], [105.1, 11.4], [105.1, 11.7], [104.8, 11.7], [104.8, 11.4]])
            with mock.patch.object(register, "ROOT", root), \
                    mock.patch.object(register, "REG", reg), \
                    mock.patch.object(register, "CITIES", {}), \
                    mock.patch.object(zone_boxes, "PACKS", packs):
                register._main(["knd"])
            got = json.loads(reg.read_text(encoding="utf-8"))
            self.assertEqual(len(got["cities"]), 1)
            expected = dict(entry, box=[104.8, 11.4, 105.1, 11.7])
            self.assertEqual(got["cities"][0], expected)

    def test_unregistered_without_config_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            root, packs, reg = self._setup_root(d, [])
            _write_pack(packs, "ghost", [[10.0, 20.0], [10.1, 20.0], [10.1, 20.1], [10.0, 20.0]])
            with mock.patch.object(register, "ROOT", root), \
                    mock.patch.object(register, "REG", reg), \
                    mock.patch.object(register, "CITIES", {}), \
                    mock.patch.object(zone_boxes, "PACKS", packs):
                with self.assertRaises(SystemExit) as cm:
                    register._main(["ghost"])
            self.assertEqual(str(cm.exception), "ghost: not in build_city.CITIES")
            self.assertEqual(json.loads(reg.read_text(encoding="utf-8")), {"cities": []})

    def test_already_registered_without_pack_still_refuses(self):
        entry = {"id": "knd", "name": "Kandal", "box": [0.0, 0.0, 1.0, 1.0]}
        with tempfile.TemporaryDirectory() as d:
            root, packs, reg = self._setup_root(d, [entry])
            with mock.patch.object(register, "ROOT", root), \
                    mock.patch.object(register, "REG", reg), \
                    mock.patch.object(register, "CITIES", {}), \
                    mock.patch.object(zone_boxes, "PACKS", packs):
                with self.assertRaises(SystemExit) as cm:
                    register._main(["knd"])
            self.assertEqual(str(cm.exception), "knd: pack or boundary not built")


if __name__ == "__main__":
    unittest.main()
