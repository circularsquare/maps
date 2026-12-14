"""Region land depends on the sources and realm list, zone placement on the current registry."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import realms  # noqa: E402


class RealmLand(unittest.TestCase):
    def test_wrong_shape_recuts_land(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, cache = Path(tmp) / "source", Path(tmp) / "land.pkl"
            source.write_text("land")
            with mock.patch.multiple(realms, NE=source, LAND=cache), \
                    mock.patch.object(realms, "countries_ne", return_value={}) as read:
                realms.realm_land(b"[]", [], {}, set(), False)
                stamp = realms.kept.undump(cache)["stamp"]
                for bad in (["old"], {"land": {}}, {"stamp": stamp}, {"stamp": stamp, "land": []}):
                    with self.subTest(cache=bad):
                        realms.kept.dump(cache, bad)
                        read.reset_mock()
                        self.assertEqual(realms.realm_land(b"[]", [], {}, set(), False), {})
                        read.assert_called_once()

    def test_reuse_reassign_and_recut(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source, listing, cache = root / "source", root / "realms.json", root / "land.pkl"
        reg, out = root / "registry.json", root / "realms.geojson"
        source.write_text("land")
        listing.write_text('{"realms":[{"id":"west","units":{"FR":"*"}}]}')
        rows = '{"cities":[{"id":"a","country":"FR","center":[1,45]}]}'
        reg.write_text(rows)
        with mock.patch.multiple(realms, NE=source, LIST=listing, LAND=cache), \
                mock.patch.object(realms, "countries_ne", return_value={"FR": shapely.box(0, 44, 2, 46)}), \
                mock.patch.object(realms, "split_land", wraps=realms.split_land) as cut:
            realms.build(reg, out)
            first = out.read_bytes()
            reg.write_text(rows)
            realms.build(reg, out)
            cut.assert_called_once()
            self.assertEqual(out.read_bytes(), first)
            self.assertEqual(json.loads(reg.read_text())["cities"][0]["realm"], "west")
            listing.write_text(listing.read_text().replace("west", "east"))
            before = cache.read_bytes()
            realms.build(reg, out, dry=True)
            self.assertEqual(cache.read_bytes(), before)
            self.assertEqual(cut.call_count, 2)
            realms.build(reg, out)
            self.assertEqual(cut.call_count, 3)
            self.assertEqual(json.loads(reg.read_text())["cities"][0]["realm"], "east")
            source.write_text("changed")
            realms.build(reg, out)
            self.assertEqual(cut.call_count, 4)


if __name__ == "__main__":
    unittest.main()
