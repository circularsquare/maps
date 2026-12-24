"""T-7711: a download that is not the file asked for never reaches the cache, where every later build would read it."""
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PIPE = Path(__file__).resolve().parent
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

import build_city  # noqa: E402
import netget  # noqa: E402
import tier0  # noqa: E402

OUTAGE = "https://example.test/unavailable.html?from=GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_R8_C17.zip"
PAGE = b"<html>temporarily unavailable</html>"


def a_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("tile.tif", b"pixels")
    return buf.getvalue()


class GhslTile(unittest.TestCase):
    def tile(self, d, status, content, url=None):
        def answer(asked, **kw):
            return SimpleNamespace(status_code=status, content=content, url=url or asked)
        with mock.patch.object(tier0, "raw", lambda *p: os.path.join(d, *p)), \
                mock.patch.object(netget, "request", side_effect=answer):
            return tier0._tile_path("pop", 2020, 8, 17)

    def test_an_outage_page_stops_the_build_and_leaves_nothing(self):
        for status in (200, 404):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as d:
                with self.assertRaisesRegex(SystemExit, r"^https://jeodpp\S+R8_C17\.zip: .*may be down"):
                    self.tile(d, status, PAGE, OUTAGE)
                self.assertEqual(os.listdir(os.path.join(d, "ghsl")), [])

    def test_a_real_tile_is_kept_and_a_plain_404_is_open_ocean(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.tile(d, 200, a_zip())
            self.assertTrue(zipfile.is_zipfile(path))
            self.assertEqual(os.listdir(os.path.dirname(path)), [os.path.basename(path)])
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self.tile(d, 404, PAGE))
            self.assertEqual([Path(f).suffix for f in os.listdir(os.path.join(d, "ghsl"))], [".none"])


class Fetch(unittest.TestCase):
    def test_build_city_fetch_refuses_a_page_in_place_of_a_zip(self):
        resp = mock.MagicMock()
        resp.__enter__.return_value.iter_content.return_value = [PAGE]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(build_city, "RAW", d), \
                mock.patch.object(netget, "request", return_value=resp):
            with self.assertRaisesRegex(SystemExit, "may be down"):
                build_city.fetch("https://example.test/a.zip")
            self.assertEqual(os.listdir(d), [])


if __name__ == "__main__":
    unittest.main()
