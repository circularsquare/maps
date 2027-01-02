"""Desktop data retention, docs/code-map.md "Benches, deploy and tables"."""
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import r2_purge as purge  # noqa: E402


def manifest(name):
    item = dict(url="https://example.org/a.zip", size=1, sha256="a" * 64)
    return json.dumps(dict(downloads=[dict(version="0.6", dataVersion=name, files=[item])])).encode()


class Purge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.site = Path(tmp.name)
        (self.site / "index.html").write_text('<meta name="tw-data" content="https://example.org/trainworld/v0.5/">')
        self.local = self.site / "desktop.json"
        self.answer = 404
        for target, replacement in [("website", lambda: self.site), ("urllib.request.urlopen", self.fetch)]:
            p = patch("r2_purge." + target, replacement)
            p.start()
            self.addCleanup(p.stop)

    def fetch(self, req, timeout):
        if not req.full_url.endswith("/desktop.json"):
            return io.BytesIO(b"")
        if isinstance(self.answer, int):
            raise urllib.error.HTTPError(req.full_url, self.answer, "failed", {}, io.BytesIO())
        if isinstance(self.answer, Exception):
            raise self.answer
        response = io.BytesIO(self.answer)
        response.status = 200
        response.geturl = lambda: req.full_url
        return response

    def test_both_copies(self):
        self.assertEqual(purge.live_versions(), {"v0.5"})
        self.local.write_bytes(manifest("2026-01-01b"))
        self.answer = manifest("2026-01-02")
        self.assertEqual(purge.live_versions(), {"v0.5", "2026-01-01b", "2026-01-02"})
        self.answer = manifest("v0.6")
        self.assertIn("v0.6", purge.live_versions())
        (self.site / "index.html").unlink()
        with self.assertRaises(SystemExit):
            purge.live_versions()

    def test_refusals(self):
        for self.answer in [500, TimeoutError(), b"{", b'{"downloads":[]}', manifest("bad"),
                            manifest("https://example.org/2026-01-01/"), manifest("v0.6").replace(b"sha256", b"hash")]:
            with self.subTest(answer=self.answer), self.assertRaises(SystemExit):
                purge.live_versions()
        self.answer = 404
        self.local.write_bytes(b"null")
        with self.assertRaises(SystemExit):
            purge.live_versions()
