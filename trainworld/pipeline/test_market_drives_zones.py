"""T-7520: market-drives.bin and market-zones.bin are one table in two files: every place's detours are in its own block,
the same searches give the same bytes, and a stop between the two swaps shows and is put right by the next build."""
import gzip
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import market_drives as M

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "ops"))
import pack_integrity  # noqa: E402

ROWS = {k: {"place": i, "lon": i / 10, "lat": 0.0, "zones": n} for i, (k, n) in enumerate((("a", 9), ("b", 3), ("c", 2)))}
TARGETS = {"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b"]}
HASHES = {"a": "ha", "b": "hb", "c": "hc"}


def cache(qt=-9):
    """a has one zone of 9 off towards b (sparse), b all 3 towards a (dense), c none; b's towards c are of older zones."""
    path = lambda t, zq, h=None: [10.0, 10.0, 0.0, 0, h or HASHES[t], zq]
    return {"a": {"b": path("b", [[0, 5, 6], [1, 7, 8], [2, -7, 9]]), "c": path("c", [])},
            "b": {"a": path("a", [[4, qt, 12]]), "c": path("c", [])},
            "c": {"a": path("a", []), "b": path("b", [[0, 50, 50]], "older")}}


class TwoFiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="drives-test-")
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "market-drives.bin"
        self.zones = self.out.with_name("market-zones.bin")

    def write(self, **kw):
        M.write_table(ROWS, TARGETS, cache(**kw), HASHES, self.out)
        return self.out.read_bytes(), self.zones.read_bytes()

    def fit(self):
        return pack_integrity.drives_pair(self.out)

    def test_each_place_has_its_own_detours(self):
        table, zones = self.write()
        self.assertEqual(self.fit(), ({"a", "b", "c"}, None))
        index = pack_integrity.zones_index(table)
        blocks = {k: gzip.decompress(zones[at:at + n]) for k, (at, n) in index.items()}
        self.assertEqual(blocks, {
            "a": struct.pack("<IHHHHbb", 1, 0, 1, 1, 4, -9, 12),
            "b": struct.pack("<IHHH6b", 1, 1, 0, 0x8000 | 3, 5, 6, 7, 8, -7, 9)})
        self.assertEqual(sum(n for _, n in index.values()), len(zones))

    def test_the_same_searches_give_the_same_bytes(self):
        first = self.write()
        with mock.patch("time.time", return_value=2e9):
            self.assertEqual(self.write(), first)
        self.assertNotEqual(self.write(qt=-10)[0], first[0], "the table's hash moves with the detours")

    def test_a_stop_between_the_swaps_shows_and_the_next_build_repairs_it(self):
        old = self.write()[0]
        real = M.shared_lock.write_atomic

        def stop(path, data):
            if path == self.out:
                raise KeyboardInterrupt
            real(path, data)
        with mock.patch.object(M.shared_lock, "write_atomic", stop), self.assertRaises(KeyboardInterrupt):
            self.write(qt=-10)
        self.assertEqual(self.out.read_bytes(), old)
        self.assertIn("not the one market-drives.bin indexes", self.fit()[1])
        self.write(qt=-10)
        self.assertIsNone(self.fit()[1])
        self.zones.unlink()
        self.assertIn("market-zones.bin is missing", self.fit()[1])


if __name__ == "__main__":
    unittest.main()
