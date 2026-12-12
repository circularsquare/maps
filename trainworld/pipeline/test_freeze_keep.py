"""T-6255: a freeze marked kept is never rotated out, until the mark is cleared."""
import tempfile
import unittest
from pathlib import Path

import freeze
from test_freeze_carry import Root


class FreezeKeep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = Root(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def names(self):
        return sorted(p.name for p in freeze.freezes(self.r.p))

    def test_kept_oldest_survives_rotation_until_cleared(self):
        oldest = self.r.freeze()
        self.r.freeze()
        self.r.freeze()
        freeze.keep(self.r.p, oldest.name, "v0.5")
        self.r.freeze()
        self.assertEqual(len(self.names()), 4)
        self.assertIn(oldest.name, self.names())
        self.assertEqual(freeze.rotated(freeze.freezes(self.r.p)), [])
        freeze.keep(self.r.p, oldest.name, None)
        self.assertEqual([p.name for p in freeze.rotated(freeze.freezes(self.r.p))], [oldest.name])
        self.r.freeze()
        self.assertNotIn(oldest.name, self.names())

    def test_keep_refuses_missing_stamp_and_empty_why(self):
        one = self.r.freeze()
        with self.assertRaises(SystemExit):
            freeze.keep(self.r.p, "20000101-000000", "x")
        with self.assertRaises(SystemExit):
            freeze.keep(self.r.p, one.name, "  ")
        self.assertNotIn("kept", freeze.read_manifest(Path(one)))

    def test_mark_shows_in_manifest_and_leaves_check_clean(self):
        one = self.r.freeze()
        freeze.keep(self.r.p, one.name, "v0.5")
        self.assertEqual(freeze.read_manifest(one)["kept"]["why"], "v0.5")
        self.assertEqual(freeze.check(one), [])


if __name__ == "__main__":
    unittest.main()
