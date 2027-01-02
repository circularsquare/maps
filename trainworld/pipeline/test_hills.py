"""T-7723: the packs' shares of high hills and mountains (zone_terrain.hills, routes.py --stage hills).

    venv\\Scripts\\python.exe -m unittest trainworld/pipeline/test_hills.py
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import freeze  # noqa: E402
import merge_cells as mc  # noqa: E402
import packio  # noqa: E402
import routes  # noqa: E402
import shared_lock  # noqa: E402
import zone_terrain as zt  # noqa: E402
from read_pack import load_pack  # noqa: E402


def block(root, la, lo, cls):
    full = np.full((zt.PER_DEG, zt.PER_DEG), cls, np.uint8)
    (root / f"{la}_{lo}.terrain").write_bytes(zt.encode(full, (lo + 180) * zt.PER_DEG, (la + 90) * zt.PER_DEG))


class Shares(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(zt._sums.cache_clear)

    def test_a_square_over_an_edge_reads_both_blocks_and_no_block_is_flat(self):
        block(self.root, 0, 10, zt.MOUNTAINS)
        block(self.root, 0, 11, zt.HIGH_HILLS)
        # inside the first, on the edge of the two, on the edge of the second and no block, and where there is none
        high, mountain = zt.shares([10.5, 11.0, 12.0, 40.0], [0.5, 0.5, 0.5, 0.5], self.root)
        np.testing.assert_allclose(mountain, [1.0, 0.5, 0.0, 0.0])
        np.testing.assert_allclose(high, [0.0, 0.5, 0.5, 0.0])

    def test_the_antimeridian_joins_the_two_sides(self):
        block(self.root, 0, 179, zt.MOUNTAINS)
        block(self.root, 0, -180, zt.MOUNTAINS)
        np.testing.assert_allclose(zt.shares([180.0, -180.0], [0.5, 0.5], self.root)[1], [1.0, 1.0])

    def test_the_square_is_2_km(self):
        cls = np.zeros((zt.PER_DEG, zt.PER_DEG), np.uint8)
        cls[:, 480:] = zt.MOUNTAINS  # east of 10.5
        (self.root / "60_10.terrain").write_bytes(zt.encode(cls, 190 * zt.PER_DEG, 150 * zt.PER_DEG))
        # at 60 north a degree east is 55.7 km: 900 m west of the edge the square reaches over it, 1,100 m does not
        high, mountain = zt.shares(10.5 - np.array([900.0, 1100.0]) / 55660.0, [60.5, 60.5], self.root)
        self.assertGreater(mountain[0], 0.02)
        self.assertEqual(mountain[1], 0.0)


class Figures(unittest.TestCase):
    def test_a_zone_takes_its_peoples_mean_and_flat_ground_has_no_arrays(self):
        sh = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        real, zt.shares = zt.shares, lambda lon, lat: sh[:, :len(lon)]
        self.addCleanup(setattr, zt, "shares", real)
        got = zt.hills([0, 0], [0, 0], np.array([0, 0]), [3.0, 1.0], 1)
        self.assertEqual((got["zone_high"].tolist(), got["zone_mountain"].tolist()), ([0], [191]))
        self.assertEqual(zt.hills([0], [0])["zone_mountain"].tolist(), [255])
        sh[:] = 0.0
        self.assertEqual(zt.hills([0, 0, 0], [0, 0, 0]), {})


class MergedWrite(unittest.TestCase):
    """routes.hills on a merged pack with a res-9 copy: one cell, one zone, all high hills."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.packs, self.res9 = self.root / "data/packs", self.root / "data/built/res9"
        self.packs.mkdir(parents=True)
        self.res9.mkdir(parents=True)
        cells = {n: ([0], "u32", "cell") for n in ("zone",)}
        cells.update({n: ([1.0], "f32", "cell") for n in ("x_m", "y_m", "pop", "jobs")})
        cells.update({n: ([0], "u32", "zone") for n in ("zone_gx", "zone_gy")})
        head = {"zones": 1, "origin": {"lon": 0.0, "lat": 0.0}, "arrays": []}
        for folder in (self.res9, self.packs):
            (folder / "a.bin").write_bytes(b"")
            packio.put_arrays(str(folder / "a"), head, cells)
            head = dict(head, merged={"source": mc.stamp(str(self.res9), "a")})
        mc.write_stamp("a", str(self.packs), str(self.res9))
        for patch in (mock.patch.object(routes, "PACKS", str(self.packs)),
                      mock.patch.object(zt, "shares", lambda lon, lat: np.array([[1.0] * len(lon), [0.0] * len(lon)]))):
            patch.start()
            self.addCleanup(patch.stop)

    def stop_at(self, name):
        """Run `hills` until it is about to swap `name` into data/packs."""
        real = shared_lock.replace_atomic

        def swap(part, path):
            if Path(path) == self.packs / name:
                raise KeyboardInterrupt
            real(part, path)
        with mock.patch.object(shared_lock, "replace_atomic", swap), self.assertRaises(KeyboardInterrupt):
            routes.hills("a")

    def assert_settled(self):
        self.assertFalse(mc.stale("a", str(self.packs), str(self.res9)))
        self.assertFalse((self.res9 / "a.hills").exists())
        for folder in (self.res9, self.packs):
            self.assertEqual(load_pack("a", str(folder))[1]["zone_high"].tolist(), [255])

    def test_a_stop_before_or_between_the_live_files_resumes(self):
        for name in ("a.bin", "a.json"):
            with self.subTest(name):
                self.setUp()
                self.stop_at(name)
                self.assertEqual(routes.hills("a"), "written")
                self.assert_settled()
                self.assertEqual(routes.hills("a"), "right")

    def test_a_pack_another_step_changed_after_a_stop_is_refused(self):
        self.stop_at("a.json")
        header, _ = load_pack("a", str(self.packs))
        packio.put_arrays(str(self.packs / "a"), header, {"pop": ([2.0], "f32", "cell")})
        with self.assertRaisesRegex(SystemExit, "changed after merging"):
            routes.hills("a")

    def test_a_new_merge_stamp_takes_the_mark_away(self):
        self.stop_at("a.bin")
        self.assertTrue((self.res9 / "a.hills").exists())
        mc.write_stamp("a", str(self.packs), str(self.res9))
        self.assertFalse((self.res9 / "a.hills").exists())


class Stage(unittest.TestCase):
    def test_it_does_not_start_while_a_run_is_live(self):
        with mock.patch.object(freeze, "live_runs", return_value=["batch-x"]), self.assertRaisesRegex(SystemExit, "batch-x live"):
            routes.hills_stage([])


if __name__ == "__main__":
    unittest.main()
