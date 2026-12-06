"""T-4053 Step A0: seam_record float tolerance and seams.py multi-region pair handling."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import seam_record  # noqa: E402
import seams  # noqa: E402


def _write_pack(packs_dir, pid, loaded, seamless_map):
    header = {"gravity": {"joint": {"packs": list(loaded), "seamless": seamless_map}}}
    (packs_dir / f"{pid}.json").write_text(json.dumps(header), encoding="utf-8")


class SeamRecordTolerance(unittest.TestCase):
    def test_f32_roundtrip_drift_is_not_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "packs"
            packs.mkdir()
            borders = root / "borders.json"
            borders.write_text(
                json.dumps({
                    "seamless": [
                        {"a": "feg", "b": "tag", "factor": 0.943},
                        {"a": "nne", "b": "sgs", "factor": 0.983},
                    ],
                }),
                encoding="utf-8",
            )
            # f32 round-trip values previously written by joint_gravity
            _write_pack(packs, "feg", ["feg", "tag"], {"tag": 0.9430000185966492})
            _write_pack(packs, "tag", ["feg", "tag"], {"feg": 0.9430000185966492})
            _write_pack(packs, "nne", ["nne", "sgs"], {"sgs": 0.9829999804496765})
            _write_pack(packs, "sgs", ["nne", "sgs"], {"nne": 0.9829999804496765})

            res = seam_record.check(packs, borders)
            self.assertEqual(res["stale"], {})

    def test_genuine_drift_still_flags_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "packs"
            packs.mkdir()
            borders = root / "borders.json"
            borders.write_text(
                json.dumps({"seamless": [{"a": "feg", "b": "tag", "factor": 0.943}]}),
                encoding="utf-8",
            )
            _write_pack(packs, "feg", ["feg", "tag"], {"tag": 0.944})
            _write_pack(packs, "tag", ["feg", "tag"], {"feg": 0.94301})

            res = seam_record.check(packs, borders)
            self.assertEqual(seam_record.stale_ids(res), ["feg", "tag"])


class SeamsMultiRegion(unittest.TestCase):
    BORDERS = {"admin1_default": {"US": 0.23, "JP": 0.5}, "pack_line_default": 0.5}

    def test_tier0_single_region_keeps_pack_id_keys(self):
        meta = [
            {"id": "fos", "country": "CN", "regions": ["00"]},
            {"id": "gua", "country": "CN", "regions": ["00"]},
        ]
        seam_map = {(0, 1): {"km": 20, "side": 300_000.0}}
        got = seams.pairs_from_seams(seam_map, meta, self.BORDERS)
        self.assertEqual(got, [{"a": "fos", "b": "gua", "factor": 1.0, "km": 20, "side": 300_000}])

    def test_multi_region_packs_skip_shared_regions_and_do_not_crash(self):
        # nyc and phl share NJ ("34"); unshared regions pair cleanly without raising AssertionError
        meta = [
            {"id": "nyc", "country": "US", "regions": ["09", "34", "36"]},
            {"id": "phl", "country": "US", "regions": ["10", "34", "42"]},
        ]
        seam_map = {(0, 1): {"km": 15, "side": 250_000.0}}
        got = seams.pairs_from_seams(seam_map, meta, self.BORDERS)
        keys = [(p["a"], p["b"]) for p in got]
        self.assertEqual(
            keys,
            [
                ("US:09", "US:10"),
                ("US:09", "US:42"),
                ("US:10", "US:36"),
                ("US:36", "US:42"),
            ],
        )
        self.assertTrue(all(p["factor"] == 1.0 for p in got))

    def test_mixed_multi_region_and_tier0_pack(self):
        meta = [
            {"id": "osa", "country": "JP", "regions": ["26", "27"]},
            {"id": "shg", "country": "JP", "regions": ["00"]},
        ]
        seam_map = {(0, 1): {"km": 12, "side": 125_000.0}}
        got = seams.pairs_from_seams(seam_map, meta, self.BORDERS)
        keys = [(p["a"], p["b"]) for p in got]
        self.assertEqual(keys, [("JP:26", "shg"), ("JP:27", "shg")])
        self.assertTrue(all(p["factor"] == 0.75 for p in got))

    def test_all_shared_regions_emits_nothing(self):
        meta = [
            {"id": "a", "country": "US", "regions": ["34"]},
            {"id": "b", "country": "US", "regions": ["34"]},
        ]
        seam_map = {(0, 1): {"km": 20, "side": 300_000.0}}
        self.assertEqual(seams.pairs_from_seams(seam_map, meta, self.BORDERS), [])


if __name__ == "__main__":
    unittest.main()
