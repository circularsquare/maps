"""T-7522: pack_gate.pack_hashes ignores packio.RETIRED_LAYER so dropping it on rewrite is not a change.

    venv\\Scripts\\python.exe -m unittest trainworld/checks/test_pack_gate_hashes.py
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
import merge_cells  # noqa: E402
import pack_gate as G  # noqa: E402
import packio  # noqa: E402
import read_pack  # noqa: E402


class RetiredLayerHash(unittest.TestCase):
    def test_dropping_retired_layer_is_unchanged_but_other_edits_fail(self):
        retired = packio.RETIRED_LAYER
        with tempfile.TemporaryDirectory() as tmp:
            stem = str(Path(tmp) / "syn")
            pop = np.array([10.0, 20.0], dtype="<f4")
            old = np.array([0.1, 0.2], dtype="<f4")
            merged = {"cells": 2, "source": {"bin_sha256": "abc"}}
            header = {
                "city": "syn",
                "built": "2026-10-19",
                "cells": 2,
                "arrays": [],
                "gravity": {"mean_trip_km": 5.0},
                "merged": merged,
                retired: {"source": "old"},
            }
            packio.write(stem, header, b"")
            header = packio.put_arrays(stem, header, {"pop": (pop, "f32", "cell"), retired: (old, "f32", "cell")})
            (Path(tmp) / "syn.boundary.geojson").write_text("{}", encoding="utf-8")

            with mock.patch.object(G, "PACKS", tmp), mock.patch.dict(G._hashes, {}, clear=True):
                before = G.pack_hashes("syn")
                self.assertNotIn(retired, before)

                h, a = read_pack.load_pack("syn", tmp)
                cells = {"pop": a["pop"], retired: a[retired]}
                merge_cells.write_pack(stem, h, a, cells, merged)
                G._hashes.clear()
                self.assertEqual(G.changed_items("syn", before, True), [])
                self.assertEqual(G.changed_items("syn", before, False), [])

                cells_mut = {"pop": np.array([11.0, 20.0], dtype="<f4")}
                merge_cells.write_pack(stem, h, a, cells_mut, merged)
                G._hashes.clear()
                self.assertEqual(G.changed_items("syn", before, True), ["pop"])

                header_mut = dict(h, built="2026-12-23")
                merge_cells.write_pack(stem, header_mut, a, {"pop": a["pop"]}, merged)
                G._hashes.clear()
                self.assertEqual(G.changed_items("syn", before, True), ["header"])


if __name__ == "__main__":
    unittest.main()
