"""T-5708: a run's market_drives step keeps the old table when the recipe changed, rather than spend its time limit."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import market_drives as M


class RecipeChangeInAStep(unittest.TestCase):
    def build(self, step):
        temp = tempfile.TemporaryDirectory(prefix='drives-test-')
        self.addCleanup(temp.cleanup)
        d = Path(temp.name)
        rows = {k: {"lon": lon, "lat": 0.0, "road": 1, "country": "ES"} for k, lon in (("a", 0.0), ("b", 0.1))}
        (d / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
        for f in (M.WATER_FILE, "grip4.npz", "ferries.npy"):
            (d / f).write_bytes(b"")
        (d / "sources").mkdir()
        (d / "sources" / "a.json").write_text(json.dumps({"recipe": "v1", "lon": 0.0, "lat": 0.0, "res": {}}),
                                              encoding="utf-8")
        a = SimpleNamespace(work=str(d), rows=str(d / "rows.json"), jobs=1, packs=str(d), out=str(d / "out.bin"),
                            grip=str(d), zone_q=M.ZONE_Q_MIN)
        env = {"TW_STEP_LOG": str(d / "step.log")} if step else {}
        with mock.patch.object(M, "make_slope"), mock.patch.object(M, "zone_centres", return_value={}), \
                mock.patch.object(M, "ferry_cells", return_value=d / "ferries.npy"), \
                mock.patch.object(M, "ProcessPoolExecutor", side_effect=RuntimeError("routes")), \
                mock.patch.dict(os.environ, env):
            if not step:
                os.environ.pop("TW_STEP_LOG", None)
            M.build(a)

    def test_a_step_keeps_the_old_table(self):
        with self.assertRaises(SystemExit) as x:
            self.build(step=True)
        self.assertIn("older recipe", str(x.exception))

    def test_its_own_build_routes_them(self):
        with self.assertRaisesRegex(RuntimeError, "routes"):
            self.build(step=False)


if __name__ == "__main__":
    unittest.main()
