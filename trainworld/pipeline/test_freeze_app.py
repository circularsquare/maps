"""The gate's frozen app/ copy has what the app reaches outside app/ (T-5534, T-5625), and a Vite that cannot
resolve an import stops the gate's step."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import simbin  # noqa: E402
import world_run  # noqa: E402


class FreezeAppTests(unittest.TestCase):
    def test_freeze_app_copies_save_levels_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app" / "node_modules").mkdir(parents=True)
            (root / "app" / "node_modules" / "keep.txt").write_text("nm", encoding="utf-8")
            (root / "app" / "dist").mkdir(parents=True)
            (root / "app" / "dist" / "skip.txt").write_text("dist", encoding="utf-8")
            (root / "app" / "vite.config.ts").write_text("// stub\n", encoding="utf-8")
            (root / "data" / "packs").mkdir(parents=True)
            (root / "data" / "packs" / "keep.bin").write_text("pack", encoding="utf-8")
            (root / "pipeline").mkdir()
            (root / "pipeline" / "longhaul.json").write_text("{}", encoding="utf-8")
            levels = root / "sim" / "save-levels"
            levels.mkdir(parents=True)
            (levels / "BASE").write_text("40\n", encoding="utf-8")
            (levels / "T-5044.level").write_text("example\n", encoding="utf-8")

            run = world_run.Run({"jobs": 1, "root": str(root)})
            fake_shared = mock.Mock()
            with mock.patch.object(world_run, "shared", return_value=fake_shared):
                frozen_app = run.freeze_app("test")

            try:
                top = run.frozen
                self.assertEqual(frozen_app, top / "app")
                fake_shared.wait_app.assert_called_once_with(world_run.REAL)
                self.assertFalse((frozen_app / "dist").exists())
                self.assertEqual((frozen_app / "node_modules" / "keep.txt").read_text(encoding="utf-8"), "nm")
                self.assertEqual((top / "data" / "packs" / "keep.bin").read_text(encoding="utf-8"), "pack")
                self.assertEqual((top / "sim" / "save-levels" / "BASE").read_text(encoding="utf-8"), "40\n")
                self.assertEqual((top / "sim" / "save-levels" / "T-5044.level").read_text(encoding="utf-8"), "example\n")

                for name in simbin.APP_LINKS:
                    self.assertTrue((top / name).exists(), f"frozen app copy missing {name}")
                self.assertTrue((top / "pipeline" / "longhaul.json").exists())

                # Frozen copy is isolated from later edits in root/sim/save-levels/
                (levels / "T-9999.level").write_text("later\n", encoding="utf-8")
                self.assertFalse((top / "sim" / "save-levels" / "T-9999.level").exists())

                # Every ../ path resolved by vite.config.ts must exist under top/ (data/* or sim/save-levels)
                vite_src = (HERE.parent / "app" / "vite.config.ts").read_text(encoding="utf-8")
                rel_refs = re.findall(r'resolve\(\s*here\s*,\s*["\'](\.\./[^"\']+)["\']\s*\)', vite_src)
                self.assertTrue(rel_refs)
                for ref in rel_refs:
                    parts = Path(ref).parts
                    self.assertEqual(parts[0], "..")
                    head = top / parts[1]
                    if parts[1] == "sim":
                        head = top / parts[1] / parts[2]
                    self.assertTrue(head.exists(), f"frozen copy missing {head} needed by vite.config.ts ({ref})")
            finally:
                run.drop_frozen()

            self.assertIsNone(run.frozen)
            self.assertFalse(top.exists())
            # Junction targets in root must remain untouched after drop_frozen
            self.assertTrue((root / "app" / "node_modules" / "keep.txt").exists())
            self.assertTrue((root / "data" / "packs" / "keep.bin").exists())
            self.assertTrue((levels / "BASE").exists())
            self.assertTrue((root / "pipeline" / "longhaul.json").exists())

    def test_unresolved_import_stops_the_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = world_run.Run({"jobs": 1, "root": tmp})
            log = Path(tmp) / "region1.vite.log"
            log.write_text('Failed to resolve import "old" from "x"\n', encoding="utf-8")
            run.vite_log = (str(log), log.stat().st_size)
            self.assertIsNone(run.vite_error())
            with log.open("a", encoding="utf-8") as f:
                f.write('\x1b[31mPre-transform error: Failed to resolve import "a.json" from "b.ts".\x1b[39m\n')
            step = mock.Mock()
            step.wait.side_effect = subprocess.TimeoutExpired("pack_gate", 2)
            with mock.patch.object(world_run.subprocess, "Popen", return_value=step), mock.patch.object(run, "kill") as kill:
                ok, _, why = run.step("pack_gate", [], Path(tmp) / "gate.log", abort=run.vite_error)
            kill.assert_called_once_with(step)
            self.assertFalse(ok)
            self.assertEqual(why, 'Failed to resolve import "a.json" from "b.ts".')


if __name__ == "__main__":
    unittest.main()
