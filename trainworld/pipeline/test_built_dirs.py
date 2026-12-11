"""T-5933: built_dirs.py ownership of data/built/res9 and data/built/pairs, Redirect isolation, and lint.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_built_dirs.py
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TW = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import built_dirs  # noqa: E402
from run_redirect import Redirect  # noqa: E402

NO_WIN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
FORBIDDEN = (
    (re.compile(r"""data[/\\]work[/\\]res9"""), "data/work/res9 literal"),
    (re.compile(r"""(?:os\.path\.join\([^)\n]*|[/\\]\s*)["']res9["']"""), '"res9" path literal'),
    (re.compile(r"""data[/\\]work[^"'\n]*(?:joint_commutes|joint_report|joint_dump|cross_everyday|pair_files\.index)"""),
     "pair file in data/work"),
    (re.compile(r"""["']data["'],\s*["']work["'][^)\n]*(?:joint_|cross_everyday|pair_files)"""),
     "pair file in data/work"),
)
SKIP_LINT = {HERE / "built_dirs.py", HERE / "test_built_dirs.py"}


class BuiltDirs(unittest.TestCase):
    def test_redirect_maps_res9_and_pairs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            red = Redirect(stage)
            # Direct prefix mapping
            self.assertEqual(red.value(TW / built_dirs.RES9), stage / built_dirs.RES9)
            self.assertEqual(red.value(TW / built_dirs.RES9 / "a.merged.json"), stage / built_dirs.RES9 / "a.merged.json")
            self.assertEqual(red.value(TW / built_dirs.PAIRS), stage / built_dirs.PAIRS)
            self.assertEqual(red.value(TW / built_dirs.PAIRS / "u1.joint_commutes.json"),
                             stage / built_dirs.PAIRS / "u1.joint_commutes.json")
            # Other data/built subfolders stay real
            self.assertEqual(red.value(TW / "data/built/solve/u1/stage.json"), TW / "data/built/solve/u1/stage.json")
            self.assertEqual(red.value(TW / "data/built/worldplan/x"), TW / "data/built/worldplan/x")
            # End-to-end import redirection in a clean process
            code = (
                "import sys; from pathlib import Path; "
                f"sys.path.insert(0, {str(HERE)!r}); "
                f"from run_redirect import Redirect; Redirect({str(stage)!r}).install(); "
                "import built_dirs, solve_stage; "
                f"assert built_dirs.res9() == Path({str(stage / built_dirs.RES9)!r}), built_dirs.res9(); "
                f"assert built_dirs.pairs() == Path({str(stage / built_dirs.PAIRS)!r}), built_dirs.pairs(); "
                f"assert solve_stage.path(Path({str(TW)!r}), 'u1') == Path({str(TW / 'data/built/solve/u1')!r}); "
            )
            r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, creationflags=NO_WIN)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)

    def test_no_hardcoded_res9_or_work_pair_paths(self):
        hits = []
        for top in ("pipeline", "tools", "checks"):
            for p in sorted((TW / top).rglob("*.py")):
                if p in SKIP_LINT:
                    continue
                for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    for pat, label in FORBIDDEN:
                        if pat.search(line):
                            hits.append(f"{p.relative_to(TW)}:{lineno}: {label}: {line.strip()}")
        self.assertEqual(
            hits, [],
            "Hardcoded res9 or data/work pair paths found; use built_dirs.res9() / built_dirs.pairs() instead:\n"
            + "\n".join(hits),
        )

    def test_guard_refuses_unmoved_data_work(self):
        for rel, is_dir in (
            ("data/work/res9", True),
            ("data/work/pair_files.index.json", False),
            ("data/work/u1.joint_commutes.json", False),
            ("data/work/u1.joint_report.json", False),
            ("data/work/u1.cross_everyday.json", False),
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = root / rel
                if is_dir:
                    target.mkdir(parents=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("{}", encoding="utf-8")
                with self.assertRaises(SystemExit) as ctx:
                    built_dirs.res9(root)
                self.assertIn("t5933-move", str(ctx.exception))

    def test_move_script_dry_go_rerun_and_backups(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("t5933_move", TW / "notes/T-5933/move.py")
        move = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(move)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trainworld"
            for d in ("data/work/res9/staged", "data/work/pre-T1/pre/data/work/res9",
                      "data/built/solve/live_u/tree", "data/built/solve/done_u"):
                (root / d).mkdir(parents=True)
            (root / "data/work/res9/a.bin").write_text("r9", encoding="utf-8")
            (root / "data/work/res9/staged/a.json").write_text("{}", encoding="utf-8")
            (root / "data/work/u1.joint_commutes.json").write_text("jc", encoding="utf-8")
            (root / "data/work/u1.cross_everyday.json").write_text("ce", encoding="utf-8")
            (root / "data/work/pair_files.index.json").write_text("idx", encoding="utf-8")
            (root / "data/work/pre-T1/pre/data/work/res9/a.bin").write_text("bak9", encoding="utf-8")
            (root / "data/work/pre-T1/pre/data/work/u1.joint_commutes.json").write_text("bakj", encoding="utf-8")
            (root / "data/built/solve/live_u/stage.json").write_text('{"state":"solved"}', encoding="utf-8")
            (root / "data/built/solve/done_u/stage.json").write_text('{"state":"swapped"}', encoding="utf-8")
            # A "passed" stage with tree/ must stop move.py before anything moves
            (root / "data/built/solve/half_u/tree").mkdir(parents=True)
            (root / "data/built/solve/half_u/stage.json").write_text('{"state":"passed"}', encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                move.main(["--dry", "--root", str(root)])
            self.assertIn("passed", str(ctx.exception))
            self.assertTrue((root / "data/work/res9/a.bin").exists())
            (root / "data/built/solve/half_u/tree").rmdir()
            (root / "data/built/solve/half_u/stage.json").unlink()
            (root / "data/built/solve/half_u").rmdir()
            # --dry leaves everything untouched
            move.main(["--dry", "--root", str(root)])
            self.assertTrue((root / "data/work/res9/a.bin").exists())
            # --go without REBUILDQ_JOB refuses
            old_job = os.environ.pop("REBUILDQ_JOB", None)
            try:
                with self.assertRaises(SystemExit):
                    move.main(["--go", "--root", str(root)])
                os.environ["REBUILDQ_JOB"] = "t5933-move"
                move.main(["--go", "--root", str(root)])
            finally:
                if old_job is None:
                    os.environ.pop("REBUILDQ_JOB", None)
                else:
                    os.environ["REBUILDQ_JOB"] = old_job
            self.assertFalse((root / "data/work/res9").exists())
            self.assertTrue((root / built_dirs.RES9 / "a.bin").exists())
            self.assertTrue((root / built_dirs.RES9 / "staged/a.json").exists())
            self.assertTrue((root / built_dirs.PAIRS / "u1.joint_commutes.json").exists())
            self.assertTrue((root / built_dirs.PAIRS / "u1.cross_everyday.json").exists())
            self.assertTrue((root / built_dirs.PAIRS / "pair_files.index.json").exists())
            self.assertTrue((root / "data/work/pre-T1/pre" / built_dirs.RES9 / "a.bin").exists())
            self.assertTrue((root / "data/work/pre-T1/pre" / built_dirs.PAIRS / "u1.joint_commutes.json").exists())
            self.assertFalse((root / "data/built/solve/live_u").exists())
            self.assertTrue((root / "data/built/solve/done_u/stage.json").exists())
            # Guard now passes on root
            self.assertEqual(built_dirs.res9(root), root / built_dirs.RES9)
            # Collision refuses loudly
            (root / "data/work/u1.joint_commutes.json").write_text("dup", encoding="utf-8")
            os.environ["REBUILDQ_JOB"] = "t5933-move"
            try:
                with self.assertRaises(SystemExit) as ctx:
                    move.main(["--go", "--root", str(root)])
                self.assertIn("already exists", str(ctx.exception))
            finally:
                os.environ.pop("REBUILDQ_JOB", None)

    def test_backup_links_pairs_and_restore_old_vs_new_format(self):
        import json
        import time
        with tempfile.TemporaryDirectory() as tmp:
            tw = Path(tmp) / "trainworld"
            for d in ("app/src/game", "data/packs", built_dirs.RES9, built_dirs.PAIRS, "data/work"):
                (tw / d).mkdir(parents=True)
            (tw / "app/src/game/registry.json").write_text(json.dumps({"cities": [{"id": "a", "country": "US"}]}), encoding="utf-8")
            (tw / "data/packs/a.json").write_text("{}", encoding="utf-8")
            (tw / built_dirs.RES9 / "a.bin").write_text("r9", encoding="utf-8")
            (tw / built_dirs.PAIRS / "u1.joint_commutes.json").write_text("jc", encoding="utf-8")
            (tw / built_dirs.PAIRS / "u1.cross_everyday.json").write_text("ce", encoding="utf-8")
            (tw / built_dirs.PAIRS / "pair_files.index.json").write_text("idx", encoding="utf-8")
            (tw / built_dirs.PAIRS / "u1.joint_dump.json").write_text("dump", encoding="utf-8")
            (tw / built_dirs.PAIRS / "u1.joint_report.dry.json").write_text("dry", encoding="utf-8")
            (tw / built_dirs.PAIRS / "pair_files.index.json.123.part").write_text("part", encoding="utf-8")
            r = subprocess.run([sys.executable, "-I", str(TW / "tools/country/backup.py"), "T9", "pre", "US", "--tw", str(tw)],
                               capture_output=True, text=True, creationflags=NO_WIN)
            self.assertEqual(r.returncode, 0, r.stderr or r.stdout)
            bak = tw / "data/work/pre-T9/pre" / built_dirs.PAIRS
            self.assertEqual(os.stat(bak / "u1.joint_commutes.json").st_ino,
                             os.stat(tw / built_dirs.PAIRS / "u1.joint_commutes.json").st_ino)
            self.assertTrue((bak / "u1.cross_everyday.json").exists())
            self.assertTrue((bak / "pair_files.index.json").exists())
            self.assertFalse((bak / "u1.joint_dump.json").exists())
            self.assertFalse((bak / "u1.joint_report.dry.json").exists())
            self.assertFalse((bak / "pair_files.index.json.123.part").exists())
            # Old backup format (no pair_files.index.json): newer cross_everyday is kept, newer joint_commutes removed
            (bak / "pair_files.index.json").unlink()
            (bak / "u1.cross_everyday.json").unlink()
            new_ce = tw / built_dirs.PAIRS / "u2.cross_everyday.json"
            new_jc = tw / built_dirs.PAIRS / "u2.joint_commutes.json"
            new_ce.write_text("new_ce", encoding="utf-8")
            new_jc.write_text("new_jc", encoding="utf-8")
            future = time.time() + 120
            os.utime(new_ce, (future, future))
            os.utime(new_jc, (future, future))
            r2 = subprocess.run([sys.executable, "-I", str(TW / "tools/country/restore.py"), "T9", "pre", "--go", "--tw", str(tw)],
                                capture_output=True, text=True, creationflags=NO_WIN)
            self.assertEqual(r2.returncode, 0, r2.stderr or r2.stdout)
            self.assertTrue(new_ce.exists())
            self.assertFalse(new_jc.exists())
            # New backup format (has pair_files.index.json): newer cross_everyday is also removed
            (bak / "pair_files.index.json").write_text("idx", encoding="utf-8")
            r3 = subprocess.run([sys.executable, "-I", str(TW / "tools/country/restore.py"), "T9", "pre", "--go", "--tw", str(tw)],
                                capture_output=True, text=True, creationflags=NO_WIN)
            self.assertEqual(r3.returncode, 0, r3.stderr or r3.stdout)
            self.assertFalse(new_ce.exists())


if __name__ == "__main__":
    unittest.main()
