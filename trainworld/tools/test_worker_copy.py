"""Exercise worker copies with the shared folders and worker roots all inside a test fixture."""
import _winapi
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import testroot  # noqa: E402
import twpaths  # noqa: E402
import worker_copy  # noqa: E402


class WorkerCopy(unittest.TestCase):
    def setUp(self):
        base = testroot.make(self)
        twpaths.mark_test(base / "maps")
        self.shared = twpaths.main()
        (self.shared / "notes").mkdir(parents=True)
        self.tree = self.shared.parent / ".tw-trees" / "mine"
        self.scratch = twpaths.scratch(self.tree)
        self.temp = base / "temp"
        for folder in (self.tree / "trainworld", self.scratch, self.temp):
            folder.mkdir(parents=True)
        self.file = self.shared / "input"
        self.file.write_bytes(b"\x00\xff")
        for context in (patch.object(twpaths, "worker_run", return_value="run"),
                        patch.object(twpaths, "worker_tree", return_value=str(self.tree)),
                        patch("tempfile.gettempdir", return_value=str(self.temp))):
            context.start()
            self.addCleanup(context.stop)

    def test_file_and_folder(self):
        for root in (self.tree, self.scratch, self.temp):
            target = root / "new folder"
            worker_copy.copy(self.shared, target)
            self.assertTrue((target / "notes").is_dir())
            self.assertEqual((target / "input").read_bytes(), b"\x00\xff")
            worker_copy.copy(self.file, root / "new")
            self.assertEqual((root / "new").read_bytes(), b"\x00\xff")

    def test_source_scope(self):
        outside = self.temp.parent / "outside"
        outside.mkdir()
        (outside / "input").write_bytes(b"private")
        alias = self.tree / "alias"
        _winapi.CreateJunction(str(outside), str(alias))
        target = self.tree / "new"
        for source in (outside, outside / "input", alias / "input"):
            with self.subTest(source=source), self.assertRaisesRegex(PermissionError, "source outside"):
                worker_copy.copy(source, target)
            self.assertFalse(target.exists())
        (self.temp / "input").write_bytes(b"temp")
        worker_copy.copy(self.temp / "input", target)
        self.assertEqual(target.read_bytes(), b"temp")

    def test_no_overwrite_merge_or_recursion(self):
        existing = self.tree / "existing"
        existing.write_bytes(b"keep")
        for src, dst in ((self.file, existing), (self.shared, self.tree / "trainworld")):
            with self.assertRaises(FileExistsError):
                worker_copy.copy(src, dst)
        self.assertEqual(existing.read_bytes(), b"keep")
        with self.assertRaises(ValueError):
            worker_copy.copy(self.tree, self.tree / "nested")
        self.assertFalse((self.tree / "nested").exists())

    def test_refuse_before_mkdir_or_open(self):
        link = self.tree / "alias"
        _winapi.CreateJunction(str(self.shared), str(link))
        for dst in (link / "new", self.tree / "trainworld/data", self.tree / "trainworld/TASKS.md",
                    self.tree / "../other", self.scratch.parent / "other", self.shared.parent / "cores.json"):
            for src in (self.file, self.shared / "notes"):
                with self.subTest(dst=dst, src=src), self.assertRaises(PermissionError):
                    worker_copy.copy(src, dst)
                self.assertFalse(dst.exists())

    def test_no_nested_junctions(self):
        _winapi.CreateJunction(str(self.tree), str(self.shared / "link"))
        with self.assertRaisesRegex(ValueError, "junction"):
            worker_copy.copy(self.shared, self.scratch / "new")
        self.assertFalse((self.scratch / "new/link").exists())

    def test_redirected_scratch_is_not_a_new_grant(self):
        self.scratch.rmdir()
        _winapi.CreateJunction(str(self.shared), str(self.scratch))
        with self.assertRaises(PermissionError):
            worker_copy.copy(self.shared / "notes", self.scratch / "new")
        self.assertFalse((self.shared / "new").exists())

    def test_no_alternate_data_stream(self):
        with self.assertRaises(ValueError):
            worker_copy.copy(self.file, self.tree / "trainworld/TASKS.md:extra")

    def test_requires_guard_and_worker(self):
        for context in (patch.object(sys, "tw_write_guard", False), patch.object(twpaths, "worker_tree", return_value="")):
            with context, self.assertRaises(PermissionError):
                worker_copy.copy(self.file, self.tree / "new")
