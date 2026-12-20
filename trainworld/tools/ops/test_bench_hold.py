"""bench_hold.ps1 runs one hold at a time (T-5809), on a copy of it in a temp folder, with the lock held here, so it
claims no cores and moves no process.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/ops/test_bench_hold.py
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HOLD = Path(__file__).resolve().parent / "bench_hold.ps1"


class OneHold(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.script = root / "trainworld/tools/ops" / HOLD.name
        self.script.parent.mkdir(parents=True)
        shutil.copy(HOLD, self.script)
        self.out = root / "artifacts/trainworld/benchhold"
        self.out.mkdir(parents=True)
        self.lock = self.out / "hold.lock"
        self.env = dict(os.environ)
        self.env.pop("TW_WORKER_RUN", None)

    def invoke(self, *args):
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self.script), *args],
                           env=self.env, capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(list(self.out.iterdir()), [self.lock])
        return r.stdout

    def test_a_second_hold_names_the_first_and_does_nothing(self):
        with self.lock.open("w", encoding="utf-8") as lock:
            lock.write("pid 1 the first hold")
            lock.flush()
            for args in (["-Timeout", "0", "-Run", "exit 0"], ["-Restore"]):
                self.assertIn("another bench hold is running (pid 1 the first hold)", self.invoke(*args))

    def test_worker_verdict_before_lock(self):
        stub = self.script.parents[1] / "worker_allowlist.py"
        stub.write_text("import json, os, sys, pathlib\n"
                        "pathlib.Path(__file__).with_suffix('.json').write_text(json.dumps(sys.argv[1:]))\n"
                        "print('worker verdict')\nsys.exit(int(os.environ['STUB_EXIT']))\n", encoding="utf-8")
        record = stub.with_suffix(".json")
        self.env.update(TW_WORKER_RUN="test", TW_WORKER_TREE="C:/maps/.tw-trees/mine", STUB_EXIT="1")
        edit = "node trainworld/tools/edit_bench.mjs --save nyc"
        args = ["-Cores", "4", "-Timeout", "0", "-Run", edit]
        with self.lock.open("w"):
            self.assertIn("invalid -Run", self.invoke("-Run", 'bad"quote'))
            self.assertFalse(record.exists())
            self.assertIn("worker verdict", self.invoke(*args))
            line = 'powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1'
            self.assertEqual(json.loads(record.read_text()), [f'{line} -Cores 4 -Timeout 0 -Run "{edit}"', "--tree", "mine"])
            self.env["STUB_EXIT"] = "3"
            self.assertIn("worker verdict", self.invoke("-Restore", "-Name", "other", "-Interval", "2"))
            self.assertEqual(json.loads(record.read_text())[0], line + " -Interval 2 -Name other -Restore True")
            self.env["STUB_EXIT"] = "0"
            self.assertIn("another bench hold is running", self.invoke(*args))

    def test_lock_open_error_does_not_wait(self):
        self.lock.mkdir()
        output = self.invoke("-Timeout", "30", "-Run", "exit 0")
        self.assertIn("cannot open", output)
        self.assertNotIn("waiting for", output)


if __name__ == "__main__":
    unittest.main()
