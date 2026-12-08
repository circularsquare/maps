"""bench_hold.ps1 runs one hold at a time (T-5809), on a copy of it in a temp folder, with the lock held here, so it
claims no cores and moves no process.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/ops/test_bench_hold.py
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HOLD = Path(__file__).resolve().parent / "bench_hold.ps1"


class OneHold(unittest.TestCase):
    def test_a_second_hold_names_the_first_and_does_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            script = Path(root, "trainworld", "tools", "ops", HOLD.name)
            script.parent.mkdir(parents=True)
            shutil.copy(HOLD, script)
            out = Path(root, "artifacts", "trainworld", "benchhold")
            out.mkdir(parents=True)
            with open(out / "hold.lock", "w", encoding="utf-8") as lock:
                lock.write("pid 1 the first hold")
                lock.flush()
                for args in (["-Timeout", "0", "-Run", "exit 0"], ["-Restore"]):
                    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args],
                                       capture_output=True, text=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn("another bench hold is running (pid 1 the first hold)", r.stdout)
            self.assertEqual([p.name for p in out.iterdir()], ["hold.lock"])


if __name__ == "__main__":
    unittest.main()
