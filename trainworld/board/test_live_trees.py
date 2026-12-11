import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "tools" / "ops" / "live_trees.py"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(*args):
    p = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=True,
                       creationflags=CREATE_NO_WINDOW)
    return json.loads(p.stdout)


class LiveTrees(unittest.TestCase):
    def test_cli_prints_lowercased_tree_map(self):
        with tempfile.TemporaryDirectory() as d:
            maps = Path(d)
            tw = maps / "trainworld"
            tw.mkdir()
            now_local = time.strftime("%Y-%m-%d %H:%M:%S")
            b1 = maps / "artifacts" / "trainworld" / "claude" / "builders" / "b1-20261211-100000"
            b1.mkdir(parents=True)
            (b1 / "state.json").write_text(json.dumps({
                "name": "b1", "kind": "builder", "started": now_local, "tree": "Tree-One", "task": "T-1",
            }), encoding="utf-8")
            b2 = maps / "artifacts" / "trainworld" / "claude" / "builders" / "b2-20261211-100000"
            b2.mkdir(parents=True)
            (b2 / "state.json").write_text(json.dumps({
                "name": "Solo", "kind": "builder", "started": now_local, "tree": "C:\\m\\.tw-trees\\Two", "task": "T-2",
            }), encoding="utf-8")
            (b2 / "guard.log").write_text(f"{now_local} SubagentHandback allow\n", encoding="utf-8")

            out = _run("--root", str(tw))
            self.assertEqual(list(out.keys()), ["tree-one"])
            self.assertIn("builder, session open", out["tree-one"])

            # With --since before b2's handback, b2 also shows up
            out_since = _run("--root", str(tw), "--since", str(time.time() - 60))
            self.assertEqual(sorted(out_since.keys()), ["tree-one", "two"])

    def test_missing_artifacts_folder_prints_empty_object(self):
        with tempfile.TemporaryDirectory() as d:
            tw = Path(d) / "trainworld"
            tw.mkdir()
            self.assertEqual(_run("--root", str(tw)), {})


if __name__ == "__main__":
    unittest.main()
