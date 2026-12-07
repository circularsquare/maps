import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools", "ops"))
import live_trees  # noqa: E402


class LiveTrees(unittest.TestCase):
    def test_tree_or_name_lowercased(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "notes"))
            p = os.path.join(d, "notes", "board-live.json")
            with open(p, "w") as f:
                json.dump({"agents": [{"name": "a", "tree": "Tree-One"}, {"name": "Solo"}, {"name": "x", "tree": "C:\\m\\.tw-trees\\two"}]}, f)
            self.assertEqual(live_trees.live_trees(p), ["solo", "tree-one", "two"])

    def test_missing_file(self):
        self.assertEqual(live_trees.live_trees(os.path.join(tempfile.gettempdir(), "no-such", "notes", "x.json")), [])


if __name__ == "__main__":
    unittest.main()
