"""T-5705 S1: zones ever shipped are remembered in git (pipeline/zones_shipped.json); a commit refuses only a lost zone,
a freeze a lost or pending one. On a scratch git root: python -I trainworld/pipeline/test_freeze_carry.py"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import freeze  # noqa: E402
import run_commit  # noqa: E402
import zone_successors  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def city(zid, x):
    return {"id": zid, "name": zid.upper(), "origin": {"lon": x, "lat": 0.0}, "center": [x, 0.0]}


class Root:
    """A trainworld-shaped git repo on master: zones a..d registered and committed, each with its five pack files."""

    def __init__(self, tmp):
        self.p = Path(tmp)
        (self.p / "app/src/game").mkdir(parents=True)
        (self.p / "pipeline").mkdir()
        (self.p / "data/packs").mkdir(parents=True)
        (self.p / "data/work/world_run/locks").mkdir(parents=True)
        (self.p / ".gitignore").write_text("data/\n", encoding="utf-8")
        (self.p / "data/packs/outlines.json").write_text("{}", encoding="utf-8")
        self.registry(["a", "b", "c", "d"])
        self.plan({z: "shipped" for z in "abcd"})
        self.successors({})
        freeze.write_shipped(self.p, freeze.registry_rows([self.read("app/src/game/registry.json")]))
        self.git("init", "-q", "-b", "master")
        self.git("config", "user.email", "t@t")
        self.git("config", "user.name", "t")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "seed")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.p), *args], capture_output=True, text=True, check=True, creationflags=NO_WINDOW).stdout

    def read(self, rel):
        return json.loads((self.p / rel).read_text(encoding="utf-8"))

    def write(self, rel, obj):
        (self.p / rel).write_text(json.dumps(obj), encoding="utf-8")

    def registry(self, ids):
        self.write("app/src/game/registry.json", {"cities": [city(z, i) for i, z in enumerate("abcdefgh") if z in ids]})
        for z in ids:
            for x in freeze.ZONE_FILES:
                (self.p / "data/packs" / (z + x)).write_text("{}", encoding="utf-8")

    def plan(self, rows):
        self.write("pipeline/world_plan.json", {"metros": [{"id": z, "status": s, "units": {"u": 1}} for z, s in rows.items()]})

    def successors(self, table):
        self.write("app/src/game/zone-successors.json", table)

    def commit(self, force=False):
        return run_commit.commit(self.p, "test", force=force, say=lambda m: None)

    def freeze(self, force=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return freeze.freeze(self.p, "test", force=force, locked=True)

    def have(self):
        return {c["id"] for c in self.read("app/src/game/registry.json")["cities"]}

    def classify(self):
        return freeze.classify(self.have(), self.p, freeze.baseline(self.p))


class FreezeBaseline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = Root(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pending_row_passes_commit_and_refuses_freeze(self):
        self.r.registry(["a", "b", "c"])  # d's rebuild unregistered it
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "built"})
        self.assertEqual(self.r.classify(), (["d"], []))
        what, problem = self.r.commit()
        self.assertIsNone(problem, what)
        self.assertTrue(what.startswith("committed"), what)
        self.assertNotIn('"d"', self.r.git("show", "HEAD:app/src/game/registry.json"))
        self.assertIn("d", json.loads(self.r.git("show", f"HEAD:{freeze.SHIPPED}")), "the git list keeps the id HEAD dropped")
        with self.assertRaises(SystemExit) as x:
            self.r.freeze()
        self.assertIn("being rebuilt, parked or planned: D (d)", str(x.exception.code))

    def test_lost_refuses_commit_and_freeze(self):
        self.r.registry(["a", "b", "c"])  # d's row says shipped: plan and registry disagree
        self.assertEqual(self.r.classify(), ([], ["d"]))
        what, problem = self.r.commit()
        self.assertEqual(what, "not committed")
        self.assertIn("once shipped that no successor or plan row being rebuilt accounts for: D (d)", problem)
        with self.assertRaises(SystemExit):
            self.r.freeze()

    def test_successor_chains(self):
        self.r.registry(["a", "b"])
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "shipped", "e": "planned"})
        self.r.successors({"c": "e", "d": "a"})  # c retired for an unbuilt row; d merged into a
        self.assertEqual(self.r.classify(), (["c"], []))
        self.r.successors({"c": "x", "d": None})  # x: no row, no entry
        self.assertEqual(self.r.classify(), ([], ["c"]))
        self.r.successors({"c": "d", "d": "c"})
        self.assertEqual(self.r.classify(), ([], ["c", "d"]), "a loop is lost")

    def test_resolved_ids_leave_the_list(self):
        self.r.registry(["a", "b", "c"])
        self.r.successors({"d": "a"})
        self.assertIsNone(self.r.commit()[1])
        self.assertNotIn("d", json.loads(self.r.git("show", f"HEAD:{freeze.SHIPPED}")))

    def test_forced_freeze_then_normal_one_still_refuses(self):
        self.r.registry(["a", "b", "c"])
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "parked"})
        self.assertIsNone(self.r.commit()[1])  # HEAD drops d
        self.assertTrue(self.r.freeze(force=True).is_dir())  # the newest freeze lacks d too
        self.assertNotIn("d", freeze.registry_rows([freeze.git_json(self.r.p, "HEAD", "app/src/game/registry.json")]))
        with self.assertRaises(SystemExit) as x:
            self.r.freeze()
        self.assertIn("D (d)", str(x.exception.code))

    def test_unreadable_list_refuses(self):
        self.r.registry(["a", "b", "c"])
        self.r.successors({"d": "a"})
        (self.r.p / freeze.SHIPPED).unlink()
        self.assertIsNone(self.r.classify())
        self.assertEqual(self.r.commit()[0], "not committed")
        with self.assertRaises(SystemExit):
            self.r.freeze()

    def test_default_scan_skips_pending_ids(self):
        self.r.registry(["a", "b"])
        self.r.plan({"a": "shipped", "b": "shipped", "c": "built", "d": "shipped"})
        self.r.write("data/packs/outlines.json", {"q": 1, "zones": {"a": [[-1, -1, 2, 0, 0, 2, -2, 0]], "b": [[0, -1, 2, 0, 0, 2, -2, 0]]}})
        argv = ["zone_successors.py", "--dry", "--registry", str(self.r.p / "app/src/game/registry.json"),
                "--outlines", str(self.r.p / "data/packs/outlines.json"), "--out", str(self.r.p / "app/src/game/zone-successors.json")]
        out = io.StringIO()
        with mock.patch.object(zone_successors, "ROOT", self.r.p), mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            zone_successors.main()
        self.assertIn("d (D) -> ", out.getvalue())
        self.assertNotIn("c (C)", out.getvalue())


if __name__ == "__main__":
    unittest.main()
