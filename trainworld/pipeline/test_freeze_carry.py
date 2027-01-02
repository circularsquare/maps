"""T-5705 S1: zones ever shipped are remembered in git (pipeline/zones_shipped.json); a commit or freeze refuses only a
lost zone. S2: only a publishable freeze ships. S3: a freeze carries a pending zone's last frozen files.
On a scratch git root: python -I trainworld/pipeline/test_freeze_carry.py"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import country_arcs  # noqa: E402
import freeze  # noqa: E402
import run_commit  # noqa: E402
import zone_successors  # noqa: E402
from test_attraction_shares import put_zone, sight  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def city(zid, x):
    return {"id": zid, "name": zid.upper(), "place": x, "origin": {"lon": x, "lat": 0.0}, "center": [x, 0.0]}


def make_drives(ids):
    b = bytearray(b"TWD1") + struct.pack("<I", len(ids))
    for z in ids:
        enc = z.encode("utf-8")
        b += struct.pack("<B", len(enc)) + enc
    b += struct.pack(f"<{len(ids)}H", *([0] * len(ids))) + struct.pack("<I", 0)
    # an index of an empty market-zones.bin
    return bytes(b + struct.pack(f"<I{2 * len(ids)}II", 0, *[0] * (2 * len(ids)), 0) + hashlib.sha256(b"").digest())


class Root:
    """A maps-shaped git repo on master (trainworld/ in it, as snap8800 reads commits): zones a..d registered and
    committed, each with its five pack files."""

    def __init__(self, tmp, case):
        self.p = Path(tmp) / "trainworld"
        website = mock.patch.object(freeze, "WEBSITE", Path(tmp) / "website")
        website.start()
        case.addCleanup(website.stop)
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
        subprocess.run(["git", "-C", str(tmp), "init", "-q", "-b", "master"], check=True, creationflags=NO_WINDOW)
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
        order = [z for z in "abcdefgh" if z in ids]
        self.write("app/src/game/registry.json", {"market": {"rule": {"border_table": {"GB": "0"}}},
                                                  "cities": [city(z, i) for i, z in enumerate("abcdefgh") if z in ids]})
        self.write("app/src/game/market-rows.json", {z: {"zone": z, "place": i, "zones": 0, "lon": i, "lat": 0.0,
                                                         "country": "GB", "near_open": 1, "fx": 1, "tx": 1}
                                                     for i, z in enumerate("abcdefgh") if z in ids})
        for i, z in enumerate("abcdefgh"):
            if z not in ids:
                continue
            for x in freeze.ZONE_FILES:
                body = json.dumps({"zone": z, "place": i, "zones": []}) if x == ".market.json" else "{}"
                (self.p / "data/packs" / (z + x)).write_text(body, encoding="utf-8")
        (self.p / "data/packs/market-drives.bin").write_bytes(make_drives(order))
        (self.p / "data/packs/market-zones.bin").write_bytes(b"")

    def plan(self, rows):
        self.write("pipeline/world_plan.json", {"metros": [{"id": z, "status": s, "units": {"u": 1}} for z, s in rows.items()]})

    def successors(self, table):
        self.write("app/src/game/zone-successors.json", table)

    def commit(self, force=False):
        return run_commit.commit(self.p, "test", force=force, say=lambda m: None)

    def sync(self, force=False):
        return run_commit.sync(self.p, "test", force=force, say=lambda m: None)

    def freeze(self, force=False):
        """Renamed to a stamp of its own in order, as freezes a test makes can share a second."""
        with contextlib.redirect_stdout(io.StringIO()):
            path = freeze.freeze(self.p, "test", force=force, locked=True)
        self.made = getattr(self, "made", 0) + 1
        return path.rename(path.parent / f"2001{self.made:04d}-000000")

    def have(self):
        return {c["id"] for c in self.read("app/src/game/registry.json")["cities"]}

    def classify(self):
        return freeze.classify(self.have(), self.p, freeze.baseline(self.p))


class CountryArcs(unittest.TestCase):
    def test_a_freeze_makes_the_table_of_trips_between_countries(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Root(tmp, self)
            reg, rows = r.read("app/src/game/registry.json"), r.read("app/src/game/market-rows.json")
            reg["market"]["rule"] = {"A": 1, "onset_km": [25, 50], "d0_km": 50, "tail_onset_km": [400, 800], "near_km": 250, "near_abroad": 1,
                                     "domestic_fall": 1, "border_table": {"FR": "0 0.5", "GB": "0.5 0"}}
            reg["cities"][0]["country"] = "FR"
            for c in reg["cities"][1:]:
                c["country"] = "GB"
            # a and b are 111 km apart, 50 trips each way
            rows["a"].update(country="FR", g=1, a=1, pop=10, near=[[1, 50]], commute=[[1, 7]])
            rows["b"].update(g=1, a=1, pop=10, near=[[0, 50]])
            r.write("app/src/game/registry.json", reg)
            r.write("app/src/game/market-rows.json", rows)
            r.write("data/packs/outlines.json", {"q": 1, "zones": {"a": [[0, 0, 1, 0, 0, 1, -1, 0]]}})
            r.write("app/src/game/country-arcs.json", "older")
            with mock.patch("realms.countries_ne", return_value={}):
                path = r.freeze()
            self.assertEqual(r.read("app/src/game/country-arcs.json"), "older")
            got = json.loads((path / "game/country-arcs.json").read_text(encoding="utf-8"))
            self.assertEqual(got["pairs"], [["FR|GB", 100, 7, 0.5]])
            self.assertEqual([c[0] for c in got["countries"]], ["FR", "GB"])
            self.assertIn(1, got["grid"]["runs"][::2])
            self.assertNotIn("regions", got, "no hotel file in this root")
            self.assertIn("game/country-arcs.json", json.loads((path / "manifest.json").read_text(encoding="utf-8"))["files"])
            self.assertEqual(freeze.check(path), [])

    def test_hotels_by_region_and_town(self):
        # two squares side by side, the first with a hole; c is alone in its country
        outlines = {"q": 10, "zones": {"a": [[0, 0, 10, 0, 0, 10, -10, 0], [4, 4, 2, 0, 0, 2, -2, 0]], "b": [[10, 0, 10, 0, 0, 10, -10, 0]],
                                       "c": [[50, 0, 10, 0, 0, 10, -10, 0]]}}
        cells = [[0.95, 0.5, 900], [1.11, 0.5, 300], [0.5, 0.5, 5000], [1.8, 0.5, 900], [5.5, 0.5, 9000]]
        got = country_arcs.regions({"a": {"country": "FR"}, "b": {"country": "FR"}, "c": {"country": "GB"}}, outlines, cells)
        self.assertEqual(got, {"FR": {"a": [900, [0.99, 0.5, 1200]], "b": [1200]}})

    def test_no_older_table_comes_along(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Root(tmp, self)
            r.write("app/src/game/country-arcs.json", "older")
            path = r.freeze()  # one country
            self.assertFalse((path / "game/country-arcs.json").exists())
            self.assertNotIn("game/country-arcs.json", json.loads((path / "manifest.json").read_text(encoding="utf-8"))["files"])
            with mock.patch("country_arcs.table", side_effect=ValueError("no table")), self.assertRaises(ValueError):
                r.freeze()
            self.assertEqual([p.name for p in path.parent.iterdir() if p.is_dir()], [path.name])


class AttractionShares(unittest.TestCase):
    def put(self, r, east):
        """Each zone's one home, `east` km from sight 7, and a list with older shares."""
        rows, reg = [sight(7, 0), sight(8, 50)], r.read("app/src/game/registry.json")
        for c, x in zip(reg["cities"], east):
            c.update({k: v for k, v in put_zone(r.p / "data/packs", c["id"], [(x, 100, 10)]).items() if k != "id"})
        r.write("app/src/game/registry.json", reg)
        r.write("pipeline/borders.json", {"national": {}})
        r.write("pipeline/border_pairs.json", {"pairs": []})
        r.write("app/src/game/attractions.json", {"rows": rows, "shares": {"8": ["d", 1000]}})
        return rows

    def test_a_forced_freeze_shares_among_the_zones_it_holds(self):
        for lost in ("c.bin", "c.boundary.geojson"):
            with self.subTest(lost=lost), tempfile.TemporaryDirectory() as tmp:
                r = Root(tmp, self)
                self.put(r, (-1, 1, 1, 500))
                (r.p / "data/packs" / lost).unlink()
                with self.assertRaisesRegex(SystemExit, lost):
                    r.freeze()
                self.assertEqual(freeze.freezes(r.p), [])
                path = r.freeze(force=True)
                self.assertEqual(json.loads((path / "game/attractions.json").read_text(encoding="utf-8"))["shares"], {"7": ["a", 500, "b", 500]})
                self.assertFalse(freeze.read_manifest(path)["publishable"])

    def test_a_freeze_shares_out_the_visitors_of_its_own_list(self):
        game = "app/src/game/attractions.json"
        with tempfile.TemporaryDirectory() as tmp:
            r = Root(tmp, self)
            rows = self.put(r, (-1, 1, 400, 500))
            path = r.freeze()
            self.assertEqual(json.loads((path / "game/attractions.json").read_text(encoding="utf-8")),
                             {"rows": rows, "shares": {"7": ["a", 500, "b", 500]}})
            self.assertEqual((r.p / game).read_bytes(), (path / "game/attractions.json").read_bytes())
            self.assertIn("game/attractions.json", json.loads((path / "manifest.json").read_text(encoding="utf-8"))["files"])
            self.assertEqual(freeze.check(path), [])
            with mock.patch("attraction_shares.shares", side_effect=ValueError("no shares")), self.assertRaises(ValueError):
                r.freeze()
            self.assertEqual([p.name for p in path.parent.iterdir() if p.is_dir()], [path.name])


def carried_by(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))["carried"]


class FreezeBaseline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = Root(self.tmp.name, self)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pending_row_passes_freeze_and_sync_carries_it(self):
        self.r.registry(["a", "b", "c"])  # d's rebuild unregistered it
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "built"})
        self.assertEqual(self.r.classify(), (["d"], []))
        # T-5896: committing before a freeze commits only pipeline files, never working registry.json
        what, problem = self.r.commit()
        self.assertIsNone(problem, what)
        self.assertIn('"d"', self.r.git("show", "HEAD:./app/src/game/registry.json"))
        carried = carried_by(self.r.freeze())
        self.assertEqual(carried["d"]["status"], "built")
        self.assertFalse(carried["d"]["files"], "in no freeze before, so a record only")
        what, problem = self.r.sync()
        self.assertIsNone(problem, what)
        self.assertTrue(what.startswith("synced"), what)
        self.assertNotIn('"d"', self.r.git("show", "HEAD:./app/src/game/registry.json"))
        self.assertIn("d", json.loads(self.r.git("show", f"HEAD:./{freeze.SHIPPED}")), "the git list keeps the id HEAD dropped")

    def test_lost_refuses_freeze_and_leaves_head_untouched(self):
        self.r.registry(["a", "b", "c"])  # d's row says shipped: plan and registry disagree
        self.assertEqual(self.r.classify(), ([], ["d"]))
        with self.assertRaises(SystemExit):
            self.r.freeze()
        what, problem = self.r.commit()
        self.assertIsNone(problem, what)
        self.assertIn('"d"', self.r.git("show", "HEAD:./app/src/game/registry.json"), "no freeze -> HEAD keeps d")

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
        self.r.freeze()
        self.assertIsNone(self.r.sync()[1])
        self.assertNotIn("d", json.loads(self.r.git("show", f"HEAD:./{freeze.SHIPPED}")))

    def test_forced_freeze_then_normal_one_still_carries(self):
        self.r.registry(["a", "b", "c"])
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "parked"})
        self.assertIn("d", carried_by(self.r.freeze(force=True)))  # the newest freeze's registry lacks d too
        self.assertIsNone(self.r.sync()[1])  # HEAD drops d
        self.assertNotIn("d", freeze.registry_rows([freeze.git_json(self.r.p, "HEAD", "app/src/game/registry.json")]))
        self.assertEqual(list(carried_by(self.r.freeze())), ["d"])

    def test_unreadable_list_refuses(self):
        self.r.registry(["a", "b", "c"])
        self.r.successors({"d": "a"})
        self.r.freeze()  # freeze exists before zones_shipped.json disappears
        (self.r.p / freeze.SHIPPED).unlink()
        self.assertIsNone(self.r.classify())
        self.assertEqual(self.r.sync()[0], "not synced")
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


class Scratch(unittest.TestCase):
    """A root whose zones have game json entries and a drives table, so a complete freeze is publishable."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.r = Root(self.tmp.name, self)

    def tearDown(self):
        self.tmp.cleanup()

    def inside(self, *paths):
        for p in paths:
            self.assertTrue(Path(p).resolve().is_relative_to(Path(self.tmp.name).resolve()), p)

    def frozen(self, force=False, **extra):
        path = self.r.freeze(force=force)
        self.inside(path)
        if extra:
            man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            (path / "manifest.json").write_text(json.dumps({**man, **extra}), encoding="utf-8")
        return path

    def refused_build(self, path):
        tree, out = self.r.p / "tree", self.r.p / "out"
        self.inside(path, tree, out)
        with self.assertRaises(SystemExit) as x:
            freeze.build(path, tree, out)
        self.assertFalse(out.exists())
        return str(x.exception.code)


class Publishable(Scratch):
    """S2 (A1): only a freeze carrying nothing, lacking nothing and holding the drives table ships."""

    def test_complete_freeze_is_publishable(self):
        path = self.frozen()
        self.assertEqual(freeze.publishable_at(path), [])
        self.assertTrue(json.loads((path / "manifest.json").read_text(encoding="utf-8"))["publishable"])

    def test_held_freeze_keeps_its_own_verdict(self):
        held = {"IT": ["between"]}
        with mock.patch.object(freeze.fit_board, "measure_stale", return_value=held):
            path = self.frozen()
        self.assertEqual(freeze.read_manifest(path)["fit_held"], held)
        self.assertFalse(freeze.read_manifest(path)["publishable"])
        self.assertIn("IT held by the fit board", self.refused_build(path))
        self.assertEqual(freeze.publishable_at(self.frozen()), [])

    def test_forced_live_freeze_keeps_board_unchanged(self):
        rows = [dict(state="live", country="IT", error="broken pack", live={})]
        freeze.fit_board.save(self.r.p, rows)
        with mock.patch.object(freeze, "live_runs", return_value=["batch-other"]), \
                mock.patch.object(freeze.fit_board, "measure_stale") as measure:
            path = freeze.freeze(self.r.p, force=True)
        measure.assert_not_called()
        self.assertEqual(freeze.read_manifest(path)["fit_held"], {"IT": ["broken pack"]})
        self.assertFalse(freeze.read_manifest(path)["publishable"])

    def test_carried_zones_named_in_words(self):
        carried = {"tas": {"name": "Tashkent", "country": "UZ", "status": "built"},
                   "srv": {"name": "Samarkand", "country": "UZ", "status": "built"},
                   "ang": {"name": "Angeles", "country": "PH", "status": "parked"}}
        msg = self.refused_build(self.frozen(carried=carried))
        self.assertIn("not publishable: Angeles in PH is parked; Samarkand and 1 more in UZ are being rebuilt", msg)

    def test_missing_files_refuse(self):
        (self.r.p / "data/packs/c.market.json").unlink()
        path = self.frozen(force=True)
        self.assertFalse(json.loads((path / "manifest.json").read_text(encoding="utf-8"))["publishable"])
        self.assertIn("C lacks c.market.json", self.refused_build(path))

    def test_no_drives_refuses_and_old_freezes_count_by_files(self):
        (self.r.p / "data/packs/market-drives.bin").unlink()
        path = self.frozen(force=True, publishable=None, pack_mismatch=[])  # a pre-S2 manifest: no `carried`, the field ignored
        self.assertEqual(freeze.publishable_at(path), ["it has no intercity drive table (market-drives.bin)"])
        self.assertIn("no intercity drive table", self.refused_build(path))

    def test_a_table_that_indexes_the_zones_file_freezes_only_with_it(self):
        packs = self.r.p / "data/packs"
        (packs / "market-zones.bin").unlink()
        with self.assertRaisesRegex(SystemExit, "market-zones.bin is missing"):
            self.frozen()
        self.assertIn("market-zones.bin is missing", " ".join(freeze.publishable_at(self.frozen(force=True))))
        (packs / "market-zones.bin").write_bytes(b"")
        path = self.frozen()
        self.assertEqual((path / "packs/market-zones.bin").read_bytes(), b"")
        self.assertEqual(freeze.publishable_at(path), [])

    def test_forced_freeze_records_dropped_zones_and_is_refused(self):
        self.r.registry(["a", "b", "c"])  # d's row says shipped: lost
        self.r.write("pipeline/world_plan.json", {"metros": [{"id": z, "status": "shipped", "units": {"u": 1}} for z in "abc"]
                     + [{"id": "d", "name": "D", "iso2": "IQ", "status": "shipped", "units": {"u": 1}}]})
        path = self.frozen(force=True)
        man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((man["dropped"], man["carried"]), ({"d": {"name": "D", "country": "IQ", "status": "lost"}}, {}))
        self.assertFalse(man["publishable"])
        self.assertIn("not publishable: D in IQ is gone with no successor", self.refused_build(path))

    def pre_s2(self, path):
        """The manifest as a freeze made before freezes recorded what they lack left it."""
        man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        for k in ("dropped", "unchecked", "publishable", "carried"):
            del man[k]
        (path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")

    def ship_later(self, zid):
        """A newer zone registered and committed after every freeze (committer date far ahead, so --until never picks it)."""
        self.r.registry(["a", "b", "c", "d", zid])
        freeze.write_shipped(self.r.p, freeze.registry_rows([self.r.read("app/src/game/registry.json")]))
        self.r.git("add", "-A")
        subprocess.run(["git", "-C", str(self.r.p), "commit", "-q", "-m", "later", "--date", "2090-01-01T00:00:00"], check=True,
                       env={**os.environ, "GIT_COMMITTER_DATE": "2090-01-01T00:00:00"}, creationflags=NO_WINDOW)

    def test_old_forced_freeze_without_record_is_judged_as_of_its_commit(self):
        self.r.registry(["a", "b", "c"])
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "parked"})
        self.assertIsNone(self.r.commit()[1])  # HEAD drops d; zones_shipped.json keeps it
        path = self.frozen(force=True)
        self.pre_s2(path)
        self.r.plan({z: "shipped" for z in "abcd"})  # today's plan no longer says parked: the freeze's time does
        self.assertEqual(freeze.publishable_at(path), ["D is parked"])

    def test_complete_freeze_stays_publishable_after_a_newer_zone_ships(self):
        old = self.frozen()
        self.pre_s2(old)
        old = old.rename(old.parent / "20000101-000000")  # the next freeze may come in the same second
        self.inside(old)
        recorded = self.frozen()
        self.ship_later("e")
        self.assertEqual(freeze.publishable_at(old), [])
        self.assertEqual(freeze.publishable_at(recorded), [])

    def test_deploy_skip_data_checks_drives_on_r2(self):
        path = self.frozen()
        d = self.dist({"freeze": str(path), "stamp": path.name, "app": str(self.r.p / "app"), "corridors": {}})
        deploy = self.deploy()
        on_r2 = {z + x for z in "abcd" for x in freeze.ZONE_FILES} | {"outlines.json"}
        with mock.patch.object(deploy, "r2_files", lambda v: on_r2):
            problems = deploy.preflight(str(d), allow_dirty=True, r2_version="v-test")[0]
        self.assertTrue(any("market-drives.bin" in p for p in problems), problems)

    def test_deploy_refuses_a_rotated_freeze_without_crashing(self):
        gone = self.r.p / "data/frozen/20000101-000000"
        d = self.dist({"freeze": str(gone), "stamp": gone.name, "app": str(self.r.p / "app"), "corridors": {"sha256": "x"}})
        problems = self.deploy().preflight(str(d), allow_dirty=True)[0]
        self.assertEqual(len(problems), 1)
        self.assertIn("freeze 20000101-000000 is gone", problems[0])

    def deploy(self):
        if "web_wrap" not in sys.modules:  # religiondots/ is beside the main tree only
            sys.modules["web_wrap"] = type(sys)("web_wrap")
        sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
        import deploy
        root = mock.patch.dict(os.environ, TW_TEST_ROOT=self.tmp.name)  # preflight asks for master's test record
        root.start()
        self.addCleanup(root.stop)
        return deploy

    def dist(self, frozen=None):
        d = self.r.p / "dist"
        self.inside(d)
        (d / "packs").mkdir(parents=True)
        (d / "assets").mkdir()
        (d / "index.html").write_text("", encoding="utf-8")
        if frozen:
            (d / "frozen.json").write_text(json.dumps(frozen), encoding="utf-8")
        return d

    def test_upload_record_failure_warns_and_returns(self):
        deploy = self.deploy()
        frozen = {"stamp": "20261212-230124", "freeze": str(self.r.p / "gone")}
        for error in (PermissionError("busy"), ValueError("bad manifest")):
            with mock.patch.object(freeze, "mark_uploaded", side_effect=error), contextlib.redirect_stdout(io.StringIO()) as out:
                deploy.record_upload(frozen, "2026-12-13b")
            self.assertIn(str(error), out.getvalue())
            self.assertIn("python -I trainworld/pipeline/freeze.py uploaded 20261212-230124 2026-12-13b", out.getvalue())

    def test_site_copy_leaves_freeze_paths_private(self):
        deploy = self.deploy()
        dist = self.dist({"freeze": "private"})
        (dist / "build.json").write_text(json.dumps({"build": "mxmiadc0"}), encoding="utf-8")
        (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
        (dist / "index.html").write_text('<meta charset="utf-8" />', encoding="utf-8")
        dest = self.r.p / "site"
        dest.mkdir()
        stale = dest / "frozen.json"
        stale.write_text("old", encoding="utf-8")
        deploy.copy_site(dist, dest, "https://data.example/2026-12-13/", dry=True)
        self.assertEqual(stale.read_text(encoding="utf-8"), "old")
        self.assertFalse((dest / "favicon.svg").exists())
        with mock.patch.object(deploy.web_wrap, "existing_front_matter", return_value=None, create=True):
            deploy.copy_site(dist, dest, "https://data.example/2026-12-13/", False)
        self.assertEqual((dest / "favicon.svg").read_text(encoding="utf-8"), "<svg/>")
        self.assertFalse(stale.exists())
        self.assertTrue((dist / "frozen.json").exists())

    def test_deploy_refuses_a_check_build_even_on_a_publishable_freeze(self):
        path = self.frozen()
        self.assertFalse(freeze.publishable_at(path))
        d = self.dist({"check": True, "freeze": str(path), "stamp": path.name, "app": str(self.r.p / "app")})
        problems = self.deploy().preflight(str(d), allow_dirty=True)[0]
        self.assertIn("cannot deploy a check build", problems[0])

    def test_missing_corridor_asset_leaves_check_build_undeployable(self):
        path, out = self.frozen(), self.dist()
        app = self.r.p / "app"
        vite = app / "node_modules/vite/bin/vite.js"
        vite.parent.mkdir(parents=True)
        vite.touch()

        def run(args, **kwargs):
            if "node" == args[0] and "--need-drives" in args:
                corridor = app / "src/game/market-corridors.bin"
                corridor.write_bytes(b"corridor")
                os.utime(corridor, (2_000_000_000, 2_000_000_000))
            return subprocess.CompletedProcess(args, 0, stdout="")

        with mock.patch.object(subprocess, "run", run), mock.patch.object(freeze.progress, "run_child", run), \
                self.assertRaisesRegex(SystemExit, "no copy of the corridor"):
            freeze.build(path, self.r.p.parent, out, for_check=True)
        self.assertIn("cannot deploy a check build", self.deploy().preflight(str(out), allow_dirty=True)[0][0])

    def _build_stubs(self, corridor_js, vite_js):
        tree = self.r.p.parent
        for rel, body in (
            ("trainworld/tools/snap_wasm.py", "print('wasm ok')\n"),
            ("trainworld/pipeline/realnet.py",
             "import pathlib, sys\n"
             "assert all(pathlib.Path(a).is_absolute() for a in sys.argv[2:4]), sys.argv\n"
             "pathlib.Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)\n"),
            ("trainworld/tools/corridor_file.mjs", corridor_js),
            ("trainworld/app/node_modules/vite/bin/vite.js", vite_js),
        ):
            f = tree / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(body, encoding="utf-8")
        return tree

    def test_build_resolves_relative_paths_and_shows_corridor_stderr(self):
        path = self.frozen()
        tree = self._build_stubs(
            "import path from 'node:path';\n"
            "console.error('drives=' + process.env.TW_MARKET_DRIVES);\n"
            "console.error('corridor boom: bad drives');\n"
            "if (!path.isAbsolute(process.env.TW_MARKET_DRIVES)) process.exit(2);\n"
            "process.exit(1);\n",
            "",
        )
        old_cwd = os.getcwd()
        rel_tree = Path(tree.name)
        rel_path = Path(os.path.relpath(path, tree.parent))
        rel_out = rel_tree / "rel-out/dist"
        try:
            os.chdir(tree.parent)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as x:
                freeze.build(rel_path, rel_tree, rel_out)
        finally:
            os.chdir(old_cwd)
        msg = str(x.exception.code)
        self.assertIn("corridor_file.mjs failed (1)", msg)
        self.assertIn("corridor boom: bad drives", msg)
        self.assertIn(f"drives={path.resolve() / 'packs/market-drives.bin'}", msg)
        self.assertNotIn("MODULE_NOT_FOUND", msg)

    def test_build_step_failure_shows_output_tail_and_marks_check_dist(self):
        path = self.frozen()
        out = self.r.p / "rel-check/dist"
        tree = self._build_stubs(
            "import fs from 'node:fs';\n"
            "import path from 'node:path';\n"
            "const target = path.join(process.cwd(), 'src/game/market-corridors.bin');\n"
            "fs.writeFileSync(target, 'corridor');\n"
            "fs.utimesSync(target, 2000000000, 2000000000);\n",
            "const fs = require('node:fs');\n"
            "const path = require('node:path');\n"
            "const outDir = process.argv[process.argv.indexOf('--outDir') + 1];\n"
            "if (!path.isAbsolute(outDir) || !path.isAbsolute(process.env.TW_PACKS)) process.exit(3);\n"
            "fs.mkdirSync(outDir, { recursive: true });\n"
            "console.error('vite-early-line');\n"
            "for (let i = 0; i < 30; i++) console.error('vite-line-' + i);\n"
            "console.error('vite-final-error');\n"
            "process.exit(1);\n",
        )
        old_cwd = os.getcwd()
        rel_tree = Path(tree.name)
        rel_path = Path(os.path.relpath(path, tree.parent))
        rel_out = Path(os.path.relpath(out, tree.parent))
        try:
            os.chdir(tree.parent)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as x:
                freeze.build(rel_path, rel_tree, rel_out, for_check=True)
        finally:
            os.chdir(old_cwd)
        msg = str(x.exception.code)
        self.assertIn("vite build failed (1)", msg)
        self.assertIn("vite-final-error", msg)
        self.assertNotIn("vite-early-line", msg)
        self.assertEqual(json.loads((out / "frozen.json").read_text(encoding="utf-8")), {"check": True})

    def test_every_build_links_its_packs_and_only_a_check_build_tells_vite_so(self):
        """docs/orchestrator/publish.md "Publishing the game"."""
        path = self.frozen()
        tree = self._build_stubs(
            "import fs from 'node:fs';\n"
            "fs.writeFileSync('src/game/market-corridors.bin', 'corridor');\n"
            "fs.utimesSync('src/game/market-corridors.bin', 2000000000, 2000000000);\n",
            "const out = process.argv[process.argv.indexOf('--outDir') + 1];\n"
            "const set = process.env.TW_CHECK_BUILD;\n"
            "console.error('check build: ' + (set === undefined ? 'no' : set === out ? 'yes' : set));\n"
            "console.error('links: ' + process.env.TW_LINK_PACKS);\n"
            "process.exit(1);\n",
        )
        (tree / "trainworld/app/src/game").mkdir(parents=True, exist_ok=True)
        for for_check, said in ((True, "check build: yes"), (False, "check build: no")):
            with mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(SystemExit) as x:
                os.environ.pop("TW_CHECK_BUILD", None)
                os.environ.pop("TW_LINK_PACKS", None)
                freeze.build(path, tree, self.r.p / "env-check/dist", for_check=for_check)
            self.assertIn(said, str(x.exception.code))
            self.assertIn("links: 1", str(x.exception.code))

    def test_a_release_build_holds_no_map_and_a_failed_one_neither(self):
        """T-8743: docs/code-map.md "Build"."""
        path = self.frozen()
        store = self.r.p / "release-maps"
        for status in (0, 1):
            tree = self._build_stubs(
                "import fs from 'node:fs';\n"
                "fs.writeFileSync('src/game/market-corridors.bin', 'corridor');\n"
                "fs.utimesSync('src/game/market-corridors.bin', 2000000000, 2000000000);\n",
                "const fs = require('node:fs');\n"
                "if (!process.argv.join(' ').includes('--sourcemap hidden')) process.exit(4);\n"
                "const out = process.argv[process.argv.indexOf('--outDir') + 1];\n"
                "fs.mkdirSync(out + '/assets', { recursive: true });\n"
                "fs.writeFileSync(out + '/build.json', JSON.stringify({ build: 'mzzzzzzz' }));\n"
                "fs.writeFileSync(out + '/assets/market-corridors.bin', 'corridor');\n"
                "fs.writeFileSync(out + '/assets/a-1.js', 'f()');\n"
                "fs.writeFileSync(out + '/assets/a-1.js.map', '{}');\n"
                f"process.exit({status});\n",
            )
            (tree / "trainworld/app/src/game").mkdir(parents=True, exist_ok=True)
            out = self.r.p / f"release{status}/dist"
            with mock.patch.object(freeze, "RELEASE_MAPS", str(store)), contextlib.redirect_stdout(io.StringIO()):
                if status:
                    with self.assertRaisesRegex(SystemExit, r"vite build failed \(1\)"):
                        freeze.build(path, tree, out)
                else:
                    freeze.build(path, tree, out)
            self.assertTrue((out / "assets/a-1.js").is_file())
            self.assertEqual(list(out.rglob("*.map")), [])
        self.assertTrue((store / "mzzzzzzz/assets/a-1.js.map").is_file())

    def test_deploy_refuses_a_build_with_a_source_map_and_stages_nothing(self):
        """T-8743: docs/code-map.md "Build"."""
        d, stage = self.dist(), self.r.p / "stage"
        (d / "assets/a-1.js.map").write_text("{}", encoding="utf-8")
        (d / "b.js.map").write_text("{}", encoding="utf-8")
        self.r.registry(["a"])
        app = self.r.p / "app"
        self.inside(app)
        deploy = self.deploy()
        with mock.patch.object(sys, "argv", ["deploy.py", "--dist", str(d), "--app", str(app), "--stage", str(stage)]), \
                contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            deploy.main()
        self.assertIn("never published: assets/a-1.js.map, b.js.map", out.getvalue())
        self.assertFalse(stage.exists())

    def test_deploy_refuses_a_freeze_not_publishable(self):
        path = self.frozen(carried={"ang": {"name": "Angeles", "country": "PH", "status": "parked"}})
        d = self.dist({"freeze": str(path), "stamp": path.name, "app": str(self.r.p / "app"), "corridors": {}})
        problems = self.deploy().preflight(str(d), allow_dirty=True)[0]
        self.assertIn(f"freeze {path.name} is not publishable: Angeles in PH is parked. Build the newest publishable one "
                      f"(freeze.py list)", problems)

    def test_deploy_refuses_live_data_lacking_a_pending_zone(self):
        self.r.registry(["a", "b", "c"])
        self.r.write("pipeline/world_plan.json", {"metros": [{"id": z, "status": "shipped", "units": {"u": 1}} for z in "abc"]
                     + [{"id": "d", "name": "D", "iso2": "IQ", "status": "built", "units": {"u": 1}}]})
        app = self.r.p / "app"
        self.inside(app)
        problems = self.deploy().preflight(str(self.dist()), allow_dirty=True, app=str(app))[0]
        self.assertTrue(any(p.startswith("the build's registry lacks zones once shipped: D in IQ is being rebuilt") for p in problems), problems)
        self.assertTrue(any("passed the full Rust tests" in p for p in problems), problems)
        self.r.registry(["a", "b", "c", "d"])
        problems = self.deploy().preflight(str(self.r.p / "dist"), allow_dirty=True, app=str(app))[0]
        self.assertFalse(any("once shipped" in p for p in problems), problems)

    def test_deploy_skip_data_without_freeze_checks_r2_not_shipped(self):
        # Hotfix tree without frozen.json or pipeline/zones_shipped.json: --skip-data checks R2 instead.
        (self.r.p / "pipeline/zones_shipped.json").unlink()
        self.r.registry(["a", "b"])
        app = self.r.p / "app"
        self.inside(app)
        d = self.dist()
        deploy = self.deploy()
        on_r2 = {z + x for z in "ab" for x in freeze.ZONE_FILES} | {"outlines.json", "market-drives.bin", "market-zones.bin"}
        served = mock.patch.object(deploy, "served_zones_index", lambda base: {})
        served.start()
        self.addCleanup(served.stop)
        with mock.patch.object(deploy, "r2_files", lambda v: on_r2):
            problems = deploy.preflight(str(d), allow_dirty=True, app=str(app), r2_version="v-test")[0]
        self.assertFalse(any("zones_shipped" in p or "once shipped" in p or "on R2" in p for p in problems), problems)
        with mock.patch.object(deploy, "r2_files", lambda v: on_r2 - {"b.bin"}):
            problems = deploy.preflight(str(d), allow_dirty=True, app=str(app), r2_version="v-test")[0]
        self.assertTrue(any("b.bin" in p and "on R2 at v-test" in p for p in problems), problems)
        problems = deploy.preflight(str(d), allow_dirty=True, app=str(app))[0]
        self.assertTrue(any("zones_shipped.json" in p for p in problems), problems)

    def test_deploy_skip_data_needs_the_zones_file_the_served_drives_table_indexes(self):
        self.r.registry(["a", "b"])
        app = self.r.p / "app"
        self.inside(app)
        d = self.dist()
        deploy = self.deploy()
        on_r2 = {z + x for z in "ab" for x in freeze.ZONE_FILES} | {"outlines.json", "market-drives.bin"}
        # (the served table's index, the served files, refused)
        for index, live, refused in (({"a": (0, 9)}, on_r2, True), ({"a": (0, 9)}, on_r2 | {"market-zones.bin"}, False)):
            with self.subTest(refused=refused), mock.patch.object(deploy, "r2_files", lambda v: live), \
                    mock.patch.object(deploy, "served_zones_index", lambda base: index):
                problems = deploy.preflight(str(d), allow_dirty=True, app=str(app), r2_version="v-test")[0]
                self.assertEqual(any("market-zones.bin" in p for p in problems), refused, problems)


class Carry(Scratch):
    """S3: a freeze carries a pending zone's last frozen files and entries beside the working state."""

    def setUp(self):
        super().setUp()
        (self.r.p / "data/packs/d.json").write_text('{"v": "shipped"}', encoding="utf-8")
        self.first = self.frozen()
        self.r.registry(["a", "b", "c"])  # d parked: unregistered, its pack rebuilt in place
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "parked"})
        new = self.r.p / "data/packs/d.json.part"
        new.write_text('{"v": "rebuilt"}', encoding="utf-8")
        os.replace(new, self.r.p / "data/packs/d.json")  # as every pipeline writer does

    def test_carried_across_freezes_outliving_the_one_it_came_from(self):
        ino = (self.first / "packs/d.json").stat().st_ino
        second = self.frozen()
        self.assertNotIn("d", freeze.changed_zones(self.first, second))
        since = json.loads((second / "manifest.json").read_text(encoding="utf-8"))["made"]
        last = [self.frozen() for _ in range(freeze.KEEP)][-1]
        self.assertFalse(second.exists(), "rotated out")
        self.assertTrue(self.first.exists(), "the newest publishable freeze stays")
        self.assertEqual(len(freeze.freezes(self.r.p)), freeze.KEEP + 1)
        carried = carried_by(last)
        self.assertEqual(list(carried), ["d"])
        self.assertEqual((carried["d"]["files"], carried["d"]["since"]), (True, since))
        self.assertEqual(sorted(p.name for p in (last / "carried").iterdir()), sorted(["d" + x for x in freeze.ZONE_FILES] + ["entries.json"]))
        self.assertEqual(((last / "carried/d.json").stat().st_ino, (last / "carried/d.json").read_text(encoding="utf-8")), (ino, '{"v": "shipped"}'))
        self.assertEqual(freeze.check(last), [])
        entries = freeze.game_entries(last)
        self.assertEqual((entries["market-rows.json"]["d"]["zone"], entries["registry.json"]["d"]["name"]), ("d", "D"))
        self.assertNotIn('"d"', (last / "game/registry.json").read_text(encoding="utf-8"), "nothing carried is in the working state")
        self.assertIn("d", freeze.baseline(self.r.p))

    def test_seed_shipped_keeps_carried_zones(self):
        self.assertIsNone(self.r.commit()[1])  # HEAD drops d
        self.frozen()
        shutil.rmtree(self.first)  # its only clean source gone: d is in the carrying freeze alone
        (self.r.p / freeze.SHIPPED).unlink()
        self.assertIn("d", freeze.seed_shipped(self.r.p))

    def test_carry_finds_files_in_an_older_freeze(self):
        self.r.plan({z: "shipped" for z in "abcd"})  # d lost for a moment: a forced freeze drops it
        self.assertEqual(carried_by(self.frozen(force=True)), {})
        self.r.plan({"a": "shipped", "b": "shipped", "c": "shipped", "d": "parked"})
        path = self.frozen()
        self.assertTrue(carried_by(path)["d"]["files"])
        self.assertEqual(freeze.game_entries(path)["market-rows.json"]["d"]["zone"], "d")

    def test_carried_freeze_is_not_publishable_and_not_built(self):
        path = self.frozen()
        self.assertFalse(json.loads((path / "manifest.json").read_text(encoding="utf-8"))["publishable"])
        self.assertEqual(freeze.publishable_at(path), ["D is parked"])
        self.assertIn("not publishable: D is parked", self.refused_build(path))

    def test_carried_freeze_matches_its_commit(self):
        path = self.frozen()
        self.assertIn("d", carried_by(path))
        self.assertIsNone(self.r.sync()[1])
        sys.path.insert(0, str(Path(__file__).parents[1] / "tools/ops"))
        import snap8800
        with mock.patch.object(snap8800, "MAPS", self.r.p.parent):
            self.assertEqual(snap8800.unlike(path, "HEAD"), [])


if __name__ == "__main__":
    unittest.main()
