"""Place selection, reuse of intact packs and safe retries for named jobs.

    venv/Scripts/python.exe -m unittest trainworld/pipeline/test_rebuild_rows.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import world_run  # noqa: E402


def row(i, status, order):
    return {"id": i, "name": i.upper(), "status": status, "order": order, "units": {"x": [1]}, "origin": [0, 0]}


class NamedRuns(unittest.TestCase):
    def test_mixed_places_and_split_realms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            game = root / "app/src/game"
            game.mkdir(parents=True)
            reg = [{"id": "a", "country": "AA", "realm": "west"}, {"id": "b", "country": "AA", "realm": "east"}]
            (game / "registry.json").write_text(json.dumps(dict(cities=reg)))
            (game / "realms.json").write_text(json.dumps(dict(realms=[dict(id="west", units={"AA": "*"})])))
            rows = [dict(id=i, iso2=cc) for i, cc in zip("abcd", ["AA", "AA", "BB", "CC"])]
            self.assertEqual(list(world_run.places("build", "c,CC,west,c", root, rows)), list("acd"))
            self.assertEqual(list(world_run.places("solve", "west", root, rows)), ["a"])
            self.assertEqual(list(world_run.places("solve", "AA", root, rows)), ["a", "b"])
            for names in ("", "AA,", "c", "world"):
                with self.assertRaises(SystemExit):
                    world_run.places("solve", names, root)
            with self.assertRaisesRegex(SystemExit, "individual ids"):
                world_run.places("rebuild", "west", root, rows + [dict(id="x", iso2="AA")])

    def japan_dry(self):
        """One-shot L4 verification on installed packs, run explicitly before the plan edit."""
        import plan_hand_cities
        root = HERE.parent
        read = world_run.shared().read_json
        plan = root / "pipeline/world_plan.json"
        doc = read(plan)
        reg = read(root / "app/src/game/registry.json")["cities"]
        jp = {c["id"] for c in reg if c["country"] == "JP"}
        unconfigured = {r["id"] for r in doc["metros"] if not r.get("units") and not r.get("extracts")}
        expected = unconfigured & {c["id"] for c in reg}
        self.assertEqual(unconfigured - expected, {"ibr", "ksr", "okh", "sor"})
        self.assertEqual(set(plan_hand_cities.fill(doc, root)), expected)
        self.assertEqual(len(expected), 59)
        self.assertFalse(plan_hand_cities.fill(doc, root))
        with mock.patch.object(world_run.shared(), "read_json", side_effect=lambda p: doc if p == plan else read(p)):
            run = world_run.Run(world_run.parse_kind("rebuild", ["T-6646", "JP", "--dry"]))
            run.named()
            self.assertEqual(set(run.places), jp)
            self.assertEqual(len(jp), 41)
            self.assertTrue(all(run.resets(r) and r["extracts"] for r in run.select()))
            self.assertTrue({"seo", "nyc", "tyo"} <= {r["id"] for r in run.rows()})

    def test_refusal_and_resume_without_new_packs(self):
        run = world_run.Run({"kind": "solve"})
        run.places, run.job = {"a": {}}, "job"
        with self.assertRaises(world_run.RunFault):
            run.solve(dict(name="b", members=["b"], fixed=["a"]), [], "L")
        unit = dict(name="a", members=["a"])
        with mock.patch.object(world_run.solve_stage, "done", return_value=True) as done:
            self.assertTrue(run.solve(unit, [], "L"))
            done.assert_called_once_with(run.root, dict(unit, job="job"))

    def test_stage_belongs_to_one_job_until_done(self):
        stage = world_run.solve_stage
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unit = dict(name="a", members=["a"], job="j1")
            stage.make(root, unit)
            stage.swap(root, unit)
            self.assertFalse(stage.done(root, dict(unit, job="j2")))
            stage.drop(root, ["a"], job="j2")
            self.assertTrue(stage.done(root, unit))
            stage.drop(root, ["a"], job="j1")
            self.assertFalse(stage.done(root, unit))

    def test_parked_pack_blocks_its_unit_even_after_unregister(self):
        run = world_run.Run({"kind": "rebuild"})
        run.places = {i: dict(iso2="GB") for i in "ab"}
        unit = dict(name="u", members=["a", "b"])
        with mock.patch.object(run, "rows", return_value=[dict(id="b", status="parked")]), \
                mock.patch.object(run, "registry", return_value=dict(cities=[dict(id="a")])), \
                mock.patch.object(world_run.intercity, "solve_key", return_value=dict(a="GB", b="GB")), \
                mock.patch.object(world_run.intercity, "solve_units", return_value=[unit]), \
                mock.patch.object(run, "groups", return_value=[dict(name="u", members=["a"])]), \
                mock.patch.object(run, "solve") as solve, mock.patch.object(run, "publish") as publish:
            run.solve_places(["a"], "L")
            solve.assert_not_called()
            publish.assert_called_once_with([], [], "L")

    def test_market_and_fit_after_a_named_solve(self):
        import fit_board
        run = world_run.Run(dict(kind="solve", names="CH", task="T-1"))
        reg = dict(cities=[dict(id="a", country="CH"), dict(id="b", country="LU")])
        with mock.patch.object(world_run, "places", return_value={"a": reg["cities"][0]}), \
                mock.patch.object(run, "go"), mock.patch.object(run, "rows", return_value=[]), \
                mock.patch.object(run, "registry", return_value=reg), \
                mock.patch.object(run, "groups", return_value=[dict(name="a", members=["a"], fixed=["b"])]), \
                mock.patch.object(run, "solve", return_value=True) as solve, \
                mock.patch.object(run, "publish") as publish:
            run.named()
            run.solve_places([], "L")
            self.assertEqual(solve.call_args.args[1], [])
            publish.assert_called_once_with(["a", "b"], [], "L")
            self.assertEqual(run.fit_args, ["--countries", "CH"])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(fit_board, "records", return_value=[dict(country=cc, state="live") for cc in ("LU", "CH")]), \
                mock.patch.object(fit_board, "geography", return_value=([],)) as geography, \
                mock.patch.object(fit_board, "stamps", return_value="changed"), \
                mock.patch.object(fit_board, "measure_stale", return_value={}) as measure:
            root = Path(tmp)
            before = root / "before.json"
            before.write_text("{}")
            fit_board.settle(root, before, {"CH"})
            geography.assert_called_once_with("CH", root, window=True, ids=[])
            measure.assert_called_once_with(root, only={"CH"})


class RebuildRows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "pipeline").mkdir()
        self.rows = [row("mad", "built", 1), row("bar", "parked", 2), row("vlc", "shipped", 3), row("sev", "gated", 4)]
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": self.rows}), encoding="utf-8")
        self.run = world_run.Run(dict(kind="rebuild", task="T-5711", jobs=1, root=root))
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(self.run, "registry", return_value={"cities": [{"id": "vlc"}]}).start()

    def take(self, ids, busy=None):
        self.run.places = dict.fromkeys(ids.split(","))
        return self.run.rebuild_rows(self.run.rows(), busy or {})

    def test_built_rows_are_kept_when_other_rows_need_fresh_builds(self):
        rows = self.take("mad,bar,vlc")
        self.assertEqual([r["id"] for r in rows], ["mad", "bar", "vlc"])
        kept = self.run.claim(rows)
        self.assertEqual([r["status"] for r in kept], ["built", "planned", "planned"])
        plan = {r["id"]: r for r in self.run.rows()}
        self.assertNotIn("rebuilt_from", plan["mad"]["run"])
        self.assertEqual({i: plan[i]["run"]["rebuilt_from"] for i in ("bar", "vlc")},
                         {"bar": "parked", "vlc": "shipped"})

    def test_claimed_row_refused_and_gated_row_kept(self):
        with self.assertRaises(SystemExit) as e:
            self.take("mad,sev", busy={"mad": "20261207-1"})
        self.assertIn("mad: claimed by live run 20261207-1", str(e.exception))
        self.assertEqual([r["id"] for r in self.take("sev")], ["sev"])

    def test_fresh_resets_existing_packs_once(self):
        reason = "T-7221: jobs of a municipio counted once"
        ids = "mad,bar,vlc,sev,gra"
        with self.run.held("plan", "test"):
            doc = self.run.plan_doc()
            doc["metros"].append(row("gra", "planned", 5))
            world_run.shared().write_atomic(self.run.plan_path, json.dumps(doc))
        with mock.patch.object(self.run, "needs_build", return_value=False):
            self.assertFalse(any(self.run.resets(r) for r in self.take("bar,sev")))
            self.run.o.update(world_run.parse_kind("build", ["T-5711", ids, "--fresh", reason]))
            self.assertEqual(self.run.o["retry_unchanged"], reason)
            rows = self.take(ids)
            self.assertEqual([r["id"] for r in rows if self.run.resets(r)], ["mad", "bar", "vlc", "sev"])
            claimed = self.run.claim(rows)
            self.assertEqual([r["status"] for r in claimed], ["planned"] * 5)
            self.assertNotIn("rebuilt_from", claimed[-1]["run"])
            for r in self.rows:
                self.run.set_row(r["id"], r["status"])
            self.assertFalse(any(self.run.resets(r) for r in self.take(ids)))

    def test_fresh_requires_a_reason_and_refuses_held_rows(self):
        args = ["T-5711", "mad", "--fresh"]
        with self.assertRaisesRegex(SystemExit, "--fresh"):
            world_run.parse_kind("rebuild", args + ["short"])
        self.run.o.update(world_run.parse_kind("rebuild", args + ["T-7221: jobs of a municipio counted once"]))
        for status in ("held", "unknown"):
            self.run.set_row("mad", status)
            with self.assertRaisesRegex(SystemExit, f"mad: {status}"):
                self.take("mad")

    def test_a_retry_keeps_rows_already_rebuilt_for_the_task(self):
        """T-5889: the 12-08 retry of rebuild T-5657 set 174 rows planned again, 5 h of builds."""
        with self.run.held("plan", "test"):
            doc = self.run.plan_doc()
            for r in doc["metros"]:
                r["source"] = {"rebuilt_for": "T-5711" if r["id"] != "bar" else "T-1"}
            world_run.shared().write_atomic(self.run.plan_path, json.dumps(doc))
        rows = self.take("mad,bar,vlc,sev")  # sev gated for T-5711: no refusal, joined
        self.assertEqual([r["id"] for r in rows], ["mad", "bar", "sev"])  # vlc shipped for it: left out
        self.run.claim(rows)
        plan = {r["id"]: r["status"] for r in self.run.rows()}
        self.assertEqual(plan, {"mad": "built", "bar": "planned", "vlc": "shipped", "sev": "gated"})

    def test_a_row_planned_already_is_stamped_and_not_backed_up(self):
        """A row planned before the first try is marked for the task too, so its retry keeps it once built; a planned row
        is never in the backup, which covers what the claim resets."""
        with self.run.held("plan", "test"):
            doc = self.run.plan_doc()
            doc["metros"].append(row("gra", "planned", 5))
            world_run.shared().write_atomic(self.run.plan_path, json.dumps(doc))
        rows = self.take("gra,bar")
        self.assertEqual([r["id"] for r in rows if self.run.resets(r)], ["bar"])
        self.run.claim(rows)
        self.assertEqual({r["id"]: r["source"]["rebuilt_for"] for r in self.run.rows() if r["id"] in ("gra", "bar")},
                         {"gra": "T-5711", "bar": "T-5711"})
        self.run.set_row("gra", "gated")
        self.assertTrue(self.run.rebuilt_already(next(r for r in self.run.rows() if r["id"] == "gra")))


class GatedRows(unittest.TestCase):
    """T-5883: a gated row stays gated until its own pack changes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "pipeline").mkdir()
        (root / "data/packs").mkdir(parents=True)
        for i in ("a", "b"):
            (root / f"data/packs/{i}.json").write_text("{}", encoding="utf-8")
            (root / f"data/packs/{i}.bin").write_bytes(b"x")
        rows = [row("a", "gated", 1), row("b", "gated", 2)]
        for r in rows:
            r["run"] = {"gate_sha": world_run.pack_sha(root / "data/packs", r["id"])}
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": rows}), encoding="utf-8")
        self.root, self.run = root, world_run.Run(dict(kind="solve", jobs=1, root=root))
        self.run.places = dict.fromkeys(("a", "b"))

    def test_only_a_changed_pack_goes_back_to_built_and_out_of_the_registry(self):
        (self.root / "data/packs/b.bin").write_bytes(b"y")
        self.assertEqual([r["id"] for r in self.run.select()], ["a", "b"])
        gone = []
        with mock.patch.object(self.run, "unregister", side_effect=gone.extend):
            self.assertEqual(self.run.regate_changed(["a", "b"]), ["b"])
        self.assertEqual(gone, ["b"])
        self.assertEqual({r["id"]: r["status"] for r in self.run.rows()}, {"a": "gated", "b": "built"})

    def test_no_hash_counts_as_changed(self):
        self.run.set_row("a", gate_sha=None)
        with mock.patch.object(self.run, "unregister"):
            self.assertEqual(self.run.regate_changed(["a", "b"]), ["a"])


class Cap(unittest.TestCase):
    """T-5888: the OSM downloads kept at once never pass osm_sweep.KEEP_MAX."""

    def test_over_cap_names_the_extracts_and_counts_what_is_on_disk(self):
        import osm_sweep
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        osm = Path(tmp.name)
        (osm / "old.osm.pbf").write_bytes(b"x" * 1000)
        for c in osm_sweep.CACHES:
            (osm / f"done{c}").write_bytes(b"x" * 100)
        with mock.patch.object(osm_sweep, "KEEP_MAX", 1000 + 600 + 2200):
            self.assertIsNone(osm_sweep.over_cap(osm, ["a/new", "done"], [], lambda e: 1000))
            why = osm_sweep.over_cap(osm, ["a/new", "done"], ["b/other"], lambda e: 1000)
        self.assertIn("a/new 0.00 GB", why)
        self.assertIn("other live runs' b/other", why)
        self.assertIn("Split the run by region", why)
        self.assertIn("size unknown", osm_sweep.over_cap(osm, ["a/new"], [], lambda e: None))

    def test_finished_keeps_an_extract_a_live_run_or_an_unfinished_asked_row_uses(self):
        import osm_sweep
        rows = [{"id": "a", "status": "shipped", "extracts": ["e1"]}, {"id": "b", "status": "planned", "extracts": ["e1"]},
                {"id": "c", "status": "shipped", "extracts": ["e2"]}]
        with tempfile.TemporaryDirectory() as packs, mock.patch.object(osm_sweep, "queue", return_value=([], {})):
            self.assertEqual(osm_sweep.finished([rows[0], rows[2]], rows, None, packs), ["e1", "e2"])
            self.assertEqual(osm_sweep.finished([rows[0], rows[2]], rows, None, packs, busy=lambda r: r["id"] == "b"), ["e2"])
            self.assertEqual(osm_sweep.finished(rows, rows, None, packs), ["e2"])  # b asked of this run, unfinished


class UnchangedParks(unittest.TestCase):
    """T-5719: a parked row is not built again while nothing changed since it parked (Mapun parked three times)."""

    def setUp(self):
        sys.path.insert(0, str(HERE.parent / "tools"))
        import testroot
        root = testroot.make(self)
        (root / "pipeline").mkdir()
        (root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": [row("mpn", "built", 1), row("ang", "built", 2)]}),
                                                           encoding="utf-8")
        self.run = world_run.Run(dict(kind="build", task="T-1", jobs=1, root=root))
        self.run.places = dict.fromkeys(("mpn", "ang"))
        self.run.registry = lambda: {"cities": []}
        self.run.park("mpn", "routes failed: IndexError", streak=False)

    def picked(self, **o):
        self.run.o.update(o)
        self.run.report.pop("skipped", None)
        return [r["id"] for r in self.run.select()]

    def test_unchanged_park_is_skipped_until_a_change_or_a_why(self):
        self.assertEqual(self.picked(), ["ang"])
        self.assertIn("routes failed", self.run.report["skipped"]["mpn"])
        with self.assertRaises(SystemExit):
            self.picked(retry_unchanged="again")
        self.assertEqual(self.picked(retry_unchanged="T-5718 landed: drive_tables no longer indexes past the end"), ["mpn", "ang"])
        del self.run.o["retry_unchanged"]
        self.run.set_row("mpn", run_batch="x", steps={"routes": 3})  # its own outcome is no change
        self.assertEqual(self.picked(), ["ang"])
        with self.run.held("plan", "test"):
            doc = self.run.plan_doc()
            doc["metros"][0]["gate_relax"] = {"pop_vs_fua": "T-5718"}
            world_run.shared().write_atomic(self.run.plan_path, json.dumps(doc))
        self.assertEqual(self.picked(), ["mpn", "ang"])

    def test_a_fix_landing_mid_run_counts_as_a_change(self):
        self.run.code = "the code at the run's start, before the fix"
        self.run.park("mpn", "routes failed: IndexError", streak=False)
        self.assertEqual(self.picked(), ["mpn", "ang"])


class Stamp(unittest.TestCase):
    """simbin.ran_on changes with a code landing, not with the json runs commit."""

    def test_code_counts_run_outputs_do_not(self):
        import subprocess
        import simbin
        sys.path.insert(0, str(HERE.parent / "tools"))
        import testroot
        root = testroot.make(self)
        (root / "pipeline").mkdir()

        def commit(rel, text):
            (root / rel).write_text(text, encoding="utf-8")
            for args in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", rel]):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            return simbin.ran_on(root, {"id": "j"})
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        first = commit("pipeline/routes.py", "a = 1\n")
        self.assertEqual(commit("pipeline/world_plan.json", "{}\n"), first)
        self.assertNotEqual(commit("pipeline/routes.py", "a = 2\n"), first)


if __name__ == "__main__":
    unittest.main()
