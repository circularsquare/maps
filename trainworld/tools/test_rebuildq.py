"""The rebuild queue's backup pruning (a clean job drops its backup, the newest 2 stay), and the rules that stalled
Spain's jobs (T-5708): the disk reserve, a task still taking, a run fault.

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_rebuildq.py
"""
import json
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testroot  # noqa: E402
from testroot import rebuildq  # noqa: E402


def make_backup(task, age):
    d = rebuildq.WORK / f"pre-{task.replace('-', '')}"
    (d / "packs").mkdir(parents=True)
    t = 1_700_000_000 + age
    os.utime(d, (t, t))
    return d


class PruneBackup(unittest.TestCase):
    def setUp(self):
        testroot.make(self)
        rebuildq.WORK.mkdir(parents=True)

    def job(self, jid, task):
        return {"id": jid, "task": task}

    def test_deletes_old_backup_keeps_newest_two(self):
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        j = self.job("a", "T-1")
        what = rebuildq.prune_backup(j, [j], {"jobs": {}})
        self.assertIn("deleted", what)
        self.assertFalse(old.exists())
        self.assertEqual(len(list(rebuildq.WORK.glob("pre-*"))), 2)

    def test_newest_two_stay(self):
        make_backup("T-1", 1)
        d = make_backup("T-2", 2)
        j = self.job("b", "T-2")
        self.assertIn("kept", rebuildq.prune_backup(j, [j], {"jobs": {}}))
        self.assertTrue(d.exists())

    def test_other_job_of_task_not_ended_keeps_it(self):
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        a, b = self.job("a", "T-1"), self.job("b", "T-1")
        what = rebuildq.prune_backup(a, [a, b], {"jobs": {"b": {"status": "running"}}})
        self.assertIn("not ended", what)
        self.assertTrue(old.exists())

    def test_approval_prunes_shared_backup_only_after_last_hold_clears(self):
        from unittest import mock
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        jobs = [dict(self.job(jid, "T-1"), writes=["packs"]) for jid in ("a", "b")]
        records = {"a": {"status": "fit held", "fit_held": ["CH"]},
                   "b": {"status": "fit held", "fit_held": ["LU"]}}
        rebuildq.change_state(lambda st: st.update(jobs=records))
        rebuildq.QUEUE.write_text(json.dumps(dict(jobs=jobs)), encoding="utf-8")
        with mock.patch.object(rebuildq.fit_board, "held", return_value={"LU": ["far"]}) as held:
            rebuildq.sweep_dead()
            self.assertTrue(old.exists())
            self.assertEqual(rebuildq.load_state()["jobs"]["a"]["status"], "done")
            self.assertEqual(rebuildq.load_queue(), jobs[1:])
            held.return_value = {}
            rebuildq.sweep_dead()
            self.assertFalse(old.exists())
            self.assertEqual(rebuildq.load_state()["jobs"]["b"]["status"], "done")
            self.assertEqual(rebuildq.load_queue(), [])

    def test_no_backup_no_action(self):
        j = self.job("c", "T-9")
        self.assertIsNone(rebuildq.prune_backup(j, [j], {"jobs": {}}))


class Rules(unittest.TestCase):
    """T-5708: the rules that stalled Spain's queue jobs."""

    def setUp(self):
        from unittest import mock
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True)
        for name, val in (("load_waiting", []), ("load", (16, [])), ("prune", ([], []))):
            p = mock.patch.object(rebuildq.ledger, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(rebuildq.ledger, "claimed", return_value=0)
        p.start()
        self.addCleanup(p.stop)

    def free(self, gb):
        from unittest import mock
        import collections
        usage = collections.namedtuple("usage", "total used free")
        return mock.patch.object(rebuildq.shutil, "disk_usage", return_value=usage(0, 0, gb * 1e9))

    def test_disk_reserve_only_for_pack_writers(self):
        rows = []
        writer = {"id": "p", "cores": 1, "writes": ["packs"]}
        with self.free(30):
            self.assertIsNone(rebuildq.why_not({"id": "c", "cores": 1, "writes": ["registry"]}, rows))
            self.assertIn("40 stay free", rebuildq.why_not(writer, rows))
        with self.free(40):
            self.assertIsNone(rebuildq.why_not(writer, rows))
            self.assertIn("40 stay free", rebuildq.why_not(dict(writer, need_gb=1), rows))
        with self.free(6):
            self.assertIn("5 stay free", rebuildq.why_not({"id": "c", "cores": 1, "need_gb": 2}, rows))

    def test_job_of_a_task_taking_waits(self):
        (self.root / "TASKS.md").write_text(
            "- T-7 [P1] {L:x} Ferries (taking, 2026-12-07, agent ferries)\n- T-8 [P1] {L:x} Done code\n", encoding="utf-8")
        taken = rebuildq.task_view()
        self.assertEqual(rebuildq.job_status({"id": "a", "task": "T-7"}, {"jobs": {}}, taken)[0], "blocked")
        self.assertEqual(rebuildq.job_status({"id": "b", "task": "T-8"}, {"jobs": {}}, taken)[0], "ready")

    JOB = {"id": "j", "task": "T-1", "what": "x", "cmd": ["{py}", "world_run.py", "rebuild", "T-1", "mpn"], "cores": 1}
    WHY = "T-5718 landed: routes.py drive_tables no longer indexes past the end"

    def run_job(self, printed, rc, job=JOB):
        if not (self.root / "pipeline/world_plan.json").exists():
            self.plan()
        import subprocess
        from unittest import mock
        real = subprocess.run

        def fake_run(args, **kw):
            if args[0] == "git":   # simbin.ran_on's stamp
                return real(args, **kw)
            if str(rebuildq.CORES) in map(str, args):
                return subprocess.CompletedProcess(args, 0, stdout="1\n", stderr="")
            kw["stdout"].write(printed + "\n")
            return subprocess.CompletedProcess(args, rc)
        rebuildq.QUEUE.write_text(json.dumps(dict(jobs=[job])), encoding="utf-8")
        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            said = rebuildq.exec_job(job["id"])
        return said, rebuildq.job_status(job, rebuildq.load_state())

    def plan(self, **mpn):
        (self.root / "pipeline").mkdir(exist_ok=True)
        rows = [{"id": "mpn", "iso2": "XX", "units": {"x": [1]}, **mpn}, {"id": "ang", "iso2": "XX", "units": {"x": [2]}}]
        (self.root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": rows}), encoding="utf-8")

    def again(self, *args):
        return rebuildq.main(["again", "j", *args])

    def test_unresolvable_places_fail_only_the_job_and_refuse_retry(self):
        from unittest import mock
        job = dict(self.JOB, cmd=["{py}", "world_run.py", "solve", "T-1", "seo"])
        for error in (SystemExit, OSError, ValueError, KeyError):
            with self.subTest(error=error), mock.patch.object(rebuildq.world_run, "places", side_effect=error("seo missing")), \
                    mock.patch.object(rebuildq, "run_logged") as launch:
                _, (status, why) = self.run_job("", 0, job)
                launch.assert_not_called()
                self.assertEqual(status, "failed")
                self.assertIn("seo missing", why)
                self.assertFalse(rebuildq.STOP.exists())
                self.assertFalse(rebuildq.retry(None, forget="j"))
                rec = rebuildq.load_state()["jobs"]["j"]
                self.assertEqual((rec["status"], rec["rc"]), ("failed", 1))
                self.assertTrue(rec["ended"])

    def test_unchanged_failure_is_not_tried_again_without_a_why(self):
        self.plan(status="parked")
        self.run_job("mpn: PARKED: routes failed", 1)
        self.plan(status="parked", run={"reason": "routes failed"})   # its own outcome is no change
        self.assertEqual(self.again(), 1)
        with self.assertRaises(SystemExit):
            self.again("--why", "retry")
        self.assertEqual(self.again("--why", self.WHY), 0)
        self.assertEqual(rebuildq.load_state()["jobs"]["j"], {"again": self.WHY})

    def test_a_changed_plan_row_or_entry_may_go_again(self):
        self.plan()
        self.run_job("mpn: PARKED: routes failed", 1)
        self.plan(gate_relax={"pop_vs_fua": "T-5718"})
        self.assertEqual(self.again(), 0)
        self.run_job("mpn: PARKED: routes failed", 1)
        job = dict(self.JOB, cmd=["{py}", "world_run.py", "rebuild", "T-1", "ang"])
        rebuildq.QUEUE.write_text(json.dumps(dict(jobs=[job])), encoding="utf-8")
        self.assertEqual(self.again(), 0)

    def test_unchanged_fault_keeps_the_queue_stopped_without_a_why(self):
        from unittest import mock
        said, _ = self.run_job("RUN FAULT, the run stops (no row parked for it): Vite on 6393 did not start", 2)
        self.assertIn("faulted", said)
        with mock.patch.object(rebuildq, "load_queue", return_value=[self.JOB]):
            self.assertEqual(rebuildq.run(), 1)
            self.assertTrue(rebuildq.STOP.exists())
            self.assertTrue(rebuildq.retry(self.WHY))
        self.assertEqual(rebuildq.load_state()["jobs"]["j"]["again"], self.WHY)

    def test_lost_state_keeps_a_failed_job_failed(self):
        self.run_job("Traceback: KeyError 'x'", 1)
        rebuildq.STATE.unlink()
        self.assertEqual(rebuildq.job_status(self.JOB, rebuildq.load_state())[0], "failed")
        self.assertEqual(self.again(), 1)

    def test_batch_request_reaches_only_its_queue_attempt(self):
        from unittest import mock
        log = rebuildq.LOGS / "j-20261215-120000.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        rec = dict(status="running", log=str(log), pid=os.getpid())
        rebuildq.change_state(lambda st: st["jobs"].update(j=rec))
        with mock.patch.dict(os.environ, REBUILDQ_JOB="j"), mock.patch.object(rebuildq, "pid_alive", return_value=True):
            run = rebuildq.world_run.Run({"root": str(self.root)})
            with run.start(), mock.patch.object(rebuildq.run_report.getpass, "getuser", return_value="operator"):
                rebuildq.run_report.stop([run.batch, "--root", str(self.root)], rebuildq.world_run.REAL)
        with mock.patch.dict(os.environ, TW_JOB_STOP=str(rebuildq.job_stop(log, rec["pid"]))):
            self.assertTrue(run.stop_asked())
            self.assertEqual(run.report["stopped_by"], "operator")
        self.assertIsNone(rebuildq.run_report.stop_by(rebuildq.job_stop(log, rec["pid"] + 1)))
        self.assertFalse(rebuildq.STOP.exists())

    def test_force_verifies_the_recorded_exec_before_ending_the_tree(self):
        from unittest import mock
        log = rebuildq.LOGS / "j-20261215-120000.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        rec = dict(status="running", log=str(log), started="2026-12-15T12:00:00", pid=123, spawn="token")
        rebuildq.change_state(lambda st: st["jobs"].update(j=rec))
        proc = dict(Name="python.exe", started=rec["started"], CommandLine=r'python.exe "C:\a b\rebuildq.py" exec other')
        with mock.patch.object(rebuildq, "pid_alive", return_value=True), \
                mock.patch.object(rebuildq.subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                mock.patch.object(rebuildq.subprocess, "run") as run:
            run.return_value.stdout = json.dumps(proc)
            with self.assertRaises(SystemExit):
                rebuildq.stop_job("j", "operator", True)
            self.assertEqual(run.call_count, 1)
            proc["CommandLine"] = r'python.exe "C:\a b\rebuildq.py" exec j --spawn token'
            run.return_value.stdout = json.dumps(proc)
            rebuildq.stop_job("j", "operator", True)
            self.assertEqual(run.call_args.args[0], ["taskkill", "/PID", "123", "/T", "/F"])
        ended = rebuildq.load_state()["jobs"]["j"]
        self.assertEqual(ended["status"], "stopped")
        self.assertEqual(ended["why"], "stopped by operator")
        self.assertEqual(rebuildq.ended_from_logs()["j"], ended)
        self.assertFalse(rebuildq.STOP.exists())

    def test_stopped_job_waits_for_again_without_pausing_others(self):
        _, result = self.run_job("stopped by STOP file", rebuildq.run_report.STOPPED)
        self.assertEqual(result, ("stopped", "stopped by STOP file"))
        self.assertFalse(rebuildq.STOP.exists())
        rebuildq.STATE.unlink()
        st = rebuildq.load_state()
        self.assertEqual(rebuildq.job_status(self.JOB, st), result)
        self.assertEqual(rebuildq.job_status({"id": "later", "after": ["j"]}, st)[0], "blocked")
        self.assertEqual(rebuildq.job_status({"id": "other"}, st)[0], "ready")

    def test_run_fault_stops_queue_job_stays_ready(self):
        said, (status, _) = self.run_job("RUN FAULT, the run stops (no row parked for it): sim/ did not compile", 2)
        self.assertIn("faulted", said)
        self.assertEqual(status, "ready")
        self.assertIn("RUN FAULT", rebuildq.STOP.read_text(encoding="utf-8"))
        self.assertIn("RUN FAULT", rebuildq.why_not({"id": "k", "cores": 1}, []))

    def test_own_failure_fails_and_queue_goes_on(self):
        said, (status, _) = self.run_job("Traceback: KeyError 'x'", 1)
        self.assertEqual(status, "failed")
        self.assertFalse(rebuildq.STOP.exists())


class WorldAllowance(unittest.TestCase):
    """T-5935: world data always gets its pool allowance (6), capped only by pool claims and the shared cap."""

    def setUp(self):
        from unittest import mock
        import collections
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True)
        usage = collections.namedtuple("usage", "total used free")
        for obj, name, val in ((rebuildq.ledger, "load_waiting", []),
                               (rebuildq.shutil, "disk_usage", usage(0, 0, 200e9))):
            p = mock.patch.object(obj, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def why(self, job, cap, claims):
        from unittest import mock
        with mock.patch.object(rebuildq.ledger, "load", return_value=(cap, claims)), \
                mock.patch.object(rebuildq.ledger, "prune", side_effect=lambda cs: (cs, [])):
            return rebuildq.why_not(job, [])

    def test_world_2_job_4_starts_even_with_no_extra_reserve(self):
        claims = [{"name": "t5548j", "cores": 2, "pool": "world"}, {"name": "t5900", "cores": 4}]
        # cap 10: 6 claimed (2 world + 4 unpooled), 4 free; job wants 4 -> fits both world pool (4 left) and cap (4 free)
        self.assertIsNone(self.why({"id": "j", "cores": 4}, cap=10, claims=claims))

    def test_world_4_job_4_waits_even_with_cap_free(self):
        claims = [{"name": "t5548j", "cores": 2, "pool": "world"}, {"name": "rust-t5548j", "cores": 2, "pool": "world"}]
        got = self.why({"id": "j", "cores": 4}, cap=16, claims=claims)
        self.assertIsNotNone(got)
        self.assertIn("world pool uses 4 of 6", got)

    def test_cap_full_waits(self):
        claims = [{"name": "cargo-t1", "cores": 6}, {"name": "t5900", "cores": 2}]
        got = self.why({"id": "j", "cores": 4}, cap=10, claims=claims)
        self.assertIsNotNone(got)
        self.assertIn("waiting for 4 cores: cap 10, claimed 8", got)

    def test_exec_job_sets_world_pool_env(self):
        import subprocess
        from unittest import mock
        job = {"id": "j", "task": "T-1", "what": "x", "cmd": ["{py}", "x.py"], "cores": 6, "min": 2}
        seen_envs = []

        real = subprocess.run

        def fake_run(args, **kw):
            if args[0] == "git":
                return real(args, **kw)
            seen_envs.append((list(map(str, args)), kw.get("env") or {}))
            if str(rebuildq.CORES) in map(str, args):
                return subprocess.CompletedProcess(args, 0, stdout="4\n", stderr="")
            return subprocess.CompletedProcess(args, 0)

        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.object(rebuildq, "load_queue", return_value=[job]), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            rebuildq.exec_job("j")
        claim_env = next(e for a, e in seen_envs if "claim" in a)
        job_env = next(e for a, e in seen_envs if "x.py" in a)
        self.assertEqual(claim_env.get(rebuildq.ledger.POOL_ENV), "world")
        self.assertEqual(job_env.get(rebuildq.ledger.POOL_ENV), "world")

    def test_check_refuses_min_above_world_pool(self):
        script = self.root / "x.py"
        script.write_text("", encoding="utf-8")
        ok = {"id": "ok", "what": "x", "cmd": ["{py}", str(script)], "cores": 8, "min": 4}
        bad_min = {"id": "badmin", "what": "x", "cmd": ["{py}", str(script)], "cores": 8, "min": 7}
        bad_cores = {"id": "badcores", "what": "x", "cmd": ["{py}", str(script)], "cores": 8}
        for job, want in ((ok, 0), (bad_min, 1), (bad_cores, 1)):
            rebuildq.QUEUE.write_text(json.dumps({"world_cores": 6, "jobs": [job]}), encoding="utf-8")
            self.assertEqual(rebuildq.check(), want)


class Line(unittest.TestCase):
    """docs/world-run.md "Rules for any data run": the top ready job waits its turn for cores; a gives_way job gives way."""

    def setUp(self):
        from unittest import mock
        import collections
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True)
        (self.root / "x.py").write_text("", encoding="utf-8")
        rebuildq.first_stood.clear()
        usage = collections.namedtuple("usage", "total used free")
        for obj, name, kw in ((rebuildq.shutil, "disk_usage", dict(return_value=usage(0, 0, 200e9))),
                              (rebuildq.inbox, "send", {}), (rebuildq.subprocess, "Popen", {})):
            p = mock.patch.object(obj, name, **kw)
            self.popen = p.start()
            self.addCleanup(p.stop)
        self.other = os.getppid()       # a live process that isn't the runner
        self.queue()
        self.room(4)

    def queue(self, **fields):
        job = {"id": "j", "task": "T-1", "what": "x", "cmd": ["{py}", str(self.root / "x.py")], "cores": 4, **fields}
        rebuildq.QUEUE.write_text(json.dumps({"world_cores": 6, "jobs": [job]}), encoding="utf-8")

    def room(self, free):
        claims = [{"name": "busy", "cores": 14 - free, "pid": os.getpid(), "born": rebuildq.ledger.born(os.getpid()), "t": 1}]
        rebuildq.ledger.ledger_path().write_text(json.dumps({"cap": 14, "claims": claims}), encoding="utf-8")

    def waits(self, name, t, **keys):
        ledger = rebuildq.ledger
        row = {"name": name, "cores": 4, "pid": self.other, "born": ledger.born(self.other), "t": t, **keys}
        ledger.save_waiting([w for w in ledger.load_waiting_file() if w["name"] != name] + [row])

    def mark(self):
        return next((w for w in rebuildq.ledger.load_waiting() if w["name"] == "rq-j"), None)

    def test_a_job_starts_ahead_of_a_younger_claim(self):
        self.waits("check", time.time() + 60)
        self.assertEqual(rebuildq.tick(), "started j")
        self.popen.assert_called_once()

    def test_a_job_stands_behind_an_older_claim(self):
        self.waits("check", 100)
        self.assertIn("in line for 4 cores", rebuildq.tick())
        self.popen.assert_not_called()
        mark = self.mark()
        self.assertEqual((mark["cores"], mark["pool"], mark["pid"]), (4, "world", os.getpid()))
        self.assertGreater(mark["t"], 100)
        self.room(14)       # room for both, but not in the world pool
        self.waits("check", 100, pool="world")
        self.assertIn("world pool uses 0 of 6, 4 kept for claims waiting longer", rebuildq.tick())

    def test_every_process_sees_the_runners_place(self):
        self.waits("check", 200)
        self.waits("rq-j", 100)
        self.assertEqual(rebuildq.status_data()["jobs"][0]["why"], "starts at the next tick")
        self.waits("rq-j", 300)
        self.assertIn("in line for 4 cores", rebuildq.status_data()["jobs"][0]["why"])

    def test_a_job_that_gives_way_starts_only_when_nobody_waits(self):
        self.queue(gives_way=True)
        self.waits("check", time.time() + 60)
        self.assertIn("a claim is waiting: check (4)", rebuildq.tick())
        self.popen.assert_not_called()
        self.assertIsNone(self.mark())
        rebuildq.ledger.save_waiting([])
        self.assertEqual(rebuildq.tick(), "started j")
        self.assertIsNone(self.mark())
        self.queue(gives_way=False)
        self.assertIn("j: gives_way is true or absent", rebuildq.problems())

    def test_a_pause_or_landing_takes_it_out_and_it_returns_to_its_place(self):
        from unittest import mock
        self.room(0)
        rebuildq.tick()
        place = self.mark()["t"]
        rebuildq.STOP.write_text("paused", encoding="utf-8")
        self.assertIn("STOP", rebuildq.tick())
        self.assertIsNone(self.mark())
        rebuildq.STOP.unlink()
        rebuildq.tick()
        self.assertEqual(self.mark()["t"], place)
        with mock.patch.object(rebuildq.shared_lock, "lock_file_live", return_value=True):
            self.assertIn("landing", rebuildq.tick())
        self.assertIsNone(self.mark())
        self.waits("check", place + 0.001)
        self.room(4)
        self.assertEqual(rebuildq.tick(), "started j")

    def test_the_execs_claim_has_the_runners_place(self):
        import contextlib
        import io
        from unittest import mock
        self.waits("check", time.time() + 60)
        self.assertEqual(rebuildq.tick(), "started j")
        with mock.patch.object(os, "getpid", return_value=self.other), contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(rebuildq.ledger, "ancestors", return_value=[]):
            rebuildq.ledger.cmd_claim(4, "rq-j", None, "", 4, 0, pool="world")
        self.assertEqual(out.getvalue().split(), ["4"])
        rebuildq.change_state(lambda st: st["jobs"].update(j={"status": "running", "pid": os.getpid()}))
        self.assertEqual(rebuildq.tick(), "nothing ready")
        self.assertIsNone(self.mark())
        self.assertEqual(rebuildq.first_stood, {})


class WorldCores(unittest.TestCase):
    """T-6083: top-level world_cores sizes every {cores} job without its own cores; explicit cores stays."""

    def setUp(self):
        from unittest import mock
        import collections
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True)
        self.script = self.root / "x.py"
        self.script.write_text("", encoding="utf-8")
        usage = collections.namedtuple("usage", "total used free")
        for obj, name, val in ((rebuildq.ledger, "load_waiting", []),
                               (rebuildq.shutil, "disk_usage", usage(0, 0, 200e9))):
            p = mock.patch.object(obj, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def write_q(self, data):
        rebuildq.QUEUE.write_text(json.dumps(data), encoding="utf-8")

    def dyn_job(self, jid="dyn", **kw):
        return {"id": jid, "task": "T-1", "what": "dynamic", "cmd": ["{py}", str(self.script), "--jobs", "{cores}"], **kw}

    def fixed_job(self, jid="fix", cores=1, **kw):
        return {"id": jid, "task": "T-2", "what": "fixed", "cmd": ["{py}", str(self.script)], "cores": cores, **kw}

    def test_edit_gate_and_holds(self):
        tasks = self.root / "TASKS.md"
        owner = "- T-1 [P2] {L:x} Ready\n"
        tasks.write_text(owner + "- T-2 [P2] {L:x} Waiting\n", encoding="utf-8")
        self.write_q(dict(jobs=[self.dyn_job()]))
        path = self.root / "new.json"
        path.write_text(json.dumps(self.fixed_job()), encoding="utf-8")
        self.assertEqual(rebuildq.main(["add", str(path), "--before", "dyn"]), 0)
        self.assertEqual(rebuildq.load_queue()[0]["id"], "fix")
        before = rebuildq.QUEUE.read_bytes()
        path.write_text(json.dumps(self.fixed_job("bad", hold="free text")), encoding="utf-8")
        for args in (["add", str(path)], ["set", "dyn", "after", '["missing"]'],
                     ["hold", "fix", "--until", "T-99"], ["hold", "dyn", "--her", "  "]):
            self.assertEqual(rebuildq.main(args), 1)
            self.assertEqual(rebuildq.QUEUE.read_bytes(), before)
        self.assertEqual(rebuildq.main(["cores", "1"]), 0)
        self.assertEqual(rebuildq.main(["hold", "dyn", "--until", "T-2", "--why", "survey"]), 0)
        self.assertEqual(rebuildq.snapshot()[0][1][1:], ("waits", "until T-2: survey"))
        tasks.write_text(owner, encoding="utf-8")
        closed, expired = rebuildq.snapshot()[0]
        self.assertIn("task T-2 is closed", closed[2])
        self.assertEqual(expired[1], "waits")
        self.assertIn("hold over", expired[2])
        self.assertEqual(rebuildq.problems(), [])
        self.assertEqual(rebuildq.main(["lift", "dyn"]), 0)
        self.assertEqual(rebuildq.main(["set", "dyn", "after", '["fix"]']), 0)
        self.assertEqual(rebuildq.main(["drop", "fix"]), 1)
        self.assertEqual(rebuildq.main(["drop", "fix", "dyn"]), 0)

    def test_concurrent_holds(self):
        import subprocess
        self.write_q(dict(world_cores=1, jobs=[self.dyn_job(), self.fixed_job()]))
        with rebuildq.shared_lock.held("rebuildq", "test", root=self.root):
            procs = [subprocess.Popen([sys.executable, rebuildq.__file__, "hold", jid, "--her", jid],
                                      creationflags=rebuildq.NO_WINDOW if os.name == "nt" else 0)
                     for jid in ("dyn", "fix")]
        self.assertEqual([p.wait() for p in procs], [0, 0])
        self.assertEqual([j["hold"]["her"]["words"] for j in rebuildq.load_queue()], ["dyn", "fix"])

    def test_job_cores_resolution(self):
        self.assertEqual(rebuildq.job_cores(self.dyn_job(), 6), (6, 4))
        self.assertEqual(rebuildq.job_cores(self.dyn_job(), 4), (4, 4))
        self.assertEqual(rebuildq.job_cores(self.dyn_job(), 2), (2, 2))
        self.assertEqual(rebuildq.job_cores(self.dyn_job(min=2), 6), (6, 2))
        self.assertEqual(rebuildq.job_cores(self.dyn_job(min=2), 4), (4, 2))
        self.assertEqual(rebuildq.job_cores(self.dyn_job(min=5), 4), (4, 4))
        # explicit cores wins even when cmd uses {cores}
        self.assertEqual(rebuildq.job_cores(self.dyn_job(cores=3), 6), (3, 3))
        self.assertEqual(rebuildq.job_cores(self.dyn_job(cores=3, min=2), 6), (3, 2))
        self.assertEqual(rebuildq.job_cores(self.fixed_job(cores=1), 6), (1, 1))
        # no cores and no {cores} -> None
        self.assertEqual(rebuildq.job_cores({"id": "bare", "cmd": ["{py}", str(self.script)]}, 6), (None, None))

    def test_why_not_uses_effective_min(self):
        from unittest import mock
        self.write_q({"world_cores": 4, "jobs": [self.dyn_job()]})
        # world pool has 2 used of 6 (4 left); dyn job with world_cores=4 has min=min(4,4)=4 -> fits
        claims = [{"name": "hand", "cores": 2, "pool": "world"}]
        with mock.patch.object(rebuildq.ledger, "load", return_value=(10, claims)), \
                mock.patch.object(rebuildq.ledger, "prune", side_effect=lambda cs: (cs, [])):
            self.assertIsNone(rebuildq.why_not(self.dyn_job(), []))
        # world_cores=2 -> min=min(4,2)=2 -> fits when 4 are used in pool (2 left)
        self.write_q({"world_cores": 2, "jobs": [self.dyn_job()]})
        claims4 = [{"name": "hand", "cores": 4, "pool": "world"}]
        with mock.patch.object(rebuildq.ledger, "load", return_value=(10, claims4)), \
                mock.patch.object(rebuildq.ledger, "prune", side_effect=lambda cs: (cs, [])):
            self.assertIsNone(rebuildq.why_not(self.dyn_job(), []))
        # world_cores=6 -> min=4 -> waits when 4 are used in pool
        self.write_q({"world_cores": 6, "jobs": [self.dyn_job()]})
        with mock.patch.object(rebuildq.ledger, "load", return_value=(10, claims4)), \
                mock.patch.object(rebuildq.ledger, "prune", side_effect=lambda cs: (cs, [])):
            got = rebuildq.why_not(self.dyn_job(), [])
            self.assertIn("it needs 4", got)

    def test_exec_job_claims_world_cores_and_min(self):
        import subprocess
        from unittest import mock
        self.write_q({"world_cores": 4, "jobs": [self.dyn_job(min=2), self.fixed_job(cores=1)]})
        claims = []
        real = subprocess.run

        def fake_run(args, **kw):
            if args[0] == "git":
                return real(args, **kw)
            if str(rebuildq.CORES) in map(str, args) and "claim" in args:
                claims.append(list(map(str, args)))
                return subprocess.CompletedProcess(args, 0, stdout="4\n", stderr="")
            return subprocess.CompletedProcess(args, 0)

        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.object(rebuildq.inbox, "send", return_value="world"), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            rebuildq.exec_job("dyn")
            rebuildq.exec_job("fix")
        self.assertEqual(claims[0][claims[0].index("claim") + 1], "4")
        self.assertEqual(claims[0][claims[0].index("--min") + 1], "2")
        self.assertEqual(claims[1][claims[1].index("claim") + 1], "1")
        self.assertEqual(claims[1][claims[1].index("--min") + 1], "1")

    def test_status_shows_effective_cores(self):
        import contextlib
        import io
        from unittest import mock
        self.write_q({"world_cores": 4, "jobs": [self.dyn_job(), self.fixed_job(cores=3)]})
        with mock.patch.object(rebuildq.ledger, "load", return_value=(16, [])), \
                mock.patch.object(rebuildq.ledger, "prune", return_value=([], [])):
            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                rebuildq.status(as_json=True)
            data = json.loads(buf_json.getvalue())
            self.assertEqual(data["world_cores"], 4)
            self.assertEqual({j["id"]: j["cores"] for j in data["jobs"]}, {"dyn": 4, "fix": 3})

            buf_txt = io.StringIO()
            with contextlib.redirect_stdout(buf_txt):
                rebuildq.status(as_json=False)
            txt = buf_txt.getvalue()
            self.assertIn("world_cores: 4", txt)
            self.assertRegex(txt, r"dyn\s+ready\s+4\s+T-1")
            self.assertRegex(txt, r"fix\s+ready\s+3\s+T-2")

    def test_check_world_cores_and_omitted_job_cores(self):
        # valid: {cores} job without cores + fixed job with cores
        self.write_q({"world_cores": 6, "jobs": [self.dyn_job(), self.fixed_job(cores=1)]})
        self.assertEqual(rebuildq.check(), 0)
        self.write_q({"world_cores": 4, "jobs": [self.dyn_job(min=5)]})
        self.assertEqual(rebuildq.check(), 0)
        # missing world_cores refused even when every job has explicit cores
        self.write_q({"jobs": [self.fixed_job(cores=1)]})
        self.assertEqual(rebuildq.check(), 1)
        # out-of-range or non-int world_cores refused
        for bad_wc in (0, -1, 7, "6", True):
            self.write_q({"world_cores": bad_wc, "jobs": [self.dyn_job()]})
            self.assertEqual(rebuildq.check(), 1, f"should refuse world_cores={bad_wc!r}")
        # non-{cores} job without cores refused
        self.write_q({"world_cores": 6, "jobs": [{"id": "nocores", "what": "x", "cmd": ["{py}", str(self.script)]}]})
        self.assertEqual(rebuildq.check(), 1)

    def test_any_time_no_night_block_and_check_refuses_when(self):
        # T-6125: country adds are ready at any hour, and removed "when" is refused as an unknown field.
        self.assertEqual(rebuildq.job_status({"id": "c", "kind": "country"}, {"jobs": {}})[0], "ready")
        self.write_q({"world_cores": 6, "jobs": [self.fixed_job("c", kind="country")]})
        self.assertEqual(rebuildq.check(), 0)
        self.write_q({"world_cores": 6, "jobs": [self.fixed_job("a", when="any")]})
        self.assertEqual(rebuildq.check(), 1)


class RealTreeRefused(unittest.TestCase):
    """T-5715: no path into the real main tree while a test or a worker run is going."""

    def test_test_without_its_root_is_refused(self):
        from unittest import mock
        import twpaths
        import shared_lock
        with mock.patch.dict(os.environ, {twpaths.OVERRIDE: ""}):
            for name in rebuildq.ROOT_PATHS:
                with self.assertRaises(twpaths.Refused):
                    getattr(rebuildq, name)
            for fn in (twpaths.tree, lambda: shared_lock._dir(None)):
                with self.assertRaises(twpaths.Refused):
                    fn()

    def test_worker_run_gets_the_ledger_not_the_main_tree(self):
        from unittest import mock
        import twpaths
        with mock.patch.dict(os.environ, {twpaths.OVERRIDE: "", "TW_WORKER_RUN": "run-a"}), \
                mock.patch.object(twpaths, "in_test", return_value=False):
            self.assertTrue((twpaths.maps() / ".git").exists())
            self.assertEqual(twpaths.tree(), testroot._TW)   # its own tree
            for fn in (twpaths.main, twpaths.data):
                with self.assertRaises(twpaths.Refused):
                    fn()


class DirectMessages(unittest.TestCase):
    """T-6002: every queue end sends one direct message via inbox.send, plus spawn-token, write-on-change, and .err cleanup."""

    def setUp(self):
        from unittest import mock
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.jobs = [
            {"id": "j1", "task": "T-1", "what": "one", "cmd": ["{py}", "x.py"], "cores": 1},
            {"id": "j2", "task": "T-2", "what": "two", "cmd": ["{py}", "x.py"], "cores": 1},
        ]
        rebuildq.QUEUE.write_text(json.dumps({"jobs": self.jobs}), encoding="utf-8")
        self.sent = []
        p = mock.patch.object(rebuildq.inbox, "send", side_effect=lambda text, **kw: (self.sent.append(text), "world")[1])
        p.start()
        self.addCleanup(p.stop)

    def write_state(self, st):
        rebuildq.STATE.write_text(json.dumps(st), encoding="utf-8")

    def _run_exec(self, job, printed, rc, freeze_err=None, queue=None, fit_held=None, settle_rc=0):
        import subprocess
        from unittest import mock
        real = subprocess.run

        def fake_run(args, **kw):
            if args[0] == "git":
                return real(args, **kw)
            if str(rebuildq.CORES) in map(str, args):
                return subprocess.CompletedProcess(args, 0, stdout="1\n", stderr="")
            if "stamps" in args:
                return subprocess.CompletedProcess(args, 0)
            if "freeze" in args:
                if freeze_err:
                    print(freeze_err, file=kw["stdout"], flush=True)
                return subprocess.CompletedProcess(args, int(bool(freeze_err)))
            if "settle" in args:
                kw["stdout"].write(rebuildq.run_report.fit_line(fit_held or []) + "\n")
                return subprocess.CompletedProcess(args, settle_rc)
            kw["stdout"].write(printed + "\n")
            return subprocess.CompletedProcess(args, rc)

        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.object(rebuildq, "load_queue", return_value=queue or [job, *self.jobs[1:]]), \
                mock.patch.object(rebuildq.run_commit, "commit", return_value=("ok", None)), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            return rebuildq.exec_job(job["id"])

    def test_fit_held_releases_after_and_survives_log_recovery(self):
        from unittest import mock
        job, later = self.jobs
        job.update(writes=["packs"], locks="own", backup=False)
        later["after"] = [job["id"]]
        results = "\n".join(rebuildq.run_report.fit_line([cc]) for cc in ("IT", "CH"))
        with mock.patch.object(rebuildq.fit_board, "held", return_value={"CH": ["trips"], "DE": ["far"]}) as held:
            self._run_exec(job, results, 0)
            self.assertFalse(rebuildq.STOP.exists())
            st = rebuildq.load_state()
            self.assertEqual(st["jobs"]["j1"]["fit_held"], ["CH", "IT"])
            self.assertEqual(rebuildq.ended_from_logs()["j1"]["status"], "fit held")
            held.return_value = {"CH": ["trips"]}
            self.assertEqual(rebuildq.job_status(job, st)[0], "fit held")
            self.assertEqual(rebuildq.job_status(later, st)[0], "blocked")
            held.return_value = {"DE": ["trips"]}
            self.assertEqual(rebuildq.job_status(job, st), ("done", ""))
            self.assertEqual(rebuildq.job_status(later, st)[0], "ready")

    def test_tunisia_is_done_without_inheriting_holds_or_blocking_after(self):
        from unittest import mock
        job, later = self.jobs
        (self.root / "pipeline").mkdir(exist_ok=True)
        row = dict(id="tun", iso2="TN", units={"x": [1]})
        (self.root / "pipeline/world_plan.json").write_text(json.dumps(dict(metros=[row])))
        job.update(cmd=["{py}", "-I", "trainworld/pipeline/world_run.py", "rebuild", "T-1", "TN"],
                   writes=["packs"], locks="own", backup=False)
        later["after"] = [job["id"]]
        with mock.patch.object(rebuildq.fit_board, "held", return_value={"CH": [], "LU": []}) as held, \
                mock.patch.object(rebuildq, "finish_data") as finish:
            self._run_exec(job, "shipped: tun", 0)
            st = rebuildq.load_state()
            self.assertEqual(rebuildq.job_status(job, st)[0], "done")
            self.assertEqual(rebuildq.job_status(later, st)[0], "ready")
            held.assert_not_called()
            finish.assert_not_called()

    def test_settle_failure_fails_the_job(self):
        job = dict(self.jobs[0], writes=["packs"], backup=False)
        self._run_exec(job, "ok", 0, settle_rc=1)
        self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "failed")

    def test_sweep_after_yes_releases_job_and_prunes_old_backup(self):
        from unittest import mock
        board = rebuildq.fit_board
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        self.jobs[0]["writes"] = ["packs"]
        rebuildq.QUEUE.write_text(json.dumps({"jobs": self.jobs}), encoding="utf-8")
        self.write_state({"jobs": {"j1": {"status": "fit held", "fit_held": ["CH"]}}})
        rows = []
        board.update(rows, dict(country="CH", state="live", chosen=True, live={"trips": dict(real=None, model=1)}))
        board.save(self.root, rows)
        self.assertEqual(board.held(self.root), {"CH": ["trips"]})
        with mock.patch.object(board, "ROOT", self.root), mock.patch.object(sys, "argv", ["fit_board.py", "yes", "CH"]), \
                mock.patch.object(sys, "path", sys.path.copy()), mock.patch.object(rebuildq.freeze, "live_runs", return_value=["batch"]):
            board.main()
        self.assertTrue(old.exists())
        self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "fit held")
        rebuildq.sweep_dead()
        self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "done")
        self.assertFalse(old.exists())

    def test_queue_settle_holds_keep_backup(self):
        from unittest import mock
        job = dict(self.jobs[0], writes=["packs"])
        with mock.patch.object(rebuildq, "backup", return_value=("dir", "contents")), \
                mock.patch.object(rebuildq, "prune_backup") as prune:
            self._run_exec(job, "ok", 0, fit_held=["IT"])
            self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "fit held")
            self._run_exec(job, "ok", 0, freeze_err="refused")
            prune.assert_not_called()

    def test_tables_exclude_compiled_income(self):
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(rebuildq.main(["tables"]), 0)
        self.assertNotIn(rebuildq.COMPILED_TABLE, rebuildq.run_commit.OUTPUTS)
        self.assertCountEqual(out.getvalue().splitlines(), rebuildq.run_commit.OUTPUTS)

    def test_busy_refuses_only_job_code_for_live_jobs(self):
        import contextlib
        import io
        from unittest import mock

        self.write_state({"jobs": {"j1": dict(status="running", pid=123, started="yesterday", log="j1.log")}})
        with mock.patch.object(rebuildq, "pid_alive", return_value=True) as alive, \
                mock.patch.object(rebuildq.freeze, "live_runs", return_value=["batch-a"]) as runs, \
                mock.patch.object(rebuildq.shared_lock, "who", return_value={"what": "world_run a: the run job j1"}):
            self.assertIsNone(rebuildq.busy(["app/foo", "tools/a.py", "checks/a.mjs", "docs/a.md", "pipeline/a.md",
                                             "pipeline/world_plan.json", r"trainworld\pipeline\borders.json",
                                             "checks/fixtures/x.save", r"trainworld\checks\fixtures\y.save",
                                             "checks/walk-cameras.json", "checks/ceiling/t1056_ceiling.rs",
                                             "checks/doc_lint.py", r"trainworld\checks\country_preflight.py",
                                             "sim/src/track/ways.rs"]))
            for path in ("pipeline/x.py", *rebuildq.JOB_CHECKS, r"trainworld\checks\t2213_packs_load.py",
                         "app/src/game/countryIncome.json", r"trainworld\app\src\game\countryIncome.json"):
                reason = rebuildq.busy([path])
                self.assertIn("j1 started yesterday", reason)
                self.assertIn("j1.log", reason)
                self.assertNotIn("batch-a", reason)
            runs.return_value = []
            for live in (True, False):
                alive.return_value = live
                with mock.patch.object(sys, "stdin", io.StringIO("trainworld/pipeline/world_run.py\n")), \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(rebuildq.main(["busy"]), int(live))
                if live:
                    self.assertIn("rebuildq.py pause", out.getvalue())
                else:
                    self.assertEqual(out.getvalue(), "")

    def test_job_checks_holds_every_check_the_pipeline_names(self):
        """world_run.py and light_pass.py run a script by its quoted name; the rest is imports, also from one listed check to another."""
        import re
        from pathlib import Path

        tw = Path(rebuildq.__file__).resolve().parents[1]
        code = [p for p in (tw / "pipeline").rglob("*.py") if not p.name.startswith("test_")]
        text = "\n".join(p.read_text(encoding="utf-8") for p in [*code, *(tw / f for f in rebuildq.JOB_CHECKS if f.endswith(".py"))])
        used = {f"checks/{p.name}" for p in (tw / "checks").glob("*.py")
                if re.search(rf"""["']{p.stem}(?:\.py)?["']|^\s*(?:import|from) (?:.*, )?{p.stem}\b""", text, re.M)}
        self.assertIn("checks/pack_gate.py", used)
        self.assertLessEqual(used, set(rebuildq.JOB_CHECKS))
        self.assertEqual([f for f in rebuildq.JOB_CHECKS if not (tw / f).is_file()], [])

    def test_busy_names_a_hand_run(self):
        from unittest import mock

        with mock.patch.object(rebuildq.freeze, "live_runs", return_value=["batch-a"]), \
                mock.patch.object(rebuildq.shared_lock, "who", return_value={"pid": 123, "what": "the run"}):
            self.assertIn("batch-a held by pid 123", rebuildq.busy(["checks/pack_gate_fleet.json"]))

    def test_job_leases_one_sim_across_settle_and_freeze_outside_landing_waits(self):
        import contextlib
        from unittest import mock
        job = dict(self.jobs[0], writes=["packs"], backup=False)
        board, sb = rebuildq.fit_board, rebuildq.simbin
        cache = self.root.parent / "frozen"
        (self.root / "sim").mkdir()
        (self.root / "sim/Cargo.toml").touch()
        top = cache / sb.sim_hash(self.root / "sim")
        held = rebuildq.shared_lock.held

        @contextlib.contextmanager
        def trace_lock(name, *args, **kw):
            with held(name, *args, **kw):
                if name == "packs":
                    events.append("lock")
                yield
            if name == "packs":
                events.append("unlock")

        def wait(root, say):
            self.assertEqual(root, self.root)
            events.append((rebuildq.load_state()["jobs"]["j1"]["status"], "wait"))

        def run(cmd, out, env):
            self.assertNotIn("TW_RUN_ROOT", env)
            self.assertNotIn("TW_CODE_DIR", env)
            if "step" in cmd:
                self.assertEqual(cmd[2], str(self.root / "pipeline/world_run.py"))
                self.assertEqual((env["TW_SIM_DIR"], env["TW_CARGO_TARGET_DIR"]), (str(top / "sim"), str(top / "target")))
            if "stamps" in cmd:
                self.assertEqual(cmd[4:6], ["fit_board", "stamps"])
                before.append(cmd[-1])
                return 0
            if "freeze" in cmd:
                self.assertEqual(cmd[4:], ["freeze", "--locked", "--label", "rebuildq j1"])
                with mock.patch.dict(os.environ, env), mock.patch.object(rebuildq.freeze, "ROOT", self.root):
                    try:
                        rebuildq.freeze.main(cmd[5:])
                    except SystemExit as exc:
                        print(exc, file=out, flush=True)
                        return 1
                return 0
            if "settle" in cmd:
                self.assertEqual(cmd[4:], ["fit_board", "settle", "--before", *before])
            events.append("settle" if "settle" in cmd else "write")
            paths.append((env["TW_SIM_DIR"], env["TW_CARGO_TARGET_DIR"]))
            return 0

        def freeze(*args):
            events.append(("freeze", sb._key_in_use(cache, top.name)))
            if refused:
                raise SystemExit("refused")

        for refused in (False, True):
            events, paths, before = [], [], []
            board.save(self.root, [dict(country=c, state="live", live={}, error="retry") for c in ("XX", "YY")])
            with self.subTest(refused=refused), mock.patch.dict(os.environ, TW_SIM_DIR="", TW_CARGO_TARGET_DIR="other"), \
                    mock.patch.object(rebuildq, "load_queue", return_value=[job]), \
                    mock.patch.object(rebuildq.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="1\n")), \
                    mock.patch.object(rebuildq, "run_logged", side_effect=run), \
                    mock.patch.object(rebuildq.shared_lock, "held", side_effect=trace_lock), \
                    mock.patch.object(sb, "sim_cache_dir", return_value=cache), mock.patch.object(sb, "link_into"), \
                    mock.patch.object(rebuildq.shared_lock, "wait_landing", side_effect=wait), \
                    mock.patch.object(sb, "build", return_value=("program", None)) as build, \
                    mock.patch.object(board, "measure", side_effect=ValueError("no survey")) as measure, \
                    mock.patch.object(rebuildq.freeze, "_freeze", side_effect=freeze), \
                    mock.patch.object(rebuildq.run_commit, "commit", side_effect=lambda *a, **k: events.append("sync") or ("ok", None)):
                rebuildq.exec_job(job["id"])
                self.assertEqual(events, [("running", "wait"), ("running", "wait"), "lock", "write", "settle",
                                          ("freeze", True), "unlock", "sync"])
                self.assertFalse(sb._key_in_use(cache, top.name))
                self.assertEqual(paths, [(str(top / "sim"), str(top / "target"))] * 2)
                build.assert_called_once_with(self.root, "trip_bands", sim=paths[0][0], target=paths[0][1],
                                              jobs=os.environ.get("TW_CORES", "1"))
                self.assertEqual([c.kwargs["binary"] for c in measure.call_args_list], ["program", "program"])
                self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "not frozen" if refused else "done")

    def test_exec_end_sends_once(self):
        # failed
        self._run_exec(self.jobs[0], "KeyError: 'boom'", 1)
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(self.sent[0].startswith('[rebuildq, automatic] j1 (T-1) failed: "KeyError: \'boom\'"'))
        self.assertIn("| log ", self.sent[0])

        # faulted
        self.sent.clear()
        self._run_exec(self.jobs[0], "RUN FAULT: sim/ did not compile", 2)
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(self.sent[0].startswith('[rebuildq, automatic] j1 (T-1) faulted: "RUN FAULT: sim/ did not compile"'))

        # not frozen
        self.sent.clear()
        data_job = {**self.jobs[0], "writes": ["packs"], "backup": False}
        self._run_exec(data_job, "ok", 0, freeze_err="pack_fit is false")
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(self.sent[0].startswith('[rebuildq, automatic] j1 (T-1) not frozen: "pack_fit is false"'))

        # done
        self.sent.clear()
        self._run_exec(self.jobs[0], "ok", 0)
        self.assertEqual(len(self.sent), 1)
        self.assertTrue(self.sent[0].startswith("[rebuildq, automatic] j1 (T-1) done"))

        # multi-line / >300-char reason clipped to one quoted line of at most 300 chars
        self.sent.clear()
        long_reason = "line1\nline2 " + ("x" * 400)
        msg = rebuildq._job_msg("j1", self.jobs[0], {"status": "faulted", "why": long_reason})
        self.assertNotIn("\n", msg)
        self.assertTrue(msg.startswith('[rebuildq, automatic] j1 (T-1) faulted: "line1 line2 '))
        quoted = msg.split('"', 2)[1]
        self.assertEqual(len(quoted), 300)

    def test_exec_end_notes_runner_gone(self):
        # Runner lock not held -> message notes no runner + ready count (j2 is ready).
        with rebuildq.shared_lock.held("rebuildq-runner", "test", root=self.root):
            self._run_exec(self.jobs[0], "ok", 0)
        self.assertNotIn("no runner is running", self.sent[-1])

        self.sent.clear()
        self._run_exec(self.jobs[0], "ok", 0)
        self.assertIn("no runner is running; 1 jobs ready", self.sent[-1])

    def test_run_sends_on_every_return(self):
        from unittest import mock
        # 1. nothing left to start
        with mock.patch.object(rebuildq, "load_queue", return_value=[]):
            self.assertEqual(rebuildq.run(), 0)
        self.assertEqual(self.sent, ['[rebuildq, automatic] runner ended: "nothing left to start"'])

        # 2. STOP written during tick
        self.sent.clear()
        def write_stop(spawned=None):
            rebuildq.STOP.write_text("paused for maintenance", encoding="utf-8")
            return "waits"
        with mock.patch.object(rebuildq, "tick", side_effect=write_stop):
            self.assertEqual(rebuildq.run(), 0)
        self.assertEqual(self.sent, ['[rebuildq, automatic] runner ended: "stopped: paused for maintenance"'])

        # 3. raised exception
        self.sent.clear()
        rebuildq.STOP.unlink(missing_ok=True)
        with mock.patch.object(rebuildq, "tick", side_effect=RuntimeError("X")):
            with self.assertRaises(RuntimeError):
                rebuildq.run()
        self.assertEqual(self.sent, ['[rebuildq, automatic] runner ended: "raised: RuntimeError: X"'])

        self.sent.clear()
        rebuildq.main(["pause"])
        self.assertTrue(rebuildq.STOP.exists())
        with rebuildq.shared_lock.held("rebuildq-runner", "test", root=self.root):
            self.assertEqual(rebuildq.run(), 0)
        self.assertFalse(rebuildq.STOP.exists())
        self.assertEqual(len(self.sent), 1)
        self.assertIn("live runner carries on", self.sent[0])

        # 5. refused: STOP present and retry refused -> "runner not started" (not "runner ended")
        self.sent.clear()
        rebuildq.STOP.write_text("prior fault", encoding="utf-8")
        with mock.patch.object(rebuildq, "retry", return_value=False):
            self.assertEqual(rebuildq.run(), 1)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("runner not started", self.sent[0])
        self.assertNotIn("runner ended", self.sent[0])
        self.assertIn("STOP", self.sent[0])

    def test_dead_job_sent_once(self):
        from unittest import mock
        self.write_state({"jobs": {"j1": {"status": "running", "pid": 999999, "started": "2026-12-09T10:00:01"}}})
        with mock.patch.object(rebuildq, "pid_alive", return_value=False), \
                mock.patch.object(rebuildq, "why_not", return_value="waits"):
            rebuildq.tick()
            rebuildq.tick()
        self.assertEqual(len(self.sent), 1)
        self.assertIn('[rebuildq, automatic] j1 (T-1) failed: "its process died"', self.sent[0])

        # sweep_dead() directly (as handoff.py status calls it) also marks and sends once.
        self.sent.clear()
        self.write_state({"jobs": {"j2": {"status": "running", "pid": 999999, "started": "2026-12-09T10:00:01"}}})
        with mock.patch.object(rebuildq, "pid_alive", return_value=False):
            rebuildq.sweep_dead()
            rebuildq.sweep_dead()
        self.assertEqual(len(self.sent), 1)
        self.assertIn('[rebuildq, automatic] j2 (T-2) failed: "its process died"', self.sent[0])

    def test_corrupt_queue_file_does_not_lose_end_messages(self):
        from unittest import mock
        # Corrupt rebuildq.json during sweep_dead -> still sends with task "-".
        rebuildq.QUEUE.write_text("{half-written", encoding="utf-8")
        self.write_state({"jobs": {"j1": {"status": "running", "pid": 999999, "started": "2026-12-09T10:00:01"}}})
        with mock.patch.object(rebuildq, "pid_alive", return_value=False):
            rebuildq.sweep_dead()
        self.assertEqual(len(self.sent), 1)
        self.assertIn('[rebuildq, automatic] j1 (-) failed: "its process died"', self.sent[0])

        # Corrupt rebuildq.json during reap_spawned -> still sends with task "-".
        self.sent.clear()
        err = rebuildq.STATE_DIR / "exec-j2.err"
        err.write_text("SyntaxError: bad\n", encoding="utf-8")
        p = mock.Mock(pid=3333)
        p.poll.return_value = 1
        rebuildq.reap_spawned([("j2", p, err, "tok2")])
        self.assertEqual(len(self.sent), 1)
        self.assertIn('[rebuildq, automatic] j2 (-) faulted: "exec crashed before it started: SyntaxError: bad"', self.sent[0])

        # snapshot() failing after exec_job's end() -> still sends done message.
        self.sent.clear()
        with mock.patch.object(rebuildq, "snapshot", side_effect=ValueError("corrupt queue")):
            self._run_exec(self.jobs[0], "ok", 0)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("[rebuildq, automatic] j1 (T-1) done", self.sent[0])
        self.assertIn("no runner is running", self.sent[0])

    def test_begun_job_killed_is_not_a_spawn_fault(self):
        from unittest import mock
        tok = "tok123"
        self.write_state({"jobs": {"j1": {"status": "running", "pid": 222, "spawn": tok, "started": "2026-12-09T10:00:00"}}})
        err = rebuildq.STATE_DIR / "exec-j1.err"
        err.write_text("killed\n", encoding="utf-8")
        proc = mock.Mock(pid=111)  # launcher pid != child pid 222
        proc.poll.return_value = 1
        spawned = [("j1", proc, err, tok)]
        rebuildq.reap_spawned(spawned)
        self.assertEqual(spawned, [])
        self.assertFalse(err.exists())
        self.assertFalse(rebuildq.STOP.exists())
        self.assertEqual(self.sent, [])
        self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "running")
        with mock.patch.object(rebuildq, "pid_alive", return_value=False), \
                mock.patch.object(rebuildq, "why_not", return_value="waits"):
            rebuildq.tick()
        self.assertEqual(len(self.sent), 1)
        self.assertIn("its process died", self.sent[0])

    def test_crash_before_begin_is_a_fault(self):
        from unittest import mock
        # Exit 0: quiet wait, no message, .err deleted.
        err0 = rebuildq.STATE_DIR / "exec-j0.err"
        err0.write_text("no cores\n", encoding="utf-8")
        p0 = mock.Mock(pid=1111)
        p0.poll.return_value = 0
        spawned = [("j0", p0, err0, "tok0")]
        rebuildq.reap_spawned(spawned)
        self.assertEqual(spawned, [])
        self.assertFalse(err0.exists())
        self.assertFalse(rebuildq.STOP.exists())
        self.assertEqual(self.sent, [])

        # Non-zero exit with no record carrying token -> faulted + STOP + one message + .err deleted + preserves `again`.
        self.write_state({"jobs": {"j1": {"again": "my diagnosis"}}})
        err1 = rebuildq.STATE_DIR / "exec-j1.err"
        err1.write_text("Traceback...\nImportError: no module foo\n", encoding="utf-8")
        p1 = mock.Mock(pid=2222)
        p1.poll.return_value = 1
        spawned = [("j1", p1, err1, "tok1")]
        rebuildq.reap_spawned(spawned)
        self.assertEqual(spawned, [])
        self.assertFalse(err1.exists())
        rec = rebuildq.load_state()["jobs"]["j1"]
        self.assertEqual(rec["status"], "faulted")
        self.assertEqual(rec["again"], "my diagnosis")
        self.assertIn("ImportError: no module foo", rec["why"])
        self.assertTrue(rebuildq.STOP.exists())
        self.assertEqual(len(self.sent), 1)
        self.assertIn('[rebuildq, automatic] j1 (T-1) faulted: "exec crashed before it started: ImportError: no module foo"', self.sent[0])

    def test_exec_two_args_still_runs(self):
        import subprocess
        from unittest import mock
        real = subprocess.run
        def fake_run(args, **kw):
            if args[0] == "git":
                return real(args, **kw)
            if str(rebuildq.CORES) in map(str, args):
                return subprocess.CompletedProcess(args, 0, stdout="1\n", stderr="")
            return subprocess.CompletedProcess(args, 0)
        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            rc = rebuildq.main(["exec", "j1"])
        self.assertEqual(rc, 0)
        self.assertEqual(rebuildq.load_state()["jobs"]["j1"]["status"], "done")
        self.assertEqual(len(self.sent), 1)

    def test_quiet_poll_does_not_write(self):
        raw = '{"jobs":{"j1":{"status":"done","ended":"2026-12-09T10:00:00"}}}'
        rebuildq.STATE.write_text(raw, encoding="utf-8")
        os.utime(rebuildq.STATE, (1_700_000_000, 1_700_000_000))
        before_mtime = rebuildq.STATE.stat().st_mtime
        rebuildq.change_state(rebuildq.mark_dead)
        self.assertEqual(rebuildq.STATE.stat().st_mtime, before_mtime)
        self.assertEqual(rebuildq.STATE.read_text(encoding="utf-8"), raw)


class RowOverlap(unittest.TestCase):
    """T-6161: check and tick refuse two unfinished jobs building the same rows unless folded_into or again_after."""

    def setUp(self):
        from unittest import mock
        import collections
        self.root = testroot.make(self)
        rebuildq.STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.wr = self.root / "world_run.py"
        self.wr.write_text("", encoding="utf-8")
        self.ps1 = self.root / "kit.ps1"
        self.ps1.write_text("", encoding="utf-8")
        self.bc = self.root / "build_city.py"
        self.bc.write_text("", encoding="utf-8")
        (self.root / "pipeline").mkdir(exist_ok=True)
        ids = ("a", "b", "c", "ank", "hyd", "prep")
        rows = [dict(id=i, iso2="XX", units={"x": [1]}) for i in ids]
        (self.root / "pipeline/world_plan.json").write_text(json.dumps(dict(metros=rows)))
        game = self.root / "app/src/game"
        game.mkdir(parents=True, exist_ok=True)
        (game / "registry.json").write_text(json.dumps(dict(cities=[dict(id=i, country="XX") for i in ids])))
        usage = collections.namedtuple("usage", "total used free")
        for obj, name, val in ((rebuildq.ledger, "load_waiting", []),
                               (rebuildq.ledger, "load", (16, [])),
                               (rebuildq.ledger, "prune", ([], [])),
                               (rebuildq.ledger, "claimed", 0),
                               (rebuildq.shutil, "disk_usage", usage(0, 0, 200e9))):
            p = mock.patch.object(obj, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def write_q(self, jobs):
        rebuildq.QUEUE.write_text(json.dumps({"world_cores": 6, "jobs": jobs}), encoding="utf-8")

    def write_state(self, st):
        rebuildq.STATE.write_text(json.dumps(st), encoding="utf-8")

    def wr_job(self, jid, args, **kw):
        return {"id": jid, "task": "T-1", "what": jid, "cmd": ["{py}", str(self.wr), *args], "cores": 1, **kw}

    def test_overlap_and_folded_into(self):
        a = self.wr_job("ja", ["rebuild", "T-1", "a,b"])
        b = self.wr_job("jb", ["rebuild", "T-2", "b,c"])
        self.write_q([a, b])
        bad = rebuildq.problems()
        self.assertEqual(rebuildq.check(), 1)
        self.assertTrue(any("ja" in m and "jb" in m and "b" in m for m in bad), bad)

        # folded_into with a row the target lacks -> refused, naming the missing row
        self.write_q([a, {**b, "folded_into": "ja"}])
        bad = rebuildq.problems()
        self.assertEqual(rebuildq.check(), 1)
        self.assertTrue(any("c" in m and "ja" in m for m in bad), bad)

        a_full = self.wr_job("ja", ["rebuild", "T-1", "a,b,c"])
        self.write_q([a_full, {**b, "folded_into": "ja"}])
        self.assertEqual(rebuildq.check(), 0)

        # folded job with after on its own target is allowed
        self.write_q([a_full, {**b, "folded_into": "ja", "after": ["ja"]}])
        self.assertEqual(rebuildq.check(), 0)

        # folded job's other after dep must be done or in target's after chain
        prep = self.wr_job("prep", ["build", "T-3", "prep"])
        self.write_q([prep, a_full, {**b, "folded_into": "ja", "after": ["prep"]}])
        self.assertEqual(rebuildq.check(), 1)
        self.write_q([prep, {**a_full, "after": ["prep"]}, {**b, "folded_into": "ja", "after": ["prep"]}])
        self.assertEqual(rebuildq.check(), 0)

        # unreadable target with explicit rows is foldable too
        kit = {"id": "kit", "what": "k", "cmd": ["powershell", "-File", str(self.ps1)],
               "cores": 1, "writes": ["packs"], "rows": ["a", "b", "c"]}
        self.write_q([kit, {**b, "folded_into": "kit"}])
        self.assertEqual(rebuildq.check(), 0)

    def test_folded_into_refuses_unsafe_or_running_target(self):
        b = self.wr_job("jb", ["rebuild", "T-2", "b"], folded_into="ja")
        self.write_q([self.wr_job("ja", ["solve", "T-1", "a,b"]), b])
        self.assertEqual(rebuildq.check(), 1)
        # running target has already started -> refused
        self.write_q([self.wr_job("ja", ["rebuild", "T-1", "a,b"]), b])
        self.write_state({"jobs": {"ja": {"status": "running", "pid": os.getpid()}}})
        self.assertEqual(rebuildq.check(), 1)

    def test_finished_job_with_missing_script_does_not_fail_check(self):
        stale = {"id": "old", "what": "done", "cmd": ["{py}", str(self.root / "gone.py")], "cores": 1}
        live = self.wr_job("ja", ["rebuild", "T-1", "a"])
        self.write_q([stale, live])
        self.write_state({"jobs": {"old": {"status": "done"}}})
        self.assertEqual(rebuildq.check(), 0)

    def test_finished_or_running_pair_allowed(self):
        a = self.wr_job("ja", ["rebuild", "T-1", "b"])
        b = self.wr_job("jb", ["rebuild", "T-1", "b"])
        self.write_q([a, b])
        for st in ({"ja": {"status": "done"}},
                   {"ja": {"status": "failed", "why": "exit 1"}},
                   {"ja": {"status": "running", "pid": os.getpid()}}):
            self.write_state({"jobs": st})
            self.assertEqual(rebuildq.check(), 0, st)

    def test_folded_job_waits_then_ends_done_with_target_and_prunes_backup(self):
        import subprocess
        from unittest import mock
        a = self.wr_job("ja", ["rebuild", "T-1", "a,b"], task="T-1")
        b = self.wr_job("jb", ["rebuild", "T-1", "b"], task="T-1", folded_into="ja")
        later = self.wr_job("later", ["rebuild", "T-3", "b"], after=["ja", "jb"], again_after="ja")
        self.write_q([a, b, later])
        self.assertEqual(rebuildq.job_status(b, {"jobs": {}}), ("waits", "folded into ja"))

        # prune_backup skips jb folded into ja even when both share T-1
        old = make_backup("T-1", 1)
        make_backup("T-2", 2)
        make_backup("T-3", 3)
        what = rebuildq.prune_backup(a, [a, b], {"jobs": {}})
        self.assertIn("deleted", what)
        self.assertFalse(old.exists())

        real = subprocess.run

        def fake_run(args, **kw):
            if args[0] == "git":
                return real(args, **kw)
            if str(rebuildq.CORES) in map(str, args):
                return subprocess.CompletedProcess(args, 0, stdout="1\n", stderr="")
            return subprocess.CompletedProcess(args, 0)

        with mock.patch.object(rebuildq.subprocess, "run", fake_run), \
                mock.patch.object(rebuildq.inbox, "send", return_value="world"), \
                mock.patch.dict(os.environ, {"TW_SIM_DIR": str(self.root / "sim")}):
            rebuildq.exec_job("ja")
        st = rebuildq.load_state()["jobs"]
        self.assertEqual(st["ja"]["status"], "done")
        self.assertEqual(st["jb"]["status"], "done")
        self.assertEqual(st["jb"]["why"], "folded into ja")
        self.assertEqual(rebuildq.load_queue(), [later])
        self.assertEqual(rebuildq.snapshot()[0][0][1], "ready")
        self.assertEqual(rebuildq.problems(), [])
        self.assertEqual(rebuildq.main(["again", "ja"]), 1)
        self.write_q([b])
        self.write_state({"jobs": {"ja": st["ja"]}})
        self.assertTrue(any("folded_into ja" in p for p in rebuildq.problems()))

    def test_again_after_rules(self):
        a = self.wr_job("ja", ["rebuild", "T-3033", "hyd"])
        # same task -> refused
        b_same = self.wr_job("jb", ["rebuild", "T-3033", "hyd"], after=["ja"], again_after="ja")
        self.write_q([a, b_same])
        self.assertEqual(rebuildq.check(), 1)
        # different tag and in after -> allowed
        b_ok = self.wr_job("jb", ["rebuild", "T-5059", "hyd"], after=["ja"], again_after="ja")
        self.write_q([a, b_ok])
        self.assertEqual(rebuildq.check(), 0)
        # different tag but not in after -> refused
        b_no_after = self.wr_job("jb", ["rebuild", "T-5059", "hyd"], again_after="ja")
        self.write_q([a, b_no_after])
        self.assertEqual(rebuildq.check(), 1)

    def test_tick_refuses_overlap_writes_stop_and_sends_once(self):
        from unittest import mock
        a = self.wr_job("ja", ["rebuild", "T-1", "b"])
        b = self.wr_job("jb", ["rebuild", "T-1", "b"])
        self.write_q([a, b])
        sent = []
        with mock.patch.object(rebuildq.subprocess, "Popen") as popen, \
                mock.patch.object(rebuildq.inbox, "send", side_effect=lambda t, **kw: (sent.append(t), "world")[1]):
            res = rebuildq.tick()
        popen.assert_not_called()
        self.assertIn("stopped", res)
        self.assertTrue(rebuildq.STOP.exists())
        self.assertIn("ja", rebuildq.STOP.read_text(encoding="utf-8"))
        self.assertEqual(len(sent), 1)
        self.assertIn("queue check refused", sent[0])

    def test_unreadable_rows_required_and_readable_rows_refused(self):
        ps_no = {"id": "kit", "what": "k", "cmd": ["powershell", "-File", str(self.ps1)], "cores": 1, "writes": ["packs"]}
        self.write_q([ps_no])
        self.assertEqual(rebuildq.check(), 1)
        self.write_q([{**ps_no, "rows": ["ank"]}])
        self.assertEqual(rebuildq.check(), 0)
        wr_rows = self.wr_job("ja", ["rebuild", "T-1", "ank"], rows=["ank"])
        self.write_q([wr_rows])
        self.assertEqual(rebuildq.check(), 1)

    def test_named_job_checks_and_stamps_the_selected_entries(self):
        import contextlib
        import io
        game = self.root / "app/src/game"
        game.mkdir(parents=True, exist_ok=True)
        city = dict(id="seo", country="KR")
        (game / "registry.json").write_text(json.dumps(dict(cities=[city])))
        (self.root / "pipeline").mkdir(exist_ok=True)
        row = dict(id="seo", iso2="KR", units={"x": [1]})
        (self.root / "pipeline/world_plan.json").write_text(json.dumps(dict(metros=[row])))
        for kind in ("build", "solve", "rebuild"):
            job = self.wr_job("named", [kind, "T-1", "KR", "--jobs", "{cores}"], locks="own")
            self.write_q([job])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(rebuildq.problems(), [])
                self.assertEqual(output.getvalue(), "")
                self.assertEqual(rebuildq.check(), 0)
                self.assertEqual(output.getvalue().splitlines().count("named: 1 zones"), 1)
            cmd = job["cmd"].copy()
            self.assertEqual(rebuildq.job_entries(job, cmd), [job, city if kind == "solve" else row])
            self.assertEqual(cmd[4], "seo")
            job["cmd"].extend(["--why" if kind == "solve" else "--unknown", "123456789"])
            self.write_q([job])
            self.assertTrue(any("bad world_run args" in e for e in rebuildq.problems()))

    def test_country_overlap_includes_shipped_rows(self):
        (self.root / "pipeline").mkdir(exist_ok=True)
        metros = [
            {"id": "p1", "iso2": "XX", "status": "planned", "units": {"x": [1]}},
            {"id": "b1", "iso2": "XX", "status": "built", "units": {"x": [1]}},
            {"id": "g1", "iso2": "XX", "status": "gated", "units": {"x": [1]}},
            {"id": "s1", "iso2": "XX", "status": "shipped", "units": {"x": [1]}},
            {"id": "o1", "iso2": "YY", "status": "planned", "units": {"x": [1]}},
        ]
        (self.root / "pipeline" / "world_plan.json").write_text(json.dumps({"metros": metros}), encoding="utf-8")
        c = self.wr_job("cxx", ["rebuild", "T-1", "XX"])
        for hit in ("p1", "b1", "g1", "s1"):
            self.write_q([c, self.wr_job("j2", ["rebuild", "T-1", hit])])
            self.assertEqual(rebuildq.check(), 1, hit)
        for miss in ("o1",):
            self.write_q([c, self.wr_job("j2", ["rebuild", "T-1", miss])])
            self.assertEqual(rebuildq.check(), 0, miss)

    def test_finished_folded_pair_and_done_build_city_allowed(self):
        a = self.wr_job("ja", ["rebuild", "T-1", "b"])
        b = self.wr_job("jb", ["rebuild", "T-1", "b"], folded_into="ja")
        bc = {"id": "old-bc", "what": "old", "cmd": ["{py}", str(self.bc), "seo"],
              "cores": 1, "writes": ["packs"]}
        self.write_q([a, b, bc])
        self.write_state({"jobs": {"ja": {"status": "done"}, "jb": {"status": "done"}, "old-bc": {"status": "done"}}})
        self.assertEqual(rebuildq.check(), 0)

    def test_only_named_kinds_can_be_world_jobs(self):
        for args in ([], ["status"], ["stop", "job"], ["step", "light_pass"], ["unexpected", "T-1", "a"]):
            self.write_q([self.wr_job("bad", args)])
            self.assertTrue(any("bad world_run args" in e for e in rebuildq.problems()))

    def test_trailing_valued_flag_is_a_problem_not_traceback(self):
        bad_job = self.wr_job("badflag", ["build", "T-1", "a", "--jobs"])
        self.write_q([bad_job])
        bad = rebuildq.problems()
        self.assertEqual(rebuildq.check(), 1)
        self.assertTrue(any("badflag" in m for m in bad), bad)


if __name__ == "__main__":
    unittest.main()
