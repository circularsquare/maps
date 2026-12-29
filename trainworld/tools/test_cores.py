"""cores.py at the maps root: a claim made under a process that already holds one counts once (T-5774). The ledger is
the test's own; the processes and their parent links are real.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_cores.py
"""
import io
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testroot  # noqa: E402
import twpaths  # noqa: E402

CORES = Path(__file__).resolve().parents[2] / "cores.py"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# A job's process: it claims under its own pid, as agent_cargo.py does.
CHILD = """
import os, subprocess, sys
r = subprocess.run([sys.executable, sys.argv[1], "claim", "3", "inner", "--pid", str(os.getpid()), "--timeout", "0"],
                   capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
print(r.stdout, end="")
print(r.stderr, end="", file=sys.stderr)
sys.exit(r.returncode)
"""


def run(*args, env=None):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=60,
                          env=env, creationflags=NO_WINDOW)


def cores(*args, env=None):
    return run(CORES, *args, env=env)


class Nesting(unittest.TestCase):
    def setUp(self):
        testroot.make(self)

    def rows(self):
        return {c["name"]: c["cores"] for c in json.loads(twpaths.ledgers()["cores"].read_text())["claims"]}

    def granted(self, r):
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip().splitlines()[-1]

    def hold(self, n, name):
        self.assertEqual(self.granted(cores("claim", n, name, "--pid", os.getpid())), str(n))

    def test_a_childs_claim_is_inside_its_parents(self):
        cores("cap", 4)
        self.hold(4, "outer")       # the whole cap: a claim of its own would have to wait
        self.assertEqual(self.granted(run("-c", CHILD, CORES)), "4")
        self.assertEqual(self.granted(cores("claim", 2, "no-pid", "--timeout", 0)), "4")
        self.assertEqual(self.rows(), {"outer": 4})
        cores("release", "inner")
        self.assertEqual(self.rows(), {"outer": 4})

    def test_a_process_beside_the_holder_claims_and_waits_as_before(self):
        cores("cap", 4)
        holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
                                  creationflags=NO_WINDOW)
        self.addCleanup(holder.communicate)
        self.assertEqual(self.granted(cores("claim", 3, "beside", "--pid", holder.pid)), "3")
        self.assertEqual(cores("claim", 2, "mine", "--pid", os.getpid(), "--timeout", 0).returncode, 2)
        self.hold(1, "mine")
        self.hold(1, "mine")        # the holder itself is not inside its own claim: the name is replaced
        self.assertEqual(self.rows(), {"beside": 3, "mine": 1})
        holder.communicate()
        cores("list")
        self.assertEqual(self.rows(), {"mine": 1})

    @unittest.skipUnless(os.name == "nt", "Git Bash")
    def test_a_claim_under_a_git_bash_script(self):
        # not which("bash"), which can find WSL's
        bash = next(p / "bin" / "bash.exe" for p in Path(shutil.which("git")).resolve().parents
                    if (p / "bin" / "bash.exe").is_file())
        script = ('"$0" "$1" claim 4 timing --pid "$(cat /proc/$$/winpid)" && "$0" -c "$2" "$1"; code=$?; '
                  '"$0" "$1" release inner >/dev/null; exit $code')
        r = subprocess.run([bash, "-c", script, Path(sys.executable).as_posix(), CORES.as_posix(), CHILD],
                           capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
        self.assertEqual(self.granted(r), "4", r.stdout)
        self.assertEqual(self.rows(), {"timing": 4})


class OneProgram(unittest.TestCase):
    def setUp(self):
        testroot.make(self)

    def test_a_trees_copy_hands_over_to_the_one_beside_the_ledger(self):
        main_copy = twpaths.ledgers()["cores"].parent / "cores.py"
        main_copy.write_text("import sys\nprint('main copy', sys.argv[1:], __name__)\n")
        r = cores("claim", 2, "job")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "main copy ['claim', '2', 'job'] __main__"), r.stderr)


class Pools(unittest.TestCase):
    """T-5935: TW_CORE_POOL tags claims and enforces per-pool caps under the ledger lock."""

    def setUp(self):
        testroot.make(self)

    def env(self, pool=None, claim_pid=None):
        e = {k: v for k, v in os.environ.items() if k not in ("TW_CORE_POOL", "TW_CLAIM_PID")}
        if pool is not None:
            e["TW_CORE_POOL"] = pool
        if claim_pid is not None:
            e["TW_CLAIM_PID"] = str(claim_pid)
        return e

    def claims(self):
        return json.loads(twpaths.ledgers()["cores"].read_text())["claims"]

    def test_world_pool_enforced_and_shown_in_list(self):
        cores("cap", 14, env=self.env())
        r1 = cores("claim", 4, "t5548j", "--timeout", 0, "jp fit", env=self.env("world"))
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r1.stdout.strip().splitlines()[-1], "4")
        # 4 of 6 used: wanting 4 fails under pool cap even though 10 of 14 are free
        r2 = cores("claim", 4, "rq-es", "--timeout", 0, env=self.env("world"))
        self.assertEqual(r2.returncode, 2)
        self.assertIn("pool world cap 6", r2.stderr)
        # --min 2 gets the remaining 2 of the pool
        r3 = cores("claim", 4, "rq-es", "--min", 2, "--timeout", 0, env=self.env("world"))
        self.assertEqual(r3.returncode, 0, r3.stderr)
        self.assertEqual(r3.stdout.strip().splitlines()[-1], "2")
        by_name = {c["name"]: c for c in self.claims()}
        self.assertEqual(by_name["t5548j"].get("pool"), "world")
        self.assertEqual(by_name["rq-es"].get("pool"), "world")
        listed = cores("list", env=self.env()).stdout
        self.assertIn("[world]", listed)
        self.assertIn("world 6/6", listed)

    def test_pool_flag_and_unknown_pool_refused(self):
        cores("cap", 14, env=self.env())
        r1 = cores("claim", 4, "hand-run", "--pool", "world", "--timeout", 0, env=self.env())
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(self.claims()[0].get("pool"), "world")
        r_bad_flag = cores("claim", 2, "x", "--pool", "World", "--timeout", 0, env=self.env())
        self.assertNotEqual(r_bad_flag.returncode, 0)
        self.assertIn("unknown pool", r_bad_flag.stderr)
        r_bad_env = cores("claim", 2, "x", "--timeout", 0, env=self.env("wrold"))
        self.assertNotEqual(r_bad_env.returncode, 0)
        self.assertIn("unknown pool", r_bad_env.stderr)

    def test_claim_pid_nests_child_claims_inside_world_hand_claim(self):
        cores("cap", 14, env=self.env())
        e = self.env(pool="world", claim_pid=os.getpid())
        # Hand claim without --pid records TW_CLAIM_PID and fills the 6-core world pool
        r1 = cores("claim", 6, "t5548j", "--timeout", 0, env=e)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(self.claims()[0]["pid"], os.getpid())
        # A child process claiming with its own --pid nests inside t5548j instead of blocking on the full pool
        r_child = run("-c", CHILD, CORES, env=e)
        self.assertEqual(r_child.returncode, 0, r_child.stderr)
        self.assertEqual(r_child.stdout.strip().splitlines()[-1], "6")
        self.assertEqual(len(self.claims()), 1)
        # Resizing the same hand claim replaces it instead of falsely nesting inside itself
        r_resize = cores("claim", 4, "t5548j", "--timeout", 0, env=e)
        self.assertEqual(r_resize.returncode, 0, r_resize.stderr)
        self.assertEqual(r_resize.stdout.strip().splitlines()[-1], "4")
        self.assertEqual(self.claims()[0]["cores"], 4)

    def test_claim_pid_ignored_when_not_an_ancestor(self):
        cores("cap", 14, env=self.env())
        sibling = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
                                   creationflags=NO_WINDOW)
        self.addCleanup(sibling.communicate)
        r = cores("claim", 2, "orphan", "--timeout", 0, env=self.env(pool="world", claim_pid=sibling.pid))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIsNone(self.claims()[0]["pid"])

    def test_separate_hand_claims_do_not_nest_and_unpooled_ignores_claim_pid(self):
        cores("cap", 10, env=self.env())
        # Untagged worker ignores TW_CLAIM_PID: two hand claims both record pid=None and both count against cap
        eu = self.env(claim_pid=os.getpid())
        self.assertEqual(cores("claim", 4, "a", "--timeout", 0, env=eu).returncode, 0)
        self.assertEqual(cores("claim", 4, "b", "--timeout", 0, env=eu).returncode, 0)
        self.assertEqual({c["name"]: c["pid"] for c in self.claims()}, {"a": None, "b": None})
        self.assertEqual(cores("claim", 4, "c", "--timeout", 0, env=eu).returncode, 2)
        cores("release", "a", env=eu)
        cores("release", "b", env=eu)
        # World worker's separate hand claims do not nest inside each other via TW_CLAIM_PID
        ew = self.env(pool="world", claim_pid=os.getpid())
        self.assertEqual(cores("claim", 4, "w1", "--timeout", 0, env=ew).returncode, 0)
        self.assertEqual(cores("claim", 2, "w2", "--timeout", 0, env=ew).returncode, 0)
        self.assertEqual({c["name"]: c["cores"] for c in self.claims()}, {"w1": 4, "w2": 2})
        r3 = cores("claim", 2, "w3", "--timeout", 0, env=ew)
        self.assertEqual(r3.returncode, 2)
        self.assertIn("pool world cap 6", r3.stderr)

    def test_world_claim_nested_in_untagged_outer_is_capped_and_counted_in_pool(self):
        cores("cap", 10, env=self.env())
        self.assertEqual(cores("claim", 8, "outer", "--pid", os.getpid(), env=self.env()).returncode, 0)
        # Child claims 8 under untagged 8-core parent with TW_CORE_POOL=world -> granted 6, counted in world pool, not double-counted in cap
        holder = subprocess.Popen(
            [sys.executable, "-c",
             "import os, subprocess, sys; "
             "r = subprocess.run([sys.executable, sys.argv[1], 'claim', '8', 'wchild', '--pid', str(os.getpid()), '--timeout', '0'], "
             "capture_output=True, text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)); "
             "print(r.stdout.strip().splitlines()[-1], flush=True); sys.stdin.read()",
             str(CORES)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=self.env(pool="world"), creationflags=NO_WINDOW)
        self.addCleanup(holder.communicate)
        self.assertEqual(holder.stdout.readline().strip(), "6")
        self.assertEqual(cores("total", env=self.env()).returncode, 0)  # shared cap still 8 of 10, not 14
        r_other = cores("claim", 2, "rq-es", "--timeout", 0, env=self.env("world"))
        self.assertEqual(r_other.returncode, 2)
        self.assertIn("pool world cap 6", r_other.stderr)

    def test_unpooled_claim_unchanged_and_shared_cap_holds(self):
        cores("cap", 10, env=self.env())
        # unpooled claim has no pool key and is not capped at 6
        r1 = cores("claim", 8, "cargo-track", "--timeout", 0, env=self.env())
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r1.stdout.strip().splitlines()[-1], "8")
        self.assertNotIn("pool", self.claims()[0])
        # world claim still respects shared cap (only 2 free of 10)
        r2 = cores("claim", 4, "rq-es", "--timeout", 0, env=self.env("world"))
        self.assertEqual(r2.returncode, 2)
        self.assertIn("cap 10, claimed 8", r2.stderr)

    def test_worker_env_sets_world_pool_for_world_tasks_and_explicit_pool(self):
        import argparse
        import gemini_agent
        root = twpaths.main()
        (root / "TASKS.md").write_text(
            "- T-1 [P1] {L:world-tooling} World job\n- T-2 [P1] {L:track-rework} Track job\n", encoding="utf-8")
        base = self.env()
        e_world = gemini_agent.worker_env(root / "r", root / "t", base=base, task="T-1")
        e_track = gemini_agent.worker_env(root / "r", root / "t", base=base, task="T-2")
        e_track_inherited = gemini_agent.worker_env(
            root / "r", root / "t", base=self.env(pool="world"), task="T-2")
        e_explicit = gemini_agent.worker_env(root / "r", root / "t", base=base, task=None, pool="world")
        self.assertEqual(e_world.get("TW_CORE_POOL"), "world")
        self.assertEqual(e_world.get("TW_CLAIM_PID"), str(os.getpid()))
        self.assertNotIn("TW_CORE_POOL", e_track)
        self.assertNotIn("TW_CORE_POOL", e_track_inherited)
        self.assertEqual(e_track.get("TW_CLAIM_PID"), str(os.getpid()))
        self.assertEqual(e_explicit.get("TW_CORE_POOL"), "world")
        ns = argparse.Namespace(name="x", brief=str(root / "b.md"), tree="x", timeout=60, model="m",
                                task=None, effort="", new_tree=False, game=None, pool="world")
        args = gemini_agent.run_args(gemini_agent.__file__, ns, root / "r")
        self.assertIn("--pool", args)
        self.assertEqual(args[args.index("--pool") + 1], "world")


class ReusedPid(unittest.TestCase):
    """T-6092: claims and waiters match both pid and start time, not a reused pid."""

    def setUp(self):
        testroot.make(self)
        maps_dir = str(CORES.parent)
        if maps_dir not in sys.path:
            sys.path.insert(0, maps_dir)
        import cores as cores_mod
        self.cores_mod = cores_mod

    def test_reused_pid_claim_dropped_and_matching_born_kept(self):
        pid = os.getpid()
        real_born = self.cores_mod.born(pid)
        self.assertIsNotNone(real_born)
        now_t = int(time.time())
        ledger = twpaths.ledgers()["cores"]
        ledger.write_text(json.dumps({
            "cap": 10,
            "claims": [
                {"name": "same-proc", "cores": 2, "pid": pid, "born": real_born, "t": now_t, "note": ""},
                {"name": "old-live", "cores": 2, "pid": pid, "t": now_t, "note": ""},
                {"name": "wrong-born", "cores": 2, "pid": pid, "born": real_born - 3600, "t": now_t, "note": ""},
                {"name": "old-reused", "cores": 2, "pid": pid, "t": int(real_born - 600), "note": ""},
            ],
            "over": 0.0,
        }), encoding="utf-8")
        r = cores("list")
        self.assertEqual(r.returncode, 0, r.stderr)
        kept = [c["name"] for c in json.loads(ledger.read_text())["claims"]]
        self.assertEqual(kept, ["same-proc", "old-live"])

    def test_claim_writes_born(self):
        pid = os.getpid()
        r = cores("claim", 2, "mine", "--pid", pid, "--timeout", 0)
        self.assertEqual(r.returncode, 0, r.stderr)
        claims = json.loads(twpaths.ledgers()["cores"].read_text())["claims"]
        self.assertEqual(claims[0]["born"], self.cores_mod.born(pid))

    def test_locked_exits_after_sustained_sandbox_permission_error_only(self):
        with mock.patch.dict(os.environ, {twpaths.SANDBOXED_RUN: "1"}), \
                mock.patch.object(twpaths, "worker_tree", return_value=str(Path("trees") / "t6231")), \
                mock.patch.object(os, "open", side_effect=PermissionError("Access is denied")) as attempt, \
                mock.patch.object(time, "sleep") as wait:
            with self.assertRaises(SystemExit) as cm:
                with self.cores_mod.Locked():
                    pass
            self.assertEqual(attempt.call_count, 20)
            self.assertEqual(wait.call_count, 19)
            self.assertTrue(all(c == mock.call(0.1) for c in wait.call_args_list))
            msg = str(cm.exception)
            self.assertIn(self.cores_mod.SANDBOX_REFUSED, msg)
            self.assertIn("as a command of its own", msg)
            self.assertIn("(t6231)", msg)
            self.assertIn("--ignored, --nocapture, --save and --secs with no bare --", msg)

        # Transient missing-lock PermissionError clears and keeps going; FileExistsError or an existing-lock
        # PermissionError resets the consecutive count.
        lock_path = self.cores_mod.ledger_path().with_name(self.cores_mod.ledger_path().name + ".lock")
        real_open = os.open
        calls = {"n": 0}

        def flaky_open(path, flags, *a, **kw):
            calls["n"] += 1
            if calls["n"] <= 19:
                lock_path.unlink(missing_ok=True)
                raise PermissionError("pending delete")
            if calls["n"] == 20:
                lock_path.write_text("", encoding="utf-8")
                raise FileExistsError()
            if calls["n"] <= 39:
                lock_path.unlink(missing_ok=True)
                raise PermissionError("pending delete")
            if calls["n"] == 40:
                lock_path.write_text("", encoding="utf-8")
                raise PermissionError("pending delete")
            if calls["n"] <= 59:
                lock_path.unlink(missing_ok=True)
                raise PermissionError("pending delete")
            lock_path.unlink(missing_ok=True)
            return real_open(path, flags, *a, **kw)

        with mock.patch.dict(os.environ, {twpaths.SANDBOXED_RUN: "1"}), \
                mock.patch.object(os, "open", side_effect=flaky_open), \
                mock.patch.object(time, "sleep"):
            with self.cores_mod.Locked():
                self.assertEqual(calls["n"], 60)


class Room(unittest.TestCase):
    """CLAUDE.md "Sharing CPU cores": a job waits only to start, until the job cores and memory have room by
    measurement; after its first minute its number holds nothing back."""

    def setUp(self):
        testroot.make(self)
        if str(CORES.parent) not in sys.path:
            sys.path.insert(0, str(CORES.parent))
        import cores as cores_mod
        self.m = cores_mod
        self.cap = 14
        self.busy_on(range(2, 10))
        self.ram(40)

    def patch(self, name, **kw):
        p = mock.patch.object(self.m, name, **kw)
        p.start()
        self.addCleanup(p.stop)

    def busy_on(self, cores):
        self.patch("reading", return_value=[float(i in cores) for i in range(16)])

    def ram(self, gb):
        self.patch("free_ram", return_value=gb)

    def row(self, name, cores, age, **keys):
        return {"name": name, "cores": cores, "pid": os.getpid(), "born": self.m.born(os.getpid()),
                "t": int(time.time()) - age, "note": "", **keys}

    def ledger(self, *rows):
        self.m.ledger_path().write_text(json.dumps({"cap": self.cap, "claims": list(rows)}))

    def saved(self):
        return json.loads(self.m.ledger_path().read_text())["claims"]

    def claim(self, n, low=None, **kw):
        """(cores granted, None) or (None, why it would wait)."""
        out, err = io.StringIO(), io.StringIO()
        # this process holds the other claims: with its real ancestors a claim could be inside one
        with mock.patch.object(self.m, "ancestors", return_value=[]), redirect_stdout(out), redirect_stderr(err):
            try:
                self.m.cmd_claim(n, "new", None, "", low or n, 0, **kw)
            except SystemExit:
                return None, err.getvalue().splitlines()[0]
        return int(out.getvalue().splitlines()[-1]), None

    def listed(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.m.cmd_list()
        return out.getvalue().splitlines()

    def test_owner_wait_keeps_its_place_past_half_an_hour(self):
        self.busy_on(range(2, 15))
        self.ledger(self.row("a", 12, 600))
        now = time.time()
        places = []

        def advance(_seconds):
            nonlocal now
            places.append(self.m.load_waiting()[0]["t"])
            now += 1801
            if len(places) == 2:
                self.busy_on([])
            self.assertLessEqual(len(places), 2)

        with mock.patch.object(time, "time", side_effect=lambda: now), mock.patch.object(time, "sleep", advance), \
                mock.patch.object(self.m, "ancestors", return_value=[]), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()), mock.patch.object(sys, "argv", [
                    "cores.py", "claim", "3", "game", "--pid", str(os.getpid()), "--timeout", "owner"]):
            self.m.main()
        self.assertEqual(len(places), 2)
        self.assertEqual(places[0], places[1])
        self.assertEqual(self.m.load()[1][-1]["name"], "game")
        self.assertFalse(self.m.load_waiting())

    def test_the_measurement_decides_not_the_ledgers_sum(self):
        self.ledger(self.row("a", 12, 600), self.row("b", 8, 600))
        self.assertEqual(self.claim(2), (2, None))
        self.ledger(self.row("a", 12, 600), self.row("b", 8, 600))
        self.busy_on(range(2, 15))
        self.assertEqual(self.claim(2), (None, "waiting for 2 cores: 13 of 14 busy"))
        self.assertEqual(self.claim(3, low=1), (1, None))

    def test_a_job_counts_in_full_for_its_first_minute(self):
        self.ledger(self.row("a", 6, 30), self.row("b", 4, 600))
        self.assertEqual(self.claim(1), (None, "waiting for 1 cores: 14 of 14 busy"))
        self.assertIn("just started: ", self.listed()[0])
        self.ledger(self.row("a", 6, 61))
        self.assertEqual(self.claim(6), (6, None))

    def test_memory(self):
        self.ledger(self.row("a", 2, 600))
        self.ram(12.4)
        self.assertEqual(self.claim(1), (None, "waiting for memory: 12 GB free, 13 needed"))
        self.ram(13)
        self.assertEqual(self.claim(1), (1, None))
        self.ledger(self.row("a", 2, 30))
        self.assertEqual(self.claim(1), (None, "waiting for memory: 13 GB free, 18 needed"))

    def test_the_first_job_starts_whatever_else_runs(self):
        self.busy_on(range(16))
        self.ram(1)
        self.ledger({"name": "by hand", "cores": 4, "pid": None, "t": int(time.time()) - 600})
        self.assertEqual(self.claim(4, low=2), (2, None))

    def test_unclaimed_work_leaves_jobs_eight_cores(self):
        """12-27: agents' searches kept every core busy, and nine builds waited over 20 minutes behind two small jobs."""
        self.busy_on(range(16))
        self.ledger(self.row("a", 3, 600), self.row("b", 2, 600))
        self.assertEqual(self.claim(2), (2, None))
        self.ledger(self.row("a", 3, 600), self.row("b", 4, 600))
        self.assertEqual(self.claim(2), (None, "waiting for 2 cores: 14 of 14 busy"))
        self.ram(12)
        self.assertEqual(self.claim(1), (None, "waiting for memory: 12 GB free, 13 needed"))

    def test_a_timing_runs_cores_leave_the_count_and_the_measurement(self):
        self.busy_on(range(8, 16))
        self.ledger(self.row("benchhold", 4, 30, alone=0xF000))
        self.assertEqual(self.claim(7), (None, "waiting for 7 cores: 4 of 10 busy"))
        self.assertEqual(self.claim(6), (6, None))
        self.ledger()
        self.assertEqual(self.claim(4, alone=0xF000), (4, None))
        self.assertEqual(self.saved()[0]["alone"], 0xF000)

    def test_without_a_measurement_claims_count_in_full(self):
        self.patch("reading", return_value=None)
        self.ledger(self.row("a", 12, 9000))
        self.assertEqual(self.claim(3), (None, "waiting for 3 cores: cap 14, claimed 12"))
        self.assertEqual(self.claim(2), (2, None))
        self.assertNotIn(self.m.IN_USE, [c["name"] for c in self.saved()])

    def test_the_cap_says_which_cores_jobs_use(self):
        self.assertEqual(self.m.job_cores(14), list(range(2, 16)))
        self.assertEqual(self.m.job_cores(10), list(range(6, 16)))
        self.assertEqual(self.m.job_cores(16), list(range(2, 16)))
        self.cap = 10
        self.busy_on(range(10))       # 4 of them job cores
        self.ledger(self.row("a", 2, 600))
        self.assertEqual(self.claim(7), (None, "waiting for 7 cores: 4 of 10 busy"))
        self.assertEqual(self.claim(6), (6, None))

    def test_an_older_copy_reads_the_measured_room(self):
        # what those copies do with the rows: add up the ones not idle, and drop one with no pid after 6 hours
        def old_sum(rows):
            return sum(c["cores"] for c in rows if c.get("idle", 0) < 600 and not c.get("nested"))
        for cap in (14, 10):
            for claimed in (1, 20):       # the row adds what is missing, or takes off what is too much
                with self.subTest(cap=cap, claimed=claimed):
                    self.cap = cap
                    self.busy_on(range(16 - cap, 24 - cap))
                    self.ledger(self.row("a", claimed, 600, idle=700))
                    self.assertEqual(self.listed()[-1], f"claimed 8 of cap {cap} (machine 16), free {cap - 8}")
                    self.assertEqual(old_sum(self.saved()), 8)
        self.listed()
        self.assertEqual([c["name"] for c in self.saved()], ["a", self.m.IN_USE])
        row = self.saved()[1]
        self.assertIsNone(row["pid"])
        self.assertAlmostEqual(6 * 3600 - (time.time() - row["t"]), 300, delta=5)


class Reading(unittest.TestCase):
    """How cores.py measures the cores (CLAUDE.md "Sharing CPU cores"), on a made-up clock and counters."""

    def setUp(self):
        testroot.make(self)
        self.path = twpaths.ledgers()["cores"].with_name("cores.json.load")
        if str(CORES.parent) not in sys.path:
            sys.path.insert(0, str(CORES.parent))
        import cores as cores_mod
        self.m = cores_mod
        self.now, self.idle, self.share, self.naps = 1e6, 500.0, 0.25, []
        clock = mock.Mock(time=lambda: self.now, sleep=self.sleep)
        for name, fake in (("time", clock), ("core_times", lambda: ([self.idle] * 2, [self.now] * 2))):
            p = mock.patch.object(self.m, name, fake)
            p.start()
            self.addCleanup(p.stop)

    def run_for(self, seconds):
        """The computer runs, `share` of each core busy."""
        self.now += seconds
        self.idle += seconds * (1 - self.share)

    def sleep(self, seconds):
        self.naps.append(seconds)
        self.run_for(seconds)

    def busy(self):
        return round(self.m.measure(self.path)[1], 3)

    def test_the_mean_since_an_earlier_call(self):
        self.assertEqual((self.busy(), self.naps), (0.25, [2]))         # no file: its own 2 s
        self.share = 0.75
        self.run_for(19)
        self.assertEqual(self.busy(), 0.25)                             # too soon: the last answer
        self.run_for(1)
        self.assertEqual((self.busy(), self.naps), (0.75, [2]))
        self.run_for(121)
        self.assertEqual((self.busy(), self.naps), (0.75, [2, 2]))      # too old to say much about now
        self.idle, self.share = 0.0, 0.5                                # a restart: the counters begin again
        self.now += 60
        self.assertEqual((self.busy(), self.naps), (0.5, [2, 2, 2]))

    def test_a_refused_write_changes_nothing(self):
        self.busy()
        before = self.path.read_bytes()
        self.run_for(60)
        with mock.patch.object(self.m.os, "replace", side_effect=PermissionError):
            self.assertEqual(self.busy(), 0.25)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual([p.name for p in self.path.parent.glob("cores.json.load*")], ["cores.json.load"])

    @unittest.skipUnless(os.name == "nt", "Windows counters")
    def test_the_real_counters(self):
        r = run("-c", "import json, sys; sys.path[:0] = sys.argv[1:]; import cores; print(json.dumps(cores.core_times()))",
                CORES.parent, Path(twpaths.__file__).parent)
        self.assertEqual(r.returncode, 0, r.stderr)
        idle, spent = json.loads(r.stdout)
        self.assertEqual(len(idle), os.cpu_count())
        self.assertTrue(all(0 <= i <= s for i, s in zip(idle, spent)), (idle, spent))


# Takes the ledger's lock and keeps it until it is killed.
HOLD = """
import sys, time
sys.path[:0] = sys.argv[1:3]
import cores, twpaths
with cores.Locked():
    print(cores.ledger_path().with_name("cores.json.lock"), flush=True)
    time.sleep(60)
"""


class Lock(unittest.TestCase):
    def setUp(self):
        testroot.make(self)
        self.lock = twpaths.ledgers()["cores"].with_name("cores.json.lock")

    def holder(self):
        p = subprocess.Popen([sys.executable, "-c", HOLD, str(CORES.parent), str(Path(twpaths.__file__).parent)],
                             stdout=subprocess.PIPE, text=True, creationflags=NO_WINDOW)
        self.addCleanup(p.communicate)
        self.addCleanup(p.kill)
        self.assertEqual(Path(p.stdout.readline().strip()), self.lock)
        return p

    def seconds_to_list(self):
        start = time.monotonic()
        r = cores("list")
        self.assertEqual(r.returncode, 0, r.stderr)
        return time.monotonic() - start

    def test_a_killed_holders_lock_is_dropped_at_once(self):
        p = self.holder()
        p.kill()
        p.wait()
        self.assertTrue(self.lock.exists())
        self.assertLess(self.seconds_to_list(), 8)
        self.assertFalse(self.lock.exists())

    def test_a_live_holder_keeps_others_out(self):
        self.holder()
        with self.assertRaises(subprocess.TimeoutExpired):
            subprocess.run([sys.executable, str(CORES), "list"], capture_output=True, timeout=3, creationflags=NO_WINDOW)

    def test_an_older_copys_lock_is_waited_for_until_stale(self):
        self.lock.write_bytes(b"")
        with self.assertRaises(subprocess.TimeoutExpired):
            subprocess.run([sys.executable, str(CORES), "list"], capture_output=True, timeout=3, creationflags=NO_WINDOW)
        os.utime(self.lock, (time.time() - 31,) * 2)
        self.assertLess(self.seconds_to_list(), 8)


class Order(unittest.TestCase):
    """T-7820: free cores go to whichever claim has waited longest."""

    def setUp(self):
        testroot.make(self)
        if str(CORES.parent) not in sys.path:
            sys.path.insert(0, str(CORES.parent))
        import cores as cores_mod
        self.m = cores_mod
        cores("cap", 5)

    def proc(self):
        p = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
                             creationflags=NO_WINDOW)
        self.addCleanup(lambda: p.poll() is None and p.communicate())
        return p

    def waiter(self, name, n, ago=60, **tags):
        """A row in the waiting list, as a claim that has waited `ago` seconds writes it."""
        p, path = self.proc(), twpaths.ledgers()["waiting"]
        rows = json.loads(path.read_text()) if path.exists() else []
        rows.append({"name": name, "cores": n, "pid": p.pid, "born": self.m.born(p.pid), "t": time.time() - ago, **tags})
        path.write_text(json.dumps(rows))
        return p

    def claim(self, n, name, *more, env=None):
        """What was granted, or None when the claim would have had to wait."""
        r = cores("claim", n, name, "--pid", self.proc().pid, "--timeout", 0, *more, env=env)
        self.assertIn(r.returncode, (0, 2), r.stderr)
        return int(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None

    def test_the_oldest_waiter_goes_first(self):
        self.assertEqual(self.claim(5, "holder"), 5)
        queue = []
        for name, n in (("older", 3), ("newer", 3)):
            p = subprocess.Popen([sys.executable, str(CORES), "claim", str(n), name, "--pid", str(self.proc().pid),
                                  "--timeout", "40"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 creationflags=NO_WINDOW)
            self.addCleanup(lambda p=p: p.poll() is None and p.kill())
            self.assertIn("waiting for 3 cores", p.stderr.readline())
            queue.append(p)
        older, newer = queue
        cores("release", "holder")
        self.assertEqual(older.communicate(timeout=30)[0].strip(), "3")
        self.assertIsNone(newer.poll())
        cores("release", "older")
        self.assertEqual(newer.communicate(timeout=30)[0].strip(), "3")

    def test_a_later_claim_passes_only_when_it_leaves_enough(self):
        self.waiter("big", 3)
        self.assertIsNone(self.claim(3, "later"))
        self.assertEqual(self.claim(2, "small"), 2)
        self.assertIsNone(self.claim(1, "one-more"))
        self.assertEqual(self.claim(3, "big"), 3)       # its own row never holds it back

    def test_every_older_waiters_need_is_left(self):
        self.waiter("a", 2)
        self.waiter("b", 2)
        self.assertIsNone(self.claim(2, "later"))
        self.assertEqual(self.claim(4, "later", "--min", 1), 1)

    def test_a_dead_waiter_blocks_nobody(self):
        self.waiter("gone", 5).communicate()
        self.assertEqual(self.claim(5, "later"), 5)

    def test_a_nested_claim_never_waits_behind_anyone(self):
        world = {**os.environ, "TW_CORE_POOL": "world"}
        self.assertEqual(cores("claim", 4, "outer", "--pid", os.getpid()).returncode, 0)
        self.waiter("big", 5, pool="world")
        self.assertEqual(run("-c", CHILD, CORES).stdout.split()[-1], "4")
        self.assertEqual(run("-c", CHILD, CORES, env=world).stdout.split()[-1], "3")    # in a pool its outer claim is not in

    def test_a_waiter_on_a_full_pool_blocks_nobody(self):
        cores("cap", 10)
        self.assertEqual(self.claim(6, "world-run", "--pool", "world"), 6)
        self.waiter("world-next", 4, pool="world")
        self.assertEqual(self.claim(4, "other"), 4)
        cores("release", "world-run")
        self.assertIsNone(self.claim(4, "another"))     # the pool is free again: its 4 are held for it

    def test_first_goes_ahead_of_every_waiter(self):
        self.waiter("old", 5, ago=600)
        self.assertIsNone(self.claim(5, "landing"))
        self.assertEqual(self.claim(5, "landing", "--first"), 5)
        cores("release", "landing")
        self.waiter("urgent", 5, ago=1, first=True)
        self.assertIsNone(self.claim(1, "later"))

    def test_a_retry_after_giving_up_keeps_its_place(self):
        self.assertEqual(self.claim(5, "holder"), 5)
        self.assertIsNone(self.claim(5, "retry"))
        self.assertNotIn("waiting for", cores("list").stdout)
        self.waiter("newer", 5, ago=-1)
        cores("release", "holder")
        self.assertIsNone(self.claim(5, "stranger"))
        self.assertEqual(self.claim(5, "retry"), 5)

    def test_a_place_is_forgotten_after_two_minutes(self):
        path = twpaths.ledgers()["waiting"]
        path.write_text(json.dumps([{"name": "retry", "t": time.time() - 900, "gave_up": time.time() - 121}]))
        self.waiter("newer", 5)
        self.assertIsNone(self.claim(5, "retry"))


if __name__ == "__main__":
    unittest.main()
