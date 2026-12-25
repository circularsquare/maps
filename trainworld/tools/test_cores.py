"""cores.py at the maps root: a claim made under a process that already holds one counts once (T-5774). The ledger is
the test's own; the processes and their parent links are real.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_cores.py
"""
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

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
        from unittest import mock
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


# A job's process: quiet until it reads a line, then its child works for 3 CPU seconds.
SPIN = """
import sys, time
while time.process_time() < 3: pass
print("spun", flush=True)
sys.stdin.read()
"""
JOB = """
import subprocess, sys
if sys.stdin.readline():
    c = subprocess.Popen([sys.executable, "-c", sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print(c.stdout.readline(), end="", flush=True)
    sys.stdin.read()
"""


class Idle(unittest.TestCase):
    """T-7551: a claim whose processes do nothing for 10 minutes stops counting, and counts again once they work."""

    def setUp(self):
        testroot.make(self)
        if str(CORES.parent) not in sys.path:
            sys.path.insert(0, str(CORES.parent))
        import cores as cores_mod
        self.m = cores_mod

    def quiet(self, claims, procs, samples, now=1000.0, gap=30):
        for _ in range(samples):
            now += gap
            self.m.measure(claims, procs, now)
        return now

    def test_quiet_claim_stops_counting_until_it_works(self):
        c = [{"name": "a", "cores": 4, "pid": 10, "pool": "world"}]
        procs = {10: (1, 100, 5.0, "python.exe")}
        now = self.quiet(c, procs, 20)          # the first sample only sets the figure to compare with
        self.assertEqual((c[0]["idle"], self.m.claimed(c)), (570, 4))
        now = self.quiet(c, procs, 1, now)
        self.assertEqual((self.m.claimed(c), self.m.claimed(c, "world")), (0, 0))
        self.quiet(c, {10: (1, 100, 8.0, "python.exe")}, 1, now)
        self.assertEqual((self.m.claimed(c), self.m.claimed(c, "world")), (4, 4))

    def test_a_long_gap_adds_90_seconds(self):
        c = [{"name": "a", "cores": 4, "pid": 10}]
        procs = {10: (1, 100, 5.0, "python.exe")}
        self.quiet(c, procs, 1, self.quiet(c, procs, 1), gap=7200)
        self.assertEqual(c[0]["idle"], 90)

    def test_descendants_count_and_a_reused_pid_does_not(self):
        def procs(grandchild, stranger):
            return {10: (1, 100, 0.0, "cmd.exe"), 11: (10, 110, 0.0, "node.exe"), 12: (11, 120, grandchild, "a.exe"),
                    13: (10, 90, stranger, "old.exe")}
        for after, idle in ((procs(9.0, 0.0), 0), (procs(0.0, 9.0), 30)):
            c = [{"name": "a", "cores": 4, "pid": 10}]
            self.quiet(c, after, 1, self.quiet(c, procs(0.0, 0.0), 1))
            self.assertEqual(c[0]["idle"], idle)

    def test_a_session_counts_only_unclaimed_work_below_it(self):
        def procs(agent, claimed, hand):
            return {10: (1, 100, agent, "claude.exe"), 11: (10, 110, claimed, "cargo.exe"), 12: (10, 120, hand, "python.exe")}
        for after, idle in ((procs(9.0, 9.0, 0.0), 30), (procs(0.0, 0.0, 9.0), 0)):
            c = [{"name": "hand", "cores": 2, "pid": None, "owner": 10}, {"name": "own", "cores": 3, "pid": 11}]
            self.quiet(c, after, 1, self.quiet(c, procs(0.0, 0.0, 0.0), 1))
            self.assertEqual(c[0]["idle"], idle)

    def test_a_failed_snapshot_changes_nothing(self):
        from unittest import mock
        row = {"name": "a", "cores": 4, "pid": os.getpid(), "born": self.m.born(os.getpid()), "t": 0,
               "cpu": 1.0, "seen": 1.0, "idle": 590}
        self.m.save(4, [dict(row)])
        with mock.patch.object(self.m, "snapshot", return_value=None):
            self.assertEqual(self.m.update(lambda cap, claims: list(claims)), [row])

    def test_a_hand_claim_belongs_to_the_agent_not_to_one_command(self):
        from unittest import mock
        procs = {10: (20, 2, 0.0, "python.exe"), 20: (1, 1, 0.0, "claude.exe")}
        with mock.patch.dict(os.environ, {"TW_CLAIM_PID": str(os.getpid())}):
            self.assertEqual(self.m.owner_of([10, 20], procs), 20)
            self.assertEqual(self.m.owner_of([10], procs), os.getpid())

    def job(self):
        p = subprocess.Popen([sys.executable, "-c", JOB, SPIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             creationflags=NO_WINDOW)
        self.addCleanup(lambda: p.poll() is None and p.communicate())
        return p

    def edit(self, name, back, **keys):
        """Move the claim's last measurement `back` seconds into the past."""
        ledger = twpaths.ledgers()["cores"]
        data = json.loads(ledger.read_text())
        row = next(c for c in data["claims"] if c["name"] == name)
        row.update(keys, seen=row["seen"] - back)
        ledger.write_text(json.dumps(data))

    @unittest.skipUnless(os.name == "nt", "process list")
    def test_real_processes_lend_their_cores_and_take_them_back(self):
        cores("cap", 4)
        job, beside = self.job(), self.job()
        self.assertEqual(cores("claim", 4, "job", "--pid", job.pid).returncode, 0)
        cores("list")
        self.edit("job", 60, idle=590)
        r = cores("claim", 3, "beside", "--pid", beside.pid, "--timeout", 0)
        self.assertEqual((r.returncode, r.stdout.strip().splitlines()[-1:]), (0, ["3"]), r.stderr)
        self.assertIn("idle 10m, not counted: ", cores("list").stdout)
        job.stdin.write("go\n")
        job.stdin.flush()
        self.assertEqual(job.stdout.readline().strip(), "spun")
        self.edit("job", 31)
        self.assertIn("claimed 7 of cap 4", cores("list").stdout)
        self.assertEqual(cores("claim", 1, "more", "--pid", os.getpid(), "--timeout", 0).returncode, 2)

    def test_a_claim_inside_an_idle_one_gets_its_count(self):
        cores("claim", 4, "outer", "--pid", os.getpid())
        cores("list")
        self.edit("outer", 0, idle=700)
        self.assertEqual(cores("claim", 2, "inner", "--timeout", 0).stdout.strip().splitlines()[-1], "4")

    def test_a_hand_claim_ends_with_its_session(self):
        job = self.job()
        self.m.save(4, [{"name": "hand", "cores": 2, "pid": None, "t": int(time.time()), "owner": job.pid,
                         "owner_born": self.m.born(job.pid)}])
        self.assertIn("claimed 2 of", cores("list").stdout)
        job.communicate()
        self.assertIn(f"dropped hand (2 cores): its session (pid {job.pid}) ended", cores("list").stdout)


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
