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


if __name__ == "__main__":
    unittest.main()
