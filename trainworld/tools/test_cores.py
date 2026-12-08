"""cores.py at the maps root: a claim made under a process that already holds one counts once (T-5774). The ledger is
the test's own; the processes and their parent links are real.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_cores.py
"""
import json
import os
import shutil
import subprocess
import sys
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


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=60,
                          creationflags=NO_WINDOW)


def cores(*args):
    return run(CORES, *args)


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


if __name__ == "__main__":
    unittest.main()
