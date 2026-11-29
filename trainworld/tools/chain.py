"""T-3661: run several commands one after the other as one rebuild-queue job, stopping at the first that fails.

    python trainworld/tools/chain.py CMD ARGS... --then CMD ARGS... [--then ...]

The queue's `cmd` is one process; this is the process for a job whose steps must run in order (notes/rebuildq.json
t3661-centres). Run from the maps root; exits with the failing step's code, or 0.
"""
import datetime
import subprocess
import sys

NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def steps(argv):
    out, cur = [], []
    for a in argv:
        if a == "--then":
            out.append(cur)
            cur = []
        else:
            cur.append(a)
    out.append(cur)
    return [s for s in out if s]


def main(argv):
    plan = steps(argv)
    if not plan:
        print(__doc__)
        return 2
    for n, cmd in enumerate(plan, 1):
        print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} step {n}/{len(plan)}: {subprocess.list2cmdline(cmd)}", flush=True)
        # explicit handles: with CREATE_NO_WINDOW and none given, a step's output goes to its own hidden console and the job's log never sees it
        rc = subprocess.run(cmd, creationflags=NO_WINDOW, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
        print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} step {n} exit {rc}", flush=True)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
