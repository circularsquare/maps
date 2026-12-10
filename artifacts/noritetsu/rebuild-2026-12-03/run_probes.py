"""python run_probes.py <tag> <cc> ... : probe_short.py per country, 3 at once."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
tag, ccs = sys.argv[1], sys.argv[2:]
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"


def one(cc):
    r = subprocess.run([sys.executable, str(HERE / "probe_short.py"), cc, tag],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout.strip() or f"{cc}: FAILED") + ("" if not r.returncode else "\n" + r.stderr[-1500:])


with ThreadPoolExecutor(3) as pool:
    for line in pool.map(one, ccs):
        print(line, flush=True)
